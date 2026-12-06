"""CPU checks for state-certificate gating and the paired-runner entry point."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from benchmarks.check_beam import ScriptedBeamROM
from benchmarks.check_verify import check_provenance, oracle
from src.certificate import StateCertificate, rom_signature
from src.rom import ROMSpec
from src.verify import decode


class AnchoredToyROM(ScriptedBeamROM, ROMSpec):
    """Use the production adaptive rollout with a controlled projected head."""
    def __init__(self, reference, vocab_size, hidden_size):
        torch.nn.Module.__init__(self)
        ScriptedBeamROM.__init__(self, reference, vocab_size, lanes=4)
        self.config = {"basis_mode": "fused", "hidden_size": hidden_size, "dynamics": "ridge"}
        self._compiled_rollout = None
        self.rollouts = []
        batch, horizon = self.final.shape[:2]
        for row in range(2, batch):
            state = batch * horizon + row * horizon
            self.head_weight[:, state] = -8.0
            self.head_weight[self.sequences[row][1], state] = 5.0

    def rollout(self, *args, **kwargs):
        result = ROMSpec.rollout(self, *args, **kwargs)
        self.rollouts.append(result)
        return result


def certificate(rom):
    return StateCertificate(
        torch.zeros(5), torch.ones(5), torch.tensor([0.0, 0.5, 0.0, 0.0, 0.0]),
        torch.zeros(()), torch.tensor([False, True, True, True]), 1.0, {"rom": rom_signature(rom)},
    )


def check_decoder(model, ids, mask):
    budget = 9
    reference = oracle(model, ids, mask, budget)
    expected = torch.tensor(reference[0])
    vocab = model.config.vocab_size
    for size in (1, len(ids)):
        subset = (reference[0][:size], reference[1][:size], reference[2][:size])
        for tree in (False, True):
            rom = AnchoredToyROM(subset, vocab, model.config.hidden_size)
            cert = certificate(rom)
            staged = []
            hook = model.model.register_forward_pre_hook(
                lambda _module, _args, kwargs: staged.append(kwargs["input_ids"].clone()),
                with_kwargs=True,
            )
            try:
                actual, stats = decode(
                    model, ids[:size], mask[:size], budget, rom, k=3, tree=tree,
                    adaptive=True, state_certificate=cert, profile=True,
                )
            finally:
                hook.remove()
            torch.testing.assert_close(actual, expected[:size])
            check_provenance(stats)
            first = rom.rollouts[0]
            assert first.lengths[0] == 1
            assert first.second_tokens[0, 1] == expected[0, 1]
            assert torch.isfinite(first.estimated_errors[0, 1])
            assert first.margins[0, 1] <= 2 * first.estimated_errors[0, 1]
            if size > 2:
                assert first.lengths[2] > 1
                assert first.estimated_errors[2, 1] != first.estimated_errors[0, 1]
                assert first.margins[2, 1] > 2 * first.estimated_errors[2, 1]
            if tree:
                assert staged[1][0, 2] == expected[0, 1]
                assert stats["matched_draft_per_row"][0] > 0
            elif size == 1:
                assert staged[1].shape[1] == 1
            assert stats["state_certificate"] and stats["draft_head_vocab_size"] == vocab

    rom = AnchoredToyROM(reference, vocab, model.config.hidden_size)
    cert = certificate(rom)
    for options in (
        dict(adaptive=False), dict(gate=0.1), dict(gate=True),
        dict(shortlist=torch.arange(2)),
    ):
        arguments = dict(adaptive=True, state_certificate=cert)
        arguments.update(options)
        try:
            decode(model, ids, mask, budget, rom, **arguments)
        except ValueError as error:
            assert "state_certificate" in str(error)
        else:
            raise AssertionError("the state certificate accepted an incompatible option")
    rom.config["tree_beam"] = 4
    try:
        decode(model, ids, mask, budget, rom, adaptive=True, tree=True, state_certificate=cert)
    except ValueError as error:
        assert "single-path rollout" in str(error)
    else:
        raise AssertionError("the anchored certificate should not allow a wider beam")
    del rom.config["tree_beam"]
    rom.head_weight = rom.head_weight.bfloat16()
    try:
        decode(model, ids, mask, budget, rom, adaptive=True, state_certificate=cert)
    except ValueError as error:
        assert "FP32" in str(error)
    else:
        raise AssertionError("the state certificate accepted a BF16 ROM head")
    print("B1/B4 certificate limits vary by candidate and preserve the first failed alternate", flush=True)


def check_cli():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    from benchmarks.paired_rom import load_suites

    suites, _ = load_suites(("gsm8k",), 1, (1,))
    special = ["<pad>", "</s>", "<unk>"]
    words = sorted(set(suites["gsm8k"][0]["prompt"].split()).difference(special))
    vocab = {word: index for index, word in enumerate(special + words)}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>",
    )
    hidden, rank = 16, 4
    torch.manual_seed(904)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=len(vocab), hidden_size=hidden, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, pad_token_id=0, bos_token_id=1, eos_token_id=1,
    )).eval()
    unit = torch.eye(rank)
    rom = ROMSpec(
        {"basis_mode": "final", "hidden_size": hidden, "dynamics": "ridge"},
        {
            "basis": torch.eye(hidden, rank), "center": torch.zeros(hidden),
            "feature_scale": torch.ones(hidden), "latent_scale": torch.ones(rank),
            "embedding_lookup": model.model.embed_tokens.weight[:, :rank].detach().contiguous(),
            "head_weight": model.lm_head.weight[:, :rank].detach().contiguous(),
            "head_bias": torch.zeros(len(vocab)),
            "ridge_weight": torch.cat((0.8 * unit, 0.2 * unit)), "ridge_bias": torch.zeros(rank),
            "error_thresholds": torch.full((2, 4), 0.2),
        },
    )
    with TemporaryDirectory(dir="runtime/tmp", prefix="certificate-cli-") as folder:
        folder = Path(folder)
        checkpoint, archive, cert_path, output = (
            folder / "tiny-model", folder / "rom.pt", folder / "state.pt", folder / "report.json"
        )
        tokenizer.save_pretrained(checkpoint)
        model.save_pretrained(checkpoint)
        rom.save(archive)
        certificate(rom).save(cert_path)
        command = [
            sys.executable, "-m", "benchmarks.paired_rom", "--model", str(checkpoint),
            "--rom", str(archive), "--device", "cpu", "--dtype", "float32",
            "--datasets", "gsm8k", "--limit", "1", "--batch-size", "1", "--max-new-tokens", "4",
            "--k", "2", "--repeats", "1", "--warmup", "0", "--profile-batches", "0",
        ]
        subprocess.run([
            *command, "--state-certificate", str(cert_path), "--adaptive", "--tree", "--output", str(output),
        ], check=True)
        report = json.loads(output.read_text())
        assert report["complete"]
        assert report["rom_settings"]["gate_kind"] == "adaptive_state_certificate_full_fp32"
        assert report["rom_settings"]["dtype"] == "float32"
        assert report["pairs"][0]["exact_tokens"] == 4
        subprocess.run([
            *command, "--frozen-source-dir", "runtime/predeclared", "--output", str(output),
        ], check=True)
        legacy = json.loads(output.read_text())
        assert legacy["complete"] and legacy["pairs"][0]["exact_tokens"] == 4
        assert legacy["rom_settings"]["gate_kind"] == "off"
    print("Paired CPU CLI passed both the state certificate and frozen default paths", flush=True)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(904)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=53, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, pad_token_id=0,
    )).double().eval()
    ids = torch.tensor([[0, 0, 1, 5, 2], [1, 3, 8, 5, 7], [0, 2, 6, 1, 3], [2, 4, 3, 0, 0]])
    check_decoder(model, ids, ids.ne(0))
    check_cli()


if __name__ == "__main__":
    main()
