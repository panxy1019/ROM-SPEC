"""Opt-in target verification graphs that return the ROM's verified feature rows."""

import json
import logging
import os
from pathlib import Path

import torch

from benchmarks.paired_rom import file_digest


def add_flags(parser):
    parser.add_argument("--phase5-target-graph", action="store_true")


def configure(family, argv, env, receipt, args):
    env.pop("ROM_P5_TARGET_GRAPH_LAYERS", None)
    if not args.phase5_target_graph:
        return
    if family != "rom" or args.phase5_policy or not (args.v3_checkpoint or args.phase5_eagle_student):
        raise ValueError("Target graph qualification needs a fixed-width trained ROM or compact EAGLE")
    if getattr(args, "eager", False) or getattr(args, "force_eager", False):
        raise ValueError("A target graph cannot run with the explicit eager control")
    if args.phase5_eagle_student:
        from phase5.teacher_capture import LAYERS

        if "phase5_eagle_student" not in receipt:
            raise ValueError("Verify the trained EAGLE feature basis before enabling its target graph")
        basis = torch.load(args.phase5_eagle_basis, map_location="cpu", mmap=True, weights_only=True)
        layers = tuple(basis["layers"])
        if layers != LAYERS:
            raise ValueError("The compact EAGLE graph uses the exact five trained target layers")
    else:
        checkpoint = torch.load(args.v3_checkpoint, map_location="cpu", mmap=True, weights_only=True)["config"]
        location = args.v3_basis or checkpoint["basis_path"]
        if not location:
            raise ValueError("Target graph qualification needs a trained target feature basis")
        basis_path = Path(location).resolve(strict=True)
        if file_digest(basis_path) != checkpoint["basis_sha256"]:
            raise ValueError("Target graph uses the calibrated ROM's exact feature basis")
        basis = torch.load(basis_path, map_location="cpu", mmap=True, weights_only=True)
        layers = tuple(basis["middle"]["layer_indices"])
        if len(layers) != 2:
            raise ValueError("The fixed-width C2 graph expects two calibrated auxiliary features")
    argv.remove("--disable-cuda-graph")
    if "--enable-return-hidden-states" not in argv:
        argv.append("--enable-return-hidden-states")
    current = env.get("ROM_PHASE2_PLUGINS")
    env["ROM_PHASE2_PLUGINS"] = ",".join(filter(None, (current, "rom_p5_target_graph")))
    env["ROM_P5_TARGET_GRAPH_LAYERS"] = json.dumps(layers)
    receipt["graph"] = True
    width = int(argv[argv.index("--speculative-num-draft-tokens") + 1])
    receipt["phase5_target_graph"] = dict(physical_width=width, layers=layers)


def register():
    from sglang.srt.model_executor.model_runner import ModelRunner

    layers = tuple(json.loads(os.environ["ROM_P5_TARGET_GRAPH_LAYERS"]))
    original = ModelRunner.init_aux_hidden_state_capture

    def with_rom_capture(runner):
        original(runner)
        if runner.is_draft_worker or runner.server_args.speculative_algorithm != "ROMNEXT":
            return
        target = runner.model
        target.set_dflash_layers_to_capture(list(layers))
        if target.model.layers_to_capture != [i + 1 for i in layers]:
            raise ValueError("Target graph and calibrated model layer indices differ")
        runner.rom_graph_layers = layers

        def pack_for_verify(_processor, inputs):
            _, final, _, batch, auxiliary, *_ = inputs
            if not batch.forward_mode.is_target_verify():
                return None
            if auxiliary is None or len(auxiliary) != len(layers):
                raise ValueError("Target verification graph lost the trained feature rows")
            return (*inputs[:4], [final, *auxiliary], *inputs[5:])

        target.logits_processor.register_forward_pre_hook(pack_for_verify)
        logging.getLogger(__name__).info("ROMNEXT target graph feature return enabled for %s", layers)

    ModelRunner.init_aux_hidden_state_capture = with_rom_capture
