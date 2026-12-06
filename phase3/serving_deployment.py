"""Frozen Phase II recipes and the exact static DSpark A40 overlay."""

import json
from pathlib import Path

from benchmarks.paired_rom import file_digest
from phase2.natural_service import deployment


SELECTION = Path("results/raw/P2-R3-serving-selection-001/serving_selection.json")
DSPARK = Path("checkpoints/dspark_qwen3_8b_block7")
DSPARK_SOURCE = Path("external/sglang-v0.5.12-dspark")
DSPARK_REVISION = "03326e5043815da1f81b109078b2889737c26017"
DSPARK_SHA256 = "5c922d1f96c8d18dbdf005c40ea99878d9133d70eaa3be4bd1077ee5f2afc1e5"
FAMILIES = ("native", "dflash", "eagle3", "rom", "dspark")


def set_option(argv, name, value):
    if name in argv:
        argv[argv.index(name) + 1] = str(value)
    else:
        argv.extend((name, str(value)))


def configured(family, port, out, checkpoint=None, zero=False, overlay=None, force_eager=False):
    if family not in FAMILIES:
        raise ValueError(f"Unknown frozen serving family: {family}")
    if checkpoint and family != "rom":
        raise ValueError("A V1 or V2 context checkpoint can only augment the original ROM")
    if zero and not checkpoint:
        raise ValueError("Zero correction must be tested on a loaded context checkpoint")
    choice = json.loads(SELECTION.read_text())
    source_family = "dflash" if family == "dspark" else family
    argv, env, receipt = deployment(choice["selected"][source_family], port, out, selection=SELECTION)
    for key in ("ROM_V2_CHECKPOINT", "ROM_V2_ZERO_CORRECTION", "ROM_V2_SGLANG_SOURCE", "ROM_V2_DSPARK_STATIC"):
        env.pop(key, None)
    if family == "dspark" and overlay is None:
        overlay = DSPARK_SOURCE
    source = None
    if overlay is not None:
        source = Path(overlay).resolve(strict=True)
        if not (source / "python" / "sglang").is_dir():
            raise ValueError("The isolated SGLang source overlay is missing its Python package")
        env["ROM_V2_SGLANG_SOURCE"] = str(source)
    if checkpoint:
        env["ROM_V2_CHECKPOINT"] = str(Path(checkpoint).resolve(strict=True))
        if zero:
            env["ROM_V2_ZERO_CORRECTION"] = "1"
    if family == "dspark":
        draft = DSPARK.resolve(strict=True)
        storage = draft / "model.safetensors"
        if storage.stat().st_size != 4742170330:
            raise ValueError("The official DSpark BF16 weights are incomplete")
        set_option(argv, "--speculative-algorithm", "DSPARK")
        set_option(argv, "--speculative-draft-model-path", draft)
        set_option(argv, "--speculative-num-draft-tokens", 8)
        set_option(argv, "--speculative-draft-attention-backend", "triton")
        env["ROM_V2_DSPARK_STATIC"] = "1"
        receipt.update(dspark_revision=DSPARK_REVISION, dspark_weight_sha256=DSPARK_SHA256,
                       verifier_topology="official block-7 Markov + known anchor, static verifier")
    if force_eager and "--disable-cuda-graph" not in argv:
        argv.append("--disable-cuda-graph")
    receipt.update(family=family, source_overlay=str(source) if source else None,
                   checkpoint_sha256=file_digest(checkpoint) if checkpoint else None,
                   zero_correction=zero, graph="--disable-cuda-graph" not in argv)
    return argv, env, receipt
