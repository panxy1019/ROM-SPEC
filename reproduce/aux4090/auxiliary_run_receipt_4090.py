"""Verify the site-local model, index and result artifacts used by the auxiliary experiments."""

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUNS = {
    "dspark_projected_head": (
        "dspark_projected_reference_4090.json",
        "9c68b08c86626719684102b5df4a6f661dba6b6d8e545e7f3628f4c67d8c63f4",
        "dspark_projected_reference_4090.exit",
        "2fde6f0",
        "dspark_projected_reference_4090.py",
    ),
    "dspark_context_fusion": (
        "dspark_shared_context_service_4090.json",
        "8c7c6415a3ea53a60e11eae7974c9778dfa40252d635ee4e288c17d6440de30c",
        "dspark-shared-context-service.exit",
        "ada99e4^",
        "dspark_shared_context_service_4090.py",
    ),
    "eagle_verified_kv": (
        "eagle_live_cache_retry_4090/report.json",
        "6b8e34b21ebfd1b22204ccc0601b8168483058b930ab851711a4be983055d6c7",
        "eagle-live-cache-retry.exit",
        "6e11046",
        "eagle_live_cache_4090.py",
    ),
    "eagle_context_fusion": (
        "eagle_shared_context_service_4090/report.json",
        "e89066d7c9f5f0c21aa78adbe2d9434729ffb562eff2706cc552be1c0896dbc5",
        "eagle-shared-context-service.exit",
        "ada99e4",
        "eagle_shared_context_service_4090.py",
    ),
    "eagle_readout_training": (
        "eagle_rollout_readout_4090/report.json",
        "37bd2a530ccf4b25e5bef51d8b56c87bc68a2d285b9aacd189648082eb589fe7",
        "eagle-rollout-readout.exit",
        "2c82261",
        "eagle_rollout_readout_4090.py",
    ),
    "eagle_readout_service": (
        "eagle_rollout_service_4090/report.json",
        "db834b28d89fb993bca2975ad2d9c751d41cb15ebe7d6a83a62bd92162d82894",
        "eagle-rollout-service.exit",
        "fd4f5dc",
        "eagle_rollout_service_4090.py",
    ),
}


def checked(relative, expected=None, size=None):
    path = (ROOT / relative).resolve(strict=True)
    path.relative_to(ROOT)
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    sha = digest.hexdigest()
    count = path.stat().st_size
    if (expected is not None and sha != expected) or (size is not None and size != count):
        raise ValueError(f"Recorded artifact changed: {relative}")
    return dict(path=str(path), bytes=count, sha256=sha)


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def main():
    assets = {}
    runs = {}
    raw = {}
    hardware = set()
    for key, (relative, sha, exit_file, revision, script) in RUNS.items():
        if (ROOT / exit_file).read_text().strip() != "0":
            raise ValueError(f"Missing successful run status for {key}")
        verified = checked(relative, sha)
        result = raw[key] = load(relative)
        hardware.add(result["hardware"])
        cases = result.get("cases", result.get("rows"))
        runs[key] = dict(result=verified, independent_cases=len(cases),
                         source_revision=revision, source_file=f"reproduce/aux4090/{script}",
                         scope=result["scope"])
        if "source_sha256" in result:
            runs[key]["source_sha256"] = result["source_sha256"]
    if hardware != {"NVIDIA GeForce RTX 4090"}:
        raise ValueError("Unexpected recorded auxiliary device")

    target_name = "qwen_public_receipt.json"
    target = assets["target_receipt"] = checked(target_name)
    for arm in ("dspark_context_fusion","eagle_context_fusion","eagle_readout_service"):
        if raw[arm]["target_receipt_sha256"] != target["sha256"]:
            raise ValueError(f"Different target identity in {arm}")
    if raw["eagle_verified_kv"]["target_sha256"] != target["sha256"]:
        raise ValueError("Different target identity in the KV experiment")

    teacher_configs = load("official_teacher_aux_receipt.json")
    for model, record in teacher_configs.items():
        for name, info in record["files"].items():
            path = f"{model}/{name}"
            assets[path] = checked(path, info["sha256"], info["size"])
    dspark = assets["dspark_qwen3_8b_block7/model.safetensors"]["sha256"]
    eagle = assets["eagle3_qwen3_8b_ttt7/model.safetensors"]["sha256"]
    if (raw["dspark_projected_head"]["teacher_weights_sha256"],
            raw["dspark_context_fusion"]["dspark_sha256"]) != (dspark,dspark):
        raise ValueError("Different official DSpark identity")
    if any(raw[arm]["teacher_sha256"] != eagle for arm in
           ("eagle_verified_kv","eagle_context_fusion","eagle_readout_training","eagle_readout_service")):
        raise ValueError("Different official EAGLE identity")

    kv = raw["eagle_verified_kv"]
    assets["verified_kv_basis"] = checked("eagle_live_cache_retry_4090/basis.pt",kv["axes_sha256"])
    archives = load("shared_context_fit_4090_r1/eagle.json")["exact_source_archives"]
    fit = raw["eagle_readout_training"]
    if (kv["train_sha256"],fit["train_sha256"],fit["confirm_sha256"]) != (
            archives["train_short"],archives["train_long"],archives["confirm_long"]):
        raise ValueError("Changed recorded training data lineage")
    for key, path in dict(train_short="target_bank_train.pt",dev_short="target_bank_development.pt",
                          dev_long="long_context_4090.pt",train_long="context_train_long.pt",
                          confirm_long="context_confirm_long.pt").items():
        assets[key] = checked(path,archives[key])

    ds_context = raw["dspark_context_fusion"]
    eg_context = raw["eagle_context_fusion"]
    if (eg_context["matched_dspark_panel_sha256"] != runs["dspark_context_fusion"]["result"]["sha256"]
            or ds_context["context_checkpoint_sha256"] != eg_context["context_checkpoint_sha256"]):
        raise ValueError("The two context comparisons must use the same recorded weights and paired panel")
    for arm, sha in eg_context["context_checkpoint_sha256"].items():
        assets[arm] = checked(f"shared_context_fit_4090_r1/{arm}.pt",sha)
    service = raw["eagle_readout_service"]
    if service["fit_receipt_sha256"] != runs["eagle_readout_training"]["result"]["sha256"]:
        raise ValueError("The service used a different paired training receipt")
    for arm, sha in service["decoder_sha256"].items():
        if sha != fit["fits"][arm]["checkpoint_sha256"]:
            raise ValueError("The measured decoder differs from the fitted decoder")
        assets[f"trained_{arm}"] = checked(f"eagle_rollout_readout_4090/{arm}.pt",sha)
    assets["readout_held_out_panel"] = checked("eagle_rollout_service_4090/prompt_panel.json",
                                               service["fresh_panel_sha256"])
    for key in ("eagle_context_fusion","eagle_readout_service"):
        folder = Path(RUNS[key][0]).parent
        ledger = folder/"cases.jsonl"
        cases = [json.loads(row) for row in (ROOT / ledger).read_text().splitlines()]
        if cases != raw[key]["rows"]:
            raise ValueError(f"Raw request ledger differs from the summary for {key}")
        assets[f"{key}_request_ledger"] = checked(ledger)

    source = load("deepspec_source_receipt.json")
    assets["deepspec_archive"] = checked(f"DeepSpec-{source['revision']}.tar.gz", source["archive_sha256"])
    out = ROOT / "auxiliary_run_receipt.json"
    with out.open("x",encoding="utf-8") as stream:
        json.dump(dict(hardware=next(iter(hardware)), deepspec_revision=source["revision"],
                       runs=runs, assets=assets,
                       scope="Verified RTX 4090 DeepSpec mechanism measurements and their retained "
                             "site-local datasets, model weights, and request ledgers."),
                  stream,indent=2)
    print(f"Verified {len(runs)} completed auxiliary runs and {len(assets)} linked artifacts.")
    print(checked(out.relative_to(ROOT)))


if __name__=="__main__":
    main()
