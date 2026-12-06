"""Assemble final local-friendly Phase III artifacts from completed runs only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

from benchmarks.paired_rom import file_digest, save_json

RAW = Path("results/raw")
ARMS = ("native", "rom", "rom_ft", "v2", "dflash", "eagle3", "dspark")
LABEL = dict(native="Native", rom="原 Q6", rom_ft="A0-FT", v2="B3",
             dflash="DFlash", eagle3="EAGLE-3", dspark="DSpark 静态")


def passed(run):
    folder = RAW / run
    if (folder / "status").read_text().strip() != "passed":
        raise ValueError(f"Unqualified source run: {run}")
    return folder


def long_markdown(path):
    x = json.loads(path.read_text())
    cells = {(r["arm"], r["width"], r["horizon"]): r for r in x["cells"]}
    shapes = ((1, 128), (4, 128), (16, 128), (1, 1024), (4, 1024), (16, 1024))
    if set(cells) != {(a, *k) for a in ARMS for k in shapes} or len(x["workload"]["unique_prompt_ids"]) != 16:
        raise ValueError("The final atomic horizon table is incomplete")
    table = [
        "## 独立固定长输出",
        "",
        "在独立密封面板中取 16 个不同提示。每次原子提交一组请求，强制生成 128 或 1,024 个词元，关闭 EOS，"
        "共同上下文上限 2,048。吞吐是全部已交付词元除以全部组的客户端墙钟时间，包含 prefill 与 drain，"
        "不包含加载和预热。该诊断不作为自然停止质量的证据。",
        "",
        "|方法|128 B1|128 B4|128 B16|1,024 B1|1,024 B4|1,024 B16|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in ARMS:
        row = [f"{cells[a, b, h]['raw_tokens_s']:.2f}" for b, h in shapes]
        table.append("|" + "|".join([LABEL[a], *row]) + "|")
    table.extend([
        "", "单位为 tok/s。以下只看 B=1、1,024-词元单元。",
        "",
        "|方法|草稿接受/轮|实际提交 u|目标查询/请求轮|对原 Q6 的配对吞吐比及 95% 区间|与 Native 严格逐词元一致|",
        "|---|---:|---:|---:|---:|---:|",
    ])
    def f(value, digits=3):
        return "—" if value is None else f"{value:.{digits}f}"

    for a in ARMS:
        v = cells[a, 1, 1024]
        ci = v["paired_ratio_ci95"]
        rounds = v["active_request_verifier_passes"]
        ratio = f"{v['paired_median_speedup_vs_q6']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
        queries = v["nominal_target_query_rows"] / rounds if rounds else None
        table.append("|" + "|".join([LABEL[a], f(v["accepted_per_verify"]), f(v["realized_u"]), f(queries, 0), ratio,
                                     f"{v['exact_sequences_vs_native']}/{v['requests']}"]) + "|")

    b3 = cells["v2", 1, 1024]
    fastest = max(("native", "dflash", "eagle3", "dspark"), key=lambda a: cells[a, 1, 1024]["raw_tokens_s"])
    ref = cells[fastest, 1, 1024]
    round_s = b3["output_tokens"] / b3["raw_tokens_s"] / b3["active_request_verifier_passes"]
    need = ref["raw_tokens_s"] * (1023 / 1024) * round_s
    table.extend([
        "", f"按 B3 实际 B=1 墙钟和验证轮数，等效每轮为 {round_s*1000:.2f} ms。若维持这个轮时，追平同格最快的"
        f" {LABEL[fastest]} 需要实际提交约 {need:.2f} 个词元/轮，实测 B3 为 {b3['realized_u']:.2f}。"
        "这是含 prefill 折摊的诊断估计，并非无条件门槛。观察到的主要缺口仍是连续命中，而非只有投影开销。",
        "", "配对区间以整个原子组为重采样单位。B=1 有 16 组、B=4 有 4 组、B=16 仅 1 组；"
        "单组只提供描述性读数，不填入虚假的区间。",
    ])
    return "\n".join(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-note", type=Path)
    args = parser.parse_args()
    dest = Path(os.environ["ROM_NEXT_RUN"])
    mechanism = passed("P3-R2-mechanism-summary-002")
    fixed = passed("P3-R4-fixed-report-001")
    natural = passed("P3-R4-natural-report-001")
    quality = passed("P3-R5-ifeval-report-001")
    horizon = passed("P3-R5-long-report-001")
    fit = passed("P3-R2-context-fit-4511") / "model"
    tables = passed("P3-R5-service-tables-001")
    survival = passed("P3-R2-pruned-survival-figure-001")
    latency = passed("P3-R5-serving-figure-001")
    core = Path("results/phase3_final/CORE_RESULTS.md")
    native = (args.native_note.read_text() if args.native_note else
              "新版 SGLang 原生 compact 不属于旧引擎主对照，不与主表拼接求加速比。")
    report = dest / "FINAL_RESULTS.md"
    report.write_text(core.read_text().strip() + "\n\n" + long_markdown(horizon / "horizon_summary.json") +
                      "\n\n## 原生 DSpark 兼容性参考\n\n" + native.strip() +
                      "\n\n## 复现入口\n\n主工作区保留在 /data/panxy/rom-spec/research/rom_spec_v2。"
                      "原始逐请求输出、命令、服务日志和 checkpoint 位于对应 results/raw/P3-* 目录。"
                      "本包含对比表、向量图、两个可直接加载的适配权重和 Git 源码快照。"
                      "权重需与原 qwen-scaled.pt 和冻住的目标模型配套使用，见源码内 phase3/README.md。\n",
                      encoding="utf-8")
    source = dest / "rom_spec_v2_source.zip"
    subprocess.run(["git", "archive", "--format=zip", "--prefix=rom-spec-v2/",
                    "-o", str(source), "HEAD"], check=True)
    members = {
        "FINAL_RESULTS.md": report,
        "service.csv": tables / "service.csv",
        "horizon_summary.csv": horizon / "horizon_summary.csv",
        "mechanism.csv": mechanism / "mechanism.csv",
        "closed_loop_survival.pdf": survival / "closed_loop_survival.pdf",
        "natural_serving_curves.pdf": latency / "natural_serving_curves.pdf",
        "weights/B3-seed4511.pt": fit / "B3.pt",
        "weights/A0FT-seed4511.pt": fit / "A0-FT.pt",
        "source/rom_spec_v2_source.zip": source,
        "data/mechanism_summary.json": mechanism / "mechanism_summary.json",
        "data/fixed_openloop_comparison.json": fixed / "openloop_comparison.json",
        "data/natural_openloop_comparison.json": natural / "openloop_comparison.json",
        "data/ifeval_strict.json": quality / "ifeval_paired_natural.json",
        "data/horizon_summary.json": horizon / "horizon_summary.json",
        "data/profile_q6.json": passed("P3-R4-profile-q6-001") / "profile_summary.json",
        "data/profile_b3.json": passed("P3-R4-profile-b3-001") / "profile_summary.json",
        "data/lifecycle_b3.json": passed("P3-R4-lifecycle-b3-001") / "lifecycle_summary.json",
    }
    if args.native_note:
        members["data/native_dspark_scope.md"] = args.native_note
    for run, file, name in (
        ("P3-O1-native-fa3-002", "native_fa3_probe.json", "native_fa3_probe.json"),
        ("P3-O1-native-static-sps-008", "sps.json", "native_static_sps.json"),
        ("P3-O1-native-compact-sps-001", "sps.json", "native_compact_sps.json"),
        ("P3-O1-native-compact-001", "upstream_serving.json", "native_compact_serving.json"),
    ):
        candidate = RAW / run
        if (candidate / "status").is_file() and (candidate / "status").read_text().strip() == "passed":
            members[f"data/{name}"] = candidate / file
    manifest = dest / "MANIFEST.json"
    save_json(manifest, dict(source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                             files={name: dict(sha256=file_digest(p), bytes=p.stat().st_size)
                                    for name, p in members.items()}))
    members["MANIFEST.json"] = manifest
    archive = dest / "rom_spec_v2_artifacts.zip"
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for name, p in members.items():
            z.write(p, name)
    with ZipFile(archive) as z:
        if z.testzip() is not None or set(z.namelist()) != set(members):
            raise ValueError("Final artifact archive failed its verification")
    with ZipFile(source) as z:
        if z.testzip() is not None or "rom-spec-v2/phase3/README.md" not in z.namelist():
            raise ValueError("Source archive failed its verification")
    (dest / "SHA256SUMS").write_text(f"{file_digest(archive)}  {archive.name}\n{file_digest(source)}  {source.name}\n",
                                   encoding="utf-8")
    print(f"Verified {len(members)} artifact members, source archive and final report", flush=True)


if __name__ == "__main__":
    main()
