"""Verify and package the actual Phase IV model, paired measurements and source."""

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import zipfile

from benchmarks.paired_rom import file_digest, save_json


RAW=Path("results/raw")
ARMS=("native","rom","rom_ft","dflash","eagle3","dspark","v3")
NAMES=dict(native="Native",rom="Q6",rom_ft="A0-FT",dflash="DFlash",eagle3="EAGLE-3",dspark="DSpark",v3="ROM-Spec v3")
RECORDS={
  "selection":("P4-R4-deployment-selection-001","deployment_selection.json"),
  "development":("P4-R4-dev-matrix-001","evaluation.json"),
  "confirmation":("P4-R5-confirm-001","evaluation.json"),
  "matched_confirmation":("P4-R5-512-matched-confirm-001","evaluation.json"),
  "horizons":("P4-R5-horizon-comparison-001","paired_horizons.json"),
  "context":("P4-R5-context-comparison-001","paired_horizons.json"),
  "context_panel":("P4-R3-context-panel-001","context_panel.json"),
  "fixed":("P4-R5-fixed-comparison-001","openloop_comparison.json"),
  "natural":("P4-R5-natural-comparison-001","openloop_comparison.json"),
  "mixed":("P4-R5-mixed-comparison-001","openloop_comparison.json"),
  "mixed_panel":("P4-R3-mixed-panel-001","mixed_arrivals.json"),
  "quality":("P4-R5-ifeval-001","ifeval_paired_natural.json"),
  "profile":("P4-R5-live-profile-001","profile_summary.json"),
  "stopping":("P4-R5-stopping-001","stopping.json"),
  "cache_recompute":("P4-R5-cache-recompute-001","cache_recompute.json"),
  "witness":("P4-R5-decision-witness-001","first_divergences.json"),
  "seed_effects":("P4-R4-affine-seeds-001","affine_seed_effects.json"),
  "data":("P4-R3-raw-data-fingerprints-001","raw_data_sha256.json"),
  "data_d1":("P4-R1-D1-exposure-001","data_exposure.json"),
  "data_d1l":("P4-R2-D1L-exposure-001","data_exposure.json"),
  "teacher_mass":("P4-R3-teacher-mass-001","teacher_mass.json"),
  "long_data_effect":("P4-R4-long-data-effect-001","long_data_attribution.json"),
  "compact_reference":("P3-O1-native-compact-001","upstream_serving.json"),
}


def data_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_run(run):
    folder=RAW/run
    if (folder/"status").read_text().strip()!="passed":
        raise ValueError(f"Release prerequisite {run} is not a passed measurement")
    for name in ("command.txt","run.log","code_commit.txt","wall_seconds"):
        if not (folder/name).is_file():
            raise ValueError(f"Incomplete run provenance: {run}/{name}")
    return folder


def f(value,digits=2):
    return "—" if value is None else f"{value:.{digits}f}"


def pct(value):
    return "—" if value is None else f"{100*value:.2f}%"


def interval(values,digits=2):
    return "—" if values is None else f"[{values[0]:.{digits}f}, {values[1]:.{digits}f}]"


def training_ledger():
    runs=("P4-R3-128-transfer-002","P4-R5-128-loss-controls-001","P4-R3-256-affine-main-001","P4-R3-256-warm-main-001",
                            "P4-R3-256-query-free-001","P4-R3-256-long-mix-001","P4-R3-512-capacity-001","P4-R3-256-D1-extra-001",
          "P4-R3-256-affine-seed2-001","P4-R3-256-affine-seed3-001")
    ledger=[]
    for run in runs:
        folder=check_run(run)
        recipe=data_file(folder/"fit_protocol.json")
        for arm,item in data_file(folder/"fit_summary.json")["arms"].items():
            checkpoint=folder/f"{arm}.pt"
            if file_digest(checkpoint)!=item["weights_sha256"]:
                raise ValueError(f"Model checkpoint changed for {run}/{arm}")
            curve=item["curve"]
            if curve and curve[-1]["update"]!=recipe["updates"]:
                raise ValueError(f"Requested training budget not observed for {run}/{arm}")
            arch=item["config"]["architecture"]
            m=item["metrics"]
            validation=[]
            for path in sorted(folder.glob(f"{arm}-val-*.json")):
                view=data_file(path)["metrics"]
                validation.append(dict(update=int(path.stem.rsplit("-",1)[1]),
                                      all=view["all"]["tree_accepted"],
                                      late=view["late_offsets_128plus"]["tree_accepted"]))
            if curve:
                validation.append(dict(update=curve[-1]["update"],all=m["all"]["tree_accepted"],
                                       late=m["late_offsets_128plus"]["tree_accepted"]))
            ledger.append(dict(arm=arm,run=run,seed=recipe["seed"],rank=arch["rank"],history=arch["history"],
               layers=arch["layers"],shortlist=recipe["shortlist"],train_windows=recipe["updates"]*recipe["batch"] if curve else 0,
               exposed_positions=int(sum(row["weighted_ce_kd_and_positions"][-1] for row in curve)),
               optimizer_updates=curve[-1]["update"] if curve else 0,train_prompts=recipe["train_prompts"],
               weights=snapshot(checkpoint),trainable_params=item["trainable_params"],
               fit_seconds=curve[-1]["elapsed_seconds"] if curve else 0.,
               dev_q6=m["all"]["tree_accepted"],dev_late_q6=m["late_offsets_128plus"]["tree_accepted"],
               curve=curve,validation=validation,recipe=recipe))
    return ledger


def matched_live_panels():
    from phase4.horizon_report import align, index, median_ci, runtime

    documented=[]
    for label,model_id,control_id in (
        ("rank 512：显式仿射 / 无仿射","P4-R4-affine-live-AR3-001","P4-R4-affine-live-C2-001"),
        ("rank 256：分支 Attention / 原 Q6","P4-R3-trained-pilot-AR2-001","P4-R3-trained-pilot-Q6-001"),
    ):
        model,control=check_run(model_id),check_run(control_id)
        p,left,_=index(model)
        q,right,_=index(control)
        if runtime(p)!=runtime(q) or left.keys()!=right.keys() or p["cap"]!=q["cap"] or p["workload_role"]!="development":
            raise ValueError("The matched live comparisons must use the same physical verifier and late development prompts")
        by_batch=[]
        for B in sorted({key[0] for key in left}):
            rows=[(v,right[key]) for key,v in left.items() if key[0]==B]
            pairs=[align(a,b) for a,b in rows]
            accepted=lambda i:sum(v[i]["accepted_drafts"] for v in rows) / sum(v[i]["verification_row_passes"] for v in rows)
            speedup=median_ci([a["raw_tokens_s"]/b["raw_tokens_s"] for a,b in rows])
            by_batch.append(dict(batch=B,groups=len(rows),model_accepts=accepted(0),control_accepts=accepted(1),
                               model_throughput=median_ci([a["raw_tokens_s"] for a,_ in rows]),
                               control_throughput=median_ci([b["raw_tokens_s"] for _,b in rows]),
                               paired_speedup=speedup,exact_sequences=sum(a for a,_ in pairs),
                               sequences=sum(b for _,b in pairs)))
        documented.append(dict(label=label,model=snapshot(model/"horizon_results.json"),
                               control=snapshot(control/"horizon_results.json"),by_batch=by_batch))
    return documented


def summarize(data):
    choice=data["selection"]["selected"]
    chosen=data["confirmation"]["arms"]["v3"]
    conf=chosen["config"]["architecture"]
    shape="x".join(map(str,choice["tree"]))
    cohort=data["data"]["verified_counts"]
    width=choice["tree"][2]
    hs=data["horizons"]["cells"]
    beats=lambda control: sum(r["paired_speedup"][control]["median"]>1. for r in hs)
    best=sum(r["paired_speedup"][r["strongest_control_by_median"]]["median"]>1. for r in hs)
    nat=data["natural"]["rates"]
    strongest_wins=sum(r["arms"]["v3"]["median"]["slo_tokens_s"] >
                       r["arms"][r["strongest_control"]]["median"]["slo_tokens_s"] for r in nat)
    qual=data["quality"]["comparisons"]
    strongest={r["strongest_control_by_median"] for r in hs}|{r["strongest_control"] for r in nat}
    noninferior=all(qual[a]["meets_bounded_endpoint"] for a in strongest|{"native"})
    decision="尚未达到本轮部署条件。"
    if noninferior and (best or strongest_wins):
        decision="部分组合获得吞吐优势并达到本面板质量门槛，具体范围见下表。"
    out=[
     "# ROM-Spec v3 研究结果","",
     decision,
     f"长输出实测覆盖 {len(hs)} 个批量与长度组合。v3 在 {beats('native')} 个组合快于 Native，"
     f"在 {beats('rom')} 个组合快于原 Q6，在 {best} 个组合快于该组合的最强对照。"
     f"自然结束的连续批处理中，v3 在 {strongest_wins}/{len(nat)} 个到达率上的 SLO 合格吞吐高于最强对照。",
     "",
     f"冻结部署使用 {choice['label']}，POD rank {conf['rank']}，{conf['layers']} 层，历史窗口 {conf['history']}，物理验证宽度 {width}。"
     f"离线确认集含 {chosen['independent_tasks']} 道独立任务。实测使用单张 NVIDIA A40 和 Qwen3-8B BF16，主引擎为共享 SGLang v0.5.12。",
     "",
     f"两批训练语料共 {cohort['train_prompts']:,} 条，保存 {cohort['train_positions']:,} 个实际消费位置、"
     f"{cohort['train_greedy_labels']:,} 个真实下一词元标签和 {cohort['train_kd_aligned']:,} 个可蒸馏位置。",
     "概率蒸馏使用同一短表中的观测支持和尾概率桶。训练状态与分支 KV 进行多步自回馈。",
     "验证集 8K、16K 和 32K 短表的平均尾桶概率依次为 "
     + "、".join(pct(data["teacher_mass"]["statistics"]["dev"][str(v)]["all"]["other_bucket"]["mean"])
                 for v in (8192,16384,32768))+"。",
     "",
     "## 训练规模","",
     f"D1 和长轨迹补集共生成 {data['data_d1']['totals']['generated']+data['data_d1l']['totals']['generated']:,} 个词元，"
     f"包括训练、开发和确认切分。"
     f"A40 数据生成与教师重放各用 {data['data_compute']['generation_gpu_hours']:.2f} 和 "
     f"{data['data_compute']['replay_gpu_hours']:.2f} 个 GPU 小时。",
     "各域数量、自然结束和深度覆盖见 data_d1 与 data_d1l。学习曲线随附 SVG。","",
     "| 模型 | rank | 层数 | 训练提示 | 更新 | 递推位置 | 草稿参数 | GPU 小时 | 开发 Q6 A |",
     "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in data["training"]:
        if item["seed"]!=881:
            continue
        out.append(f"| {item['arm']} | {item['rank']} | {item['layers']} | {item['train_prompts']:,} | "
                   f"{item['optimizer_updates']:,} | {item['exposed_positions']:,} | "
                   f"{item['trainable_params']:,} | {f(item['fit_seconds']/3600,3)} | {f(item['dev_q6'],3)} |")
    r128={row["arm"]:row for row in data["training"] if row["rank"]==128 and row["seed"]==881}
    out+=["","rank 128 固定相同训练提示、抽样种子和 5,000 步时，开发集接受长度如下。","",
          "| 训练监督 | 原始推进器 | Cross-Attention 推进器 |",
          "|---|---:|---:|"]
    for loss,original,attention in (
        ("CE + 0.15 POD 坐标损失","A1","AR1M"),
        ("CE","A3","AR1CE"),
        ("CE + 粗粒化 KL","A4","AR1"),
    ):
        out.append(f"| {loss} | {f(r128[original]['dev_q6'],3)} | {f(r128[attention]['dev_q6'],3)} |")
    long=data["long_data_effect"]["task_cluster_bootstrap"]
    a,b=(long[k]["accepted"] for k in ("all","late_offsets_128plus"))
    out+=["",f"从同一检查点各续训 4,000 步，两组都固定采 40% 晚锚点。"
             f"纳入长轨迹补集后，开发集平均接受差为 {f(a['estimate'],3)} {interval(a['ci95'],3)}，"
             f"晚段配对差为 {f(b['estimate'],3)} {interval(b['ci95'],3)}。"]
    out+=["","## 独立真实轨迹","",
     "| 方法 | 锚点 | 平均接受草稿 | 128 词元后平均接受 | 4 步存活 | 8 步存活 |",
     "|---|---:|---:|---:|---:|---:|",
    ]
    for name, arm in data["confirmation"]["arms"].items():
        m=arm["scores"][shape]["metrics"]
        a=m["all"]
        out.append(f"| {name} | {a['anchors']} | {f(a['tree_accepted'],3)} | "
                   f"{f(m['late_offsets_128plus']['tree_accepted'],3)} | {pct(a['survival'][3])} | {pct(a['survival'][7])} |")
    out+=["","表中的存活率来自自由生成的主链。树接受量使用完整可达候选并排除目标已知的锚点。","",
          "| 确认子集 | 有效锚点 | v3 平均接受 | Q6 平均接受 | 同参数 Transformer 平均接受 | v3 八步主链存活 |",
          "|---|---:|---:|---:|---:|---:|"]
    confirmation=data["confirmation"]["arms"]
    transformer=next(a for a in confirmation if a.startswith("C2"))
    for axis in ("offset_0","offset_12","offset_32","offset_128","offset_256","offset_512","offset_1024",
                 "domain_math","domain_code","domain_qa","domain_instruction"):
        subset=[confirmation[arm]["scores"][shape]["metrics"][axis]
                for arm in ("v3","Q6",transformer)]
        name={"math":"数学","code":"代码","qa":"问答","instruction":"指令"}.get(axis.split("_")[1])
        label=name or f"输出偏移 {axis.split('_')[1]}"
        means=" | ".join(f(d["tree_accepted"],3) for d in subset)
        out.append(f"| {label} | {subset[0]['anchors']} | {means} | {pct(subset[0]['survival'][7])} |")
    out+=["","选定模型的历史、分支和窗口消融按父题配对。","",
          "| 比较 | 全锚点接受差及 95% 区间 | 晚锚点接受差及 95% 区间 |",
          "|---|---:|---:|"]
    for name,diag in chosen["scores"][shape]["ablations"].items():
        e=diag["paired_normal_minus_control"]
        a,b=(e[k]["accepted"] for k in ("all","late_offsets_128plus"))
        out.append(f"| 完整模型 − {name} | {f(a['estimate'],3)} {interval(a['ci95'],3)} | "
                   f"{f(b['estimate'],3)} {interval(b['ci95'],3)} |")
    for name,comparison in data["confirmation"]["pairwise"].items():
        a,b=(comparison[shape][k]["accepted"] for k in ("all","late_offsets_128plus"))
        out.append(f"| 完整模型 − {name} | {f(a['estimate'],3)} {interval(a['ci95'],3)} | "
                   f"{f(b['estimate'],3)} {interval(b['ci95'],3)} |")
    out+=["","## 同参数量的显式推进器比较","",
          "| 初始化种子 | 显式推进器 | 无仿射 Transformer | 配对差及 95% 区间 |",
          "|---|---:|---:|---:|"]
    for r in data["seed_effects"]["replicas"]:
        effect=r["effect"]["all"]["accepted"]
        out.append(f"| {r['seed']} | {f(r['dev_tree']['AR3'],3)} | {f(r['dev_tree']['C2'],3)} | "
                   f"{f(effect['estimate'],3)} {interval(effect['ci95'],3)} |")
    matched_conf=data["matched_confirmation"]
    effect=matched_conf["pairwise"]["C2equal"][shape]
    all_effect,late_effect=(effect[key]["accepted"] for key in ("all","late_offsets_128plus"))
    out+=["",f"在同样的 5,000 步、{data['matched_checkpoint_params']:,} 个训练参数与验证树下，"
          f"所部署检查点比 C2 每轮多接受 {f(all_effect['estimate'],3)} 个草稿词元，"
          f"95% 配对区间 {interval(all_effect['ci95'],3)}。"
          f"晚锚点的差为 {f(late_effect['estimate'],3)} {interval(late_effect['ci95'],3)}。"]
    out+=["","### 相同验证宽度的晚前缀上线检查","",
          "八条独立开发轨迹从真实第 256 个词元处接续，验证宽度固定为 6。B=4 的两个组用于描述。",
          "",
          "| 配对 | B | 平均接受（模型 / 对照） | tokens/s（模型 / 对照） | 配对中位相对吞吐 |",
          "|---|---:|---:|---:|---:|"]
    for panel in data["matched_live"]:
        for r in panel["by_batch"]:
            out.append(f"| {panel['label']} | {r['batch']} | {f(r['model_accepts'],3)} / {f(r['control_accepts'],3)} | "
                       f"{f(r['model_throughput']['median'])} / {f(r['control_throughput']['median'])} | "
                       f"{f(r['paired_speedup']['median'],3)}× |")
    out+=["","## 长输出真实吞吐","",
          "每单元输出 tokens/s 为配对请求组中位数。每组包括 prefill 和输出排空。B=16 的一个独立组提供描述值。",
          "",
          "| B | 输出长度 | "+" | ".join(NAMES[x] for x in ARMS)+" | v3 / 最快对照及重选 95% 区间 |",
          "|---:|---:|"+"---:|"*len(ARMS)+"---|"]
    for r in data["horizons"]["cells"]:
        top=r["strongest_control_by_median"]
        ratio=r["paired_speedup"][top]
        values=" | ".join(f(r["arms"][x]["throughput"]["median"]) for x in ARMS)
        out.append(f"| {r['batch']} | {r['output_tokens_each']} | {values} | "
                   f"{f(ratio['median'],3)}× {interval(r['strongest_selection_adjusted_ci95'],3)} · {NAMES[top]} |")
    out+=["","| B | 输出长度 | v3 每槽平均接受 | v3 实际提交 $u$ | v3 总峰值 GiB | DSpark 总峰值 GiB |",
          "|---:|---:|---:|---:|---:|---:|"]
    for r in data["horizons"]["cells"]:
        v=r["arms"]["v3"]
        d=r["arms"]["dspark"]
        out.append(f"| {r['batch']} | {r['output_tokens_each']} | {f(v['accepted_per_active_slot'],3)} | "
                   f"{f(v['realized_u'],3)} | {f(v['peak_nvml_bytes']/2**30)} | {f(d['peak_nvml_bytes']/2**30)} |")
    focus=next(row for row in hs if row["batch"]==1 and row["output_tokens_each"]==1024)
    ours=focus["arms"]["v3"]
    external=focus["arms"]["dspark"]
    round_ms=ours["wall_ms_per_verifier_pass"]
    if round_ms and ours["throughput"]["median"] < external["throughput"]["median"]:
        u_needed=external["throughput"]["median"]*round_ms/1000
        out+=["",f"B=1、1,024 词元时，每轮实交付 {f(ours['realized_u'],3)} 个词元，"
                 f"等效轮时 {f(round_ms)} ms，包含 prefill、调度与排空的摊销。"
                 f"若轮时维持该水平，追平 DSpark 的实测中位吞吐需要约 {f(u_needed,2)} 个词元每轮。"]
    out+=["","## 固定输入长度的成本","",
          "B=1，每个组合含四个独立参考上下文，结果为 tokens/s 中位数。包含整个 prefill 与固定输出。该面板用于成本测量。","",
          "| 输入词元 | 输出词元 | "+" | ".join(NAMES[x] for x in ARMS)+" | v3 / 最快对照 |",
          "|---:|---:|"+"---:|"*len(ARMS)+"---:|"]
    for r in sorted(data["context"]["cells"],key=lambda x:(x["input_tokens_each"],x["output_tokens_each"])):
        top=r["strongest_control_by_median"]
        values=" | ".join(f(r["arms"][x]["throughput"]["median"]) for x in ARMS)
        out.append(f"| {r['input_tokens_each']} | {r['output_tokens_each']} | {values} | "
                   f"{f(r['paired_speedup'][top]['median'],3)}× · {NAMES[top]} |")
    out+=["","## 固定到达流量","",
          "三个独立轨迹块按原 Phase II 到达计划执行。表中吞吐为符合主 SLO 的输出词元每秒。","",
          "| 请求每秒 | "+" | ".join(NAMES[x] for x in ARMS)+" | v3 / 最强及重选 95% 区间 |",
          "|---:|"+"---:|"*len(ARMS)+"---|"]
    for r in data["fixed"]["rates"]:
        top=r["strongest_control"]
        values=" | ".join(f(r["arms"][x]["median"]["slo_tokens_s"]) for x in ARMS)
        ratio=r["paired"][top]["effects"]["slo_tokens_s"]["ratio"]["estimate"]
        out.append(f"| {r['rate']:.3f} | {values} | "
                   f"{f(ratio,3)}× {interval(r['strongest_goodput_ratio_ci95'],3)} · {NAMES[top]} |")
    out+=["","## 自然结束的连续批处理","",
          "SLO 使用 TTFT ≤1 秒以及 TPOT ≤80 毫秒。合格吞吐量为满足两项限制的请求产生的词元数每秒。",
          "",
          "| 请求每秒 | "+" | ".join(NAMES[x] for x in ARMS)+" | v3 / 最强对照及重选 95% 区间 |",
          "|---:|"+"---:|"*len(ARMS)+"---|"]
    for r in data["natural"]["rates"]:
        values=" | ".join(f(r["arms"][x]["median"]["slo_tokens_s"]) for x in ARMS)
        top=r["strongest_control"]
        effects=r["paired"][top]["effects"]["slo_tokens_s"]["ratio"]
        out.append(f"| {r['rate']:.3f} | {values} | {f(effects['estimate'],3)}× "
                   f"{interval(r['strongest_goodput_ratio_ci95'],3)} · {NAMES[top]} |")
    out+=["","| 请求每秒 | v3 p95 TTFT ms | v3 p95 TPOT ms | v3 峰值 GiB | 最强峰值 GiB |",
          "|---:|---:|---:|---:|---:|"]
    for r in nat:
        v=r["arms"]["v3"]
        best_arm=r["arms"][r["strongest_control"]]
        median=v["median"]
        tv=lambda key: median[key]*1000 if median[key] is not None else None
        peak=lambda entry: entry["peak_nvml_used_bytes"]/2**30 if entry["peak_nvml_used_bytes"] else None
        out.append(f"| {r['rate']:.3f} | {f(tv('ttft_s_p95'))} | {f(tv('tpot_s_p95'))} | "
                   f"{f(peak(v))} | {f(peak(best_arm))} |")
    out+=["","## 独立混合任务的自然流量","",
          "该面板从封存确认任务中抽取 96 条，数学、代码、问答和指令各 24 条。每个负载使用三个独立到达块。",
          "",
          "| req/s | "+" | ".join(NAMES[x] for x in ARMS)+" | v3 / 最强及重选 95% 区间 | v3 GPU 小时/百万合格词元 |",
          "|---:|"+"---:|"*len(ARMS)+"---|---:|"]
    for r in data["mixed"]["rates"]:
        values=" | ".join(f(r["arms"][x]["median"]["slo_tokens_s"]) for x in ARMS)
        top=r["strongest_control"]
        ratio=r["paired"][top]["effects"]["slo_tokens_s"]["ratio"]
        cost=r["arms"]["v3"]["median"]["gpu_hours_per_million_slo_tokens"]
        out.append(f"| {r['rate']:.3f} | {values} | {f(ratio['estimate'],3)}× "
                   f"{interval(r['strongest_goodput_ratio_ci95'],3)} · {NAMES[top]} | {f(cost,3)} |")
    mixed_mid=next(r for r in data["mixed"]["rates"] if abs(r["rate"]-4.739)<.001)
    natural_mid=next(r for r in nat if abs(r["rate"]-mixed_mid["rate"])<1e-8)
    out+=["","两类自然任务在共同中负载下的实际提交与服务成本。$u$ 按活跃验证槽计，排除 prefill 首词元。","",
          "| 面板 | v3 $u$ | DSpark $u$ | v3 GPU 小时/百万合格词元 | Native 同口径 | DSpark 同口径 |",
          "|---|---:|---:|---:|---:|---:|"]
    for name,row in (("IFEval",natural_mid),("混合任务",mixed_mid)):
        a={k:v["median"] for k,v in row["arms"].items()}
        u=" | ".join(f(a[k]["realized_u"],3) for k in ("v3","dspark"))
        cost=" | ".join(f(a[k]["gpu_hours_per_million_slo_tokens"],3) for k in ("v3","native","dspark"))
        out.append(f"| {name} | {u} | {cost} |")
    out+=["","随附 JSON 保留完成率、请求吞吐、TTFT、TPOT、ITL、流式输出间隔及 E2E 的分位数。",
          "ITL 依据客户端到达时间计算。同一 SSE 帧中的词元共享时间戳。",
          "DSpark 使用官方 Qwen3-8B 权重以及该共享引擎中的静态验证路径。"]
    compact=data["compact_reference"]
    from statistics import median

    readings=[]
    for B in (1,4,16):
        rows=[x["raw_tokens_s"] for x in compact["results"] if x["width"]==B]
        readings.append(f"B={B} 为 {f(median(rows))} 词元/秒（{len(rows)} 组）")
    out+=["","旧阶段记录了 SGLang v0.5.16、FA3 与官方 DSpark 原生 compact 模式下的 "
          "128 词元诊断。"+"，".join(readings)+"。此处仅列原始吞吐，主表配对仍使用共享引擎。",
          "",
          "## IFEval 严格评分","",
          "| 对照 | v3 通过 | 对照通过 | 样本 | 配对差 | 家族校正单侧 95% 下界 | 达到 −2 pp |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for name,r in data["quality"]["comparisons"].items():
        out.append(f"| {NAMES[name]} | {r['candidate_passed']} | {r['control_passed']} | {r['examples']} | "
                   f"{pct(r['delta'])} | {pct(r['familywise_one_sided_95_lower'])} | "
                   f"{'达到' if r['meets_bounded_endpoint'] else '未达到'} |")
    out+=["","## 解码关键路径","",
          "| B | 逐轮 GPU 时间 ms | 目标前向 ms | 草稿图 ms | 历史读入 ms | 已验证 KV 写入 ms |",
          "|---|---:|---:|---:|---:|---:|"]
    for batch,cell in data["profile"]["cells"].items():
        part=lambda key: cell["phases"].get(key,{}).get("stream_ms")
        stages=" | ".join(f(part(key),3) for key in ("target_forward","draft_graph","rom_cache_read",
                                                     "selected_projection_history_commit"))
        out.append(f"| {batch} | {f(cell['stream_round_median_ms'],3)} | {stages} |")
    out+=["","| B | 读取已投影历史 ms | 重算历史投影 ms | 草稿图 ms | 草稿 eager ms | 每请求 KV KiB |",
          "|---:|---:|---:|---:|---:|---:|"]
    for row in data["cache_recompute"]["points"]:
        timing=row["timing"]
        data_ms=" | ".join(f(timing[name]["median_gpu_ms"],4) for name in (
            "cached_history","reencode_history","cached_proposal","eager_cached_proposal"))
        out.append(f"| {row['batch']} | {data_ms} | {f(row['kv_bytes_per_request']/1024,1)} |")
    out+=["","上述草稿匹配同一已验证前缀。CUDA 时间间隔包含内核之间的启动空档。"]
    mem=data["serving_memory"]
    load=mem["resident"]
    mib=lambda k:f(load[k]/2**20,3)
    out+=["",f"v3 草稿模型的 BF16 学习参数为 {mib('parameter_bytes')} MiB，"
             f"模型固定缓冲为 {mib('frozen_buffer_bytes')} MiB，"
             f"已验证历史环形缓存为 {mib('committed_ring_bytes')} MiB，投影矩阵为 {mib('projection_bytes')} MiB。",
          "各形状的图输入、分支暂存和捕获时 PyTorch 分配器预留变化见 serving_memory.json。",
          "整体 GPU 峰值按 NVML 采样。图捕获时分配器预留变化与逻辑张量占用使用不同口径。"]
    witness=data["witness"]
    reproduced=witness["replicated_with_observed_target_winners"]
    out+=["",f"针对 {witness['scored']} 个输出首次分歧做了真实同前缀重放。"
          f"其中 {reproduced} 个在两条路径上都复现了各自的完整目标 argmax。"]
    matched=[s["abs_gap_in_bf16_steps"] for job in witness["fixtures"] for arm in witness["arms"].values()
             if arm[job["id"]]["observed_target_winner"] for s in arm[job["id"]]["scores"]
             if s["abs_gap_in_bf16_steps"] is not None]
    if matched:
        out.append(f"所记录的两候选分数差为 {min(matched):.2g}–{max(matched):.2g} 个局部 BF16 间距。该诊断限于所测前缀。")
    out+=["","最强对照按每个批量、输出长度或负载实测确定。"
          "所有服务结论的适用范围为本轮 Qwen3-8B、A40 和给定 SGLang 配置。"]
    return "\n".join(out)+"\n"


def snapshot(path):
    return dict(path=str(path.resolve()),sha256=file_digest(path),bytes=path.stat().st_size)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--retry",nargs="*",default=[],metavar="ORIGINAL=RETRY")
    args=p.parse_args()
    rewrites=dict(v.split("=",1) for v in args.retry)
    out=Path(os.environ["ROM_NEXT_RUN"])
    tables={key:check_run(rewrites.get(run,run))/file for key,(run,file) in RECORDS.items()}
    data={name:data_file(path) for name,path in tables.items()}
    for arm in ARMS:
        check_run(f"P4-R5-serve-{arm}-001")
        check_run(f"P4-R5-long-{arm}-001")
        ctx_id=f"P4-R5-context-{arm}-001"
        check_run(rewrites.get(ctx_id,ctx_id))
    data["matched_live"]=matched_live_panels()
    tables["matched_live"]=out/"matched_live_development.json"
    save_json(tables["matched_live"],data["matched_live"])
    data["training"]=training_ledger()
    tables["training"]=out/"training_ledger.json"
    save_json(tables["training"],data["training"])
    cost={}
    for field in ("generation","replay"):
        family=("P4-R0-D1-generate-001","P4-R1-D1-generate-rest-001","P4-R2-D1L-generate-001") if field=="generation" else (
                "P4-R1-D1-bank-core-001","P4-R1-D1-bank-rest-001","P4-R2-D1L-bank-001")
        seconds={r:int((check_run(r)/"wall_seconds").read_text()) for r in family}
        cost[field]=seconds
        cost[f"{field}_gpu_hours"]=sum(seconds.values())/3600
    tables["data_compute"]=out/"data_compute.json"
    save_json(tables["data_compute"],cost)
    data["data_compute"]=cost
    choice=data["selection"]["selected"]
    model=Path(choice["checkpoint"])
    if file_digest(model)!=choice["sha256"]:
        raise ValueError("Frozen model changed at release")
    if data["confirmation"]["arms"]["v3"]["sha256"]!=choice["sha256"]:
        raise ValueError("The confirm panel did not use the serving model")
    matched=data["matched_confirmation"]
    arms=data_file(check_run("P4-R3-512-capacity-001")/"fit_summary.json")["arms"]
    control=arms["C2"]
    fit=arms["AR3"]
    if (fit["periodic_best_dev"]["update"] != control["periodic_best_dev"]["update"]
        or fit["periodic_best_dev"]["update"] != 5000
        or fit["trainable_params"] != control["trainable_params"]
        or matched["arms"]["v3"]["sha256"] != choice["sha256"]
        or matched["arms"]["C2equal"]["sha256"] != control["periodic_best_dev"]["weights_sha256"]
        or matched["shapes"] != [choice["tree"]] or matched["split"] != "confirm"
        or matched["arms"]["C2equal"]["independent_tasks"] != data["confirmation"]["arms"]["v3"]["independent_tasks"]):
        raise ValueError("The selected-checkpoint confirmation needs the exactly matched recipe")
    data["matched_checkpoint_params"]=fit["trainable_params"]
    for task in ("horizons","context","fixed","natural","mixed","quality"):
        if set(data[task]["receipts"])!=set(ARMS):
            raise ValueError(f"Incomplete formal baseline matrix in {task}")
    for name in ("fixed","natural","mixed","quality"):
        if data[name]["receipts"]["v3"]["deployment"]["v3"]["checkpoint_sha256"]!=choice["sha256"]:
            raise ValueError(f"{name} did not use the frozen serving model")
    for name in ("horizons","context"):
        if data[name]["receipts"]["v3"]["args"]["v3"]["checkpoint_sha256"]!=choice["sha256"]:
            raise ValueError(f"{name} measured different weights")
    observed={(r["batch"],r["input_tokens_each"],r["output_tokens_each"]) for r in data["context"]["cells"]}
    expected={(1,n,h) for n in data["context_panel"]["lengths"] for h in (128,512)}
    if observed!=expected or any(
        r["args"]["inputs_sha256"]!=file_digest(tables["context_panel"]) for r in data["context"]["receipts"].values()
    ):
        raise ValueError("Missing measured controlled-context cells or changed prompts")
    events=check_run("P4-R5-serve-v3-001")/"drafter_graph.jsonl"
    entries=[json.loads(line) for line in events.open()]
    resident=next(row for row in entries if row["event"]=="loaded")
    if resident["checkpoint_sha256"]!=choice["sha256"]:
        raise ValueError("Serving memory belongs to different weights")
    data["serving_memory"]=dict(resident=resident,graph_captures=[row for row in entries if row["event"]=="capture"],
                                serving_log=snapshot(events))
    tables["serving_memory"]=out/"serving_memory.json"
    save_json(tables["serving_memory"],data["serving_memory"])
    basis=Path(data["data"]["bases"][data["confirmation"]["basis_sha256"]]["path"])
    original=Path("artifacts/qwen-scaled.pt")
    weights={"selected.pt": model, "basis.pt": basis, "original_rom.pt": original}
    checkpoint_receipt=data["confirmation"]["arms"]["v3"]["config"]
    if file_digest(original)!=checkpoint_receipt["base_sha256"] or file_digest(basis)!=data["confirmation"]["basis_sha256"]:
        raise ValueError("Projected head and original ROM dependencies must match the frozen archive")
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    source=subprocess.check_output(["git","archive","--format=zip",commit])
    md=out/"phase4_results.md"
    md.write_text(summarize(data),encoding="utf-8")
    from phase4.learning_curves import plot

    figure=out/"rom_spec_v3_results.svg"
    plot(data,NAMES,figure)
    fingerprint=dict(source_commit=commit,selection=choice,records={n:snapshot(path) for n,path in tables.items()},
                     trained_weights={n:snapshot(path) for n,path in weights.items()},
                     base_target="/data/panxy/deim-anderson-20261202/models/Qwen3-8B",
                     serving_overlay=str(Path("external/sglang-v0.5.12-dspark").resolve()),
                     raw_root=str(RAW.resolve()), raw_data_checksum_index=str(tables["data"].resolve()))
    manifest=out/"phase4_release.json"
    save_json(manifest,fingerprint)
    pack=out/"rom_spec_v3_source_and_results.zip"
    with zipfile.ZipFile(pack,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        with zipfile.ZipFile(io.BytesIO(source)) as git_zip:
            for name in git_zip.namelist():
                if not name.endswith("/"):
                    z.writestr(f"source/{name}",git_zip.read(name))
        for key,path in tables.items():
            z.write(path,f"results/{key}.json")
        z.write(md,md.name)
        z.write(figure,figure.name)
        z.write(manifest,manifest.name)
        z.write("EXPERIMENT_LOG.md","EXPERIMENT_LOG.md")
    with zipfile.ZipFile(pack) as z:
        fault=z.testzip()
        if fault:
            raise ValueError(f"Source package integrity failure: {fault}")
    weights_pack=out/"rom_spec_v3_weights.zip"
    with zipfile.ZipFile(weights_pack,"x",compression=zipfile.ZIP_STORED) as z:
        for name,file in weights.items(): z.write(file,name)
    with zipfile.ZipFile(weights_pack) as z:
        if z.testzip() or set(z.namelist())!=weights.keys():
            raise ValueError("Weights package integrity verification failed")
    checksum=out/"SHA256SUMS"
    checksum.write_text("".join(f"{file_digest(file)}  {file.name}\n"
                               for file in (pack,weights_pack,md,manifest,figure)),encoding="utf-8")
    print(checksum.read_text(),flush=True)


if __name__=="__main__":
    main()
