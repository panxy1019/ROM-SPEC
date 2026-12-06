"""Opt-in head, cache and target-width recipes for the original DSpark worker."""

import json
from pathlib import Path

from benchmarks.paired_rom import file_digest


def add_flags(parser):
    parser.add_argument("--phase5-dspark-basis",type=Path)
    parser.add_argument("--phase5-dspark-student",type=Path)
    parser.add_argument("--phase5-dspark-shortlist",type=Path)
    parser.add_argument("--phase5-dspark-indexed-shortlist",action="store_true")
    parser.add_argument("--phase5-dspark-oov-fallback", action="store_true",
                        help="Re-score affected small-batch draft rows after an out-of-shortlist token")
    parser.add_argument("--phase5-dspark-recent-vocabulary", action="store_true",
                        help="Add a bounded set of rare tokens from the already verified request prefix")
    parser.add_argument("--phase5-dspark-head-rank",type=int,default=0)
    parser.add_argument("--phase5-dspark-context-rank",type=int,default=0)
    parser.add_argument("--phase5-dspark-verify-width",type=int,choices=(4,8),default=8)


def configure(family,argv,env,receipt,args):
    keys=("ROM_P5_DSPARK_BASIS","ROM_P5_DSPARK_HEAD_RANK","ROM_P5_DSPARK_CONTEXT_RANK")
    for key in (*keys,"ROM_P5_DSPARK_SHORTLIST","ROM_P5_DSPARK_INDEXED_SHORTLIST","ROM_P5_DSPARK_OOV_FALLBACK",
                "ROM_P5_DSPARK_RECENT_VOCAB","ROM_P5_DSPARK_VERIFY_WIDTH"):
        env.pop(key,None)
    from phase3.serving_deployment import set_option

    width=args.phase5_dspark_verify_width
    if width!=8:
        if family!="dspark":
            raise ValueError("Only the DSpark block7 worker supports this paired verifier-width intervention")
        set_option(argv,"--speculative-num-draft-tokens",width)
        env["ROM_P5_DSPARK_VERIFY_WIDTH"]=str(width)
        receipt["phase5_dspark_verify_width"]=dict(draft=7,target=width,shortening="before target KV allocation")
    path=args.phase5_dspark_basis
    head=args.phase5_dspark_head_rank
    context=args.phase5_dspark_context_rank
    model=args.phase5_dspark_student
    vocabulary=args.phase5_dspark_shortlist
    indexed=args.phase5_dspark_indexed_shortlist
    fallback=args.phase5_dspark_oov_fallback
    recent=args.phase5_dspark_recent_vocabulary
    if fallback and recent:
        raise ValueError("Choose one indexed DSpark fallback policy")
    if (fallback or recent) and not indexed:
        raise ValueError("The fallback policies require the indexed official DSpark shortlist")
    if indexed and (vocabulary is None or model or path or head or context):
        raise ValueError("The indexed shortlist uses the original full-width teacher and a fitted vocabulary")
    if model:
        if family!="dspark" or path or head or context or vocabulary:
            raise ValueError("Load a compact DSpark student as its own deployed checkpoint")
        model=model.resolve(strict=True)
        metadata=json.loads((model/"p5_export.json").read_text())
        if metadata["weight_sha256"]!=file_digest(model/"model.safetensors"):
            raise ValueError("Compact DSpark export checksum mismatch")
        if "config_sha256" in metadata and metadata["config_sha256"]!=file_digest(model/"config.json"):
            raise ValueError("Compact DSpark architecture config checksum mismatch")
        set_option(argv,"--speculative-draft-model-path",model)
        receipt["phase5_dspark_student"]=metadata
        return
    if vocabulary:
        if family!="dspark":
            raise ValueError("Only official DSpark can use the fitted official shortlist")
        vocabulary=vocabulary.resolve(strict=True)
        content=json.loads(vocabulary.with_name("shortlist_eval.json").read_text())
        if content["shortlist_sha256"]!=file_digest(vocabulary):
            raise ValueError("Official shortlist differs from the frozen training result")
        env["ROM_P5_DSPARK_SHORTLIST"]=str(vocabulary)
        receipt["phase5_dspark_shortlist"]=dict(sha256=content["shortlist_sha256"],size=content["chosen"])
        if indexed:
            env["ROM_P5_DSPARK_INDEXED_SHORTLIST"]="1"
            receipt["phase5_dspark_shortlist"]["indexed_max_graph_batch"]=4
        if fallback:
            env["ROM_P5_DSPARK_OOV_FALLBACK"] = "1"
            receipt["phase5_dspark_shortlist"]["fallback"] = "last_verified_token_outside_shortlist"
        if recent:
            env["ROM_P5_DSPARK_RECENT_VOCAB"] = "1"
            receipt["phase5_dspark_shortlist"]["fallback"] = "recent_verified_vocabulary_128"
    if not (path or head or context):
        return
    if family!="dspark" or not path or not (head or context) or min(head,context)<0:
        raise ValueError("Output/context projection needs DSpark and a fitted train-only basis")
    path=path.resolve(strict=True)
    env.update(zip(keys,(str(path),str(head),str(context)),strict=True))
    receipt["phase5_dspark"]=dict(basis_sha256=file_digest(path),head_rank=head,context_rank=context,
                                  verifier="original DSpark static full-vocabulary target verification")



def verify_activation(receipt, server_log):
    width=receipt.get("phase5_dspark_verify_width")
    if width and f'Observed DSpark verifier width {width["target"]} with {width["draft"]} intact draft positions.' not in server_log:
        raise ValueError("The DSpark server did not run the selected physical verification width")
    shortlist=receipt.get("phase5_dspark_shortlist")
    if shortlist:
        option="indexed" if shortlist.get("indexed_max_graph_batch") else "official"
        if f"{option} DSpark shortlist active" not in server_log:
            raise ValueError("The selected DSpark vocabulary did not run")
        activation = {
            "last_verified_token_outside_shortlist": "DSpark verified-token full-head fallback enabled",
            "recent_verified_vocabulary_128": "DSpark recent verified vocabulary enabled",
        }
        mode = shortlist.get("fallback")
        if mode and activation[mode] not in server_log:
            raise ValueError("The selected DSpark fallback policy was not activated")
