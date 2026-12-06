"""The opt-in Phase IV model on the identical Phase III target/verifier deployment."""

from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp

import torch

from benchmarks.paired_rom import file_digest
from phase3.serving_deployment import set_option


def add_flags(parser):
    parser.add_argument("--v3-checkpoint", type=Path)
    parser.add_argument("--v3-basis", type=Path)
    parser.add_argument("--v3-dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--v3-proposal-eager", action="store_true")
    parser.add_argument("--v3-tree", nargs=3, type=int, metavar=("DEPTH", "LANES", "Q"))
    parser.add_argument("--v3-audit", action="store_true")


def configure(argv, env, receipt, args, out):
    for key in ("ROM_V3_CHECKPOINT","ROM_V3_BASIS","ROM_V3_DTYPE","ROM_V3_GRAPH","ROM_V3_AUDIT"):
        env.pop(key,None)
    if not args.v3_checkpoint:
        if args.v3_basis or args.v3_tree or args.v3_proposal_eager or args.v3_audit:
            raise ValueError("Phase IV options require the new checkpoint")
        return
    if not env.get("ROM_PHASE2_DEVICE_GEOMETRY") == "1" or not env.get("ROM_PHASE2_PACKED_COMMIT") == "1":
        raise ValueError("Use the preserved Phase II optimized ROM target-verification path")
    if "--disable-cuda-graph" not in argv or "--disable-radix-cache" not in argv:
        raise ValueError("The common target uses eager capture and complete verified prefills for ROM")
    path = args.v3_checkpoint.resolve(strict=True)
    conf = torch.load(path,map_location="cpu",mmap=True,weights_only=True)["config"]
    tree = conf["tree"]
    depth,lanes,q = args.v3_tree or (tree["depth"],tree["lanes"],tree["cap"])
    from phase2.proposer import CAPS
    if not 1 <= depth <= 8 or lanes not in (1,2) or q not in CAPS or q > depth*lanes+1:
        raise ValueError("The Phase IV shape needs a supported physical width and bounded tree")
    env.update(ROM_V3_CHECKPOINT=str(path),ROM_V3_DTYPE=args.v3_dtype,
               ROM_V3_GRAPH="0" if args.v3_proposal_eager else "1",
               ROM_PHASE2_DEPTH=str(depth),ROM_PHASE2_LANES=str(lanes))
    set_option(argv, "--speculative-num-draft-tokens", q)
    if args.v3_basis:
        env["ROM_V3_BASIS"] = str(args.v3_basis.resolve(strict=True))
    if args.v3_audit and not getattr(args,"prepare_only",False) and not getattr(args,"preflight",False):
        # Node-local staging avoids synchronous per-entry NFS traffic in the lifecycle probe.
        env["ROM_V3_AUDIT"] = str(Path(mkdtemp(prefix="rom-v3-audit-",dir="/tmp"))/"rom_v3_cache.jsonl")
    receipt["v3"] = dict(checkpoint_sha256=file_digest(path), basis_sha256=conf["basis_sha256"],
                         arm=conf["arm"],architecture=conf["architecture"], depth=depth,
                         lanes=lanes, physical_width=q,draft_graph=not args.v3_proposal_eager,
                         dtype=args.v3_dtype,lifecycle_audit=args.v3_audit)



def finish_audit(env,out):
    file=env.get("ROM_V3_AUDIT")
    if file is None:
        return
    path=Path(file)
    if path.is_file():
        copyfile(path,out/path.name)
        path.unlink()
    path.parent.rmdir()
