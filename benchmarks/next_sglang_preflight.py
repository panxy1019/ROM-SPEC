"""Validate imports in the pinned serving environment before locking an A40."""
import os
from pathlib import Path
import subprocess
import tempfile

from benchmarks.paired_rom import save_json

ENTRYPOINTS = """
import importlib.metadata as md
import json
import torch
import sgl_kernel
from sglang.srt.server_args import ServerArgs
from sglang.srt.entrypoints.http_server import launch_server
from sglang.srt.speculative.eagle_worker import EAGLEWorker
from sglang.srt.speculative.dflash_worker import DFlashWorker
print(json.dumps({
    'torch': torch.__version__, 'cuda': torch.version.cuda,
    'sgl_kernel': sgl_kernel.__version__,
    'transformers': md.version('transformers'),
    'imports': [ServerArgs.__name__, launch_server.__name__, EAGLEWorker.__name__, DFlashWorker.__name__],
}, sort_keys=True), flush=True)
"""


def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    with tempfile.NamedTemporaryFile(mode="w") as script:
        script.write(ENTRYPOINTS)
        script.flush()
        result=subprocess.run([
            "bash","-c",'source reproduce/sglang-env.sh; exec "$python" -u "$@"',"preflight",script.name],
            check=False)
    save_json(out/"receipt.json",dict(exit_status=result.returncode,scope="host imports with CUDA hidden"))
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__=="__main__":
    main()
