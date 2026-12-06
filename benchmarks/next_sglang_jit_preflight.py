"""Verify the generated Qwen RoPE kernel can build before restarting the server."""
import os
from pathlib import Path
import subprocess

from benchmarks.paired_rom import file_digest, save_json

WORK=Path("/tmp/rom-spec-icml-next-sglang")
NINJA=Path("/data/limuqing-vllm-venv/bin/ninja")


def main():
    out=Path(os.environ["ROM_NEXT_RUN"])
    setup=WORK/"build-tools"
    setup.mkdir(exist_ok=True,mode=0o700)
    exe=setup/"ninja"
    if not exe.exists():
        exe.symlink_to(NINJA)
    if exe.resolve()!=NINJA.resolve():
        raise ValueError("Private Ninja executable points to a different program")
    version=subprocess.check_output([str(exe),"--version"],text=True).strip()
    build_env={**os.environ,"PATH":str(setup)+os.pathsep+os.environ["PATH"],
               "NVCC_PREPEND_FLAGS":f"-ccbin={setup/'g++'}"}
    compiler=subprocess.check_output([str(setup/"c++"),"--version"],text=True).splitlines()[0]

    generated=sorted((WORK/"tvm_ffi_cache").glob("sgl_kernel_jit_fused_rope_*/build.ninja"))
    if not generated:
        raise ValueError("The earlier engine attempt did not generate a RoPE Ninja job")
    hashes={}
    for job in generated:
        text=job.read_text()
        if "sm_86" not in text or "cuda-focal" not in text:
            raise ValueError("The recorded RoPE build uses a different architecture or compiler")
        subprocess.run([str(exe),"-j","3","-C",str(job.parent)],check=True,env=build_env)
        libs=list(job.parent.glob("*.so"))
        if not libs:
            raise ValueError("Ninja did not produce a RoPE shared library")
        hashes[str(job)]=dict(build_sha256=file_digest(job),libraries={x.name:file_digest(x) for x in libs})
    save_json(out/"jit_receipt.json",dict(ninja_path=str(exe),version=version,compiler=compiler,ninja_sha256=file_digest(NINJA),files=hashes))


if __name__=="__main__":
    main()
