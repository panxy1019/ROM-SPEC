"""Choose the pinned wheel's compiled RMSNorm path in the Triton CUDA 12 pilot."""
import json
import logging
import os
from pathlib import Path


def enable_toolchain(*_args,**_kwargs):
    receipt=Path(os.environ["ROM_NEXT_CUDA_RECEIPT"])
    toolkit=json.loads(receipt.read_text())["cuda_home"]
    # Stage compiler discovery after the pinned wheel and Torch have loaded
    # their CUDA runtime. Loading a second runtime during imports is unsafe.
    os.environ["CUDA_HOME"]=toolkit
    os.environ["PATH"]=str(Path(toolkit)/"bin")+os.pathsep+os.environ["PATH"]
    tools=receipt.parents[1]/"build-tools"
    os.environ["PATH"]=str(tools)+os.pathsep+os.environ["PATH"]
    if (tools/"g++").is_file():
        os.environ["NVCC_PREPEND_FLAGS"]=f"-ccbin={tools/'g++'}"

    os.environ["TVM_FFI_CACHE_DIR"]=str(receipt.parents[1]/"tvm_ffi_cache")
    os.environ["FLASHINFER_WORKSPACE_BASE"]=str(receipt.parents[1]/"flashinfer")


def configure():
    import sgl_kernel
    from sgl_kernel import elementwise

    if sgl_kernel.__version__ != "0.4.2.post2" or not hasattr(elementwise,"_has_flashinfer"):
        raise RuntimeError("The local RMSNorm dispatch override is pinned to sgl-kernel 0.4.2.post2")
    # Both native and speculative arms use the wheel's existing CUDA fallback.
    # This replaces an optional FlashInfer JIT dispatch on a node without nvcc.
    elementwise._has_flashinfer=False
    logging.getLogger(__name__).info("Using the verified sgl-kernel compiled RMSNorm fallback")
    if "ROM_NEXT_CUDA_RECEIPT" in os.environ:
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
        HookRegistry.register("sglang.srt.model_executor.model_runner.ModelRunner.initialize",
                              enable_toolchain,HookType.BEFORE)
