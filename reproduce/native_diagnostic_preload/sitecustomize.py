"""Only the isolated native DSpark lane needs Arrow initialized before Torch.

SGLang starts the scheduler in a fresh interpreter, so a parent-only preload
does not propagate to its runtime.
"""
import os

if os.environ.get("ROM_PHASE3_NATIVE_ARROW_PRELOAD") == "1":
    import pyarrow
