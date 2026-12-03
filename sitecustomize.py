"""Seat sitecustomize for the vLLM-on-AMD road.

Triton's AMD driver compiles a small HIP utility at first use and
needs the ROCm SDK's headers; on this road the SDK lives inside the
venv (the TheRock rocm packages the KTransformers brick installed),
where triton does not think to look. At interpreter start, find the
real hip/hip_runtime.h under site-packages and point ROCM_PATH and
HIP_PATH at its tree - only when they are not already set, and
never raising: a seat hook must not be able to break the seat.

Installed as sitecustomize.py in the seat venv's site-packages.
Part of vLLM made Windows on the RX 6800 (Road B). By Songwright.
"""

import os
import pathlib
import site
import sys

_MARKER = "vllm-amd-road"


def _find_rocm_root():
    roots = []
    try:
        roots.extend(site.getsitepackages())
    except Exception:
        pass
    roots.extend(p for p in sys.path if "site-packages" in p)
    for root in roots:
        base = pathlib.Path(root)
        if not base.is_dir():
            continue
        for header in base.glob("*/include/hip/hip_runtime.h"):
            return str(header.parents[2])
        for header in base.glob("*/include/hip/hip_runtime.h".replace("/", "\\")):
            return str(header.parents[2])
    return None


try:
    if "ROCM_PATH" not in os.environ:
        _root = _find_rocm_root()
        if _root:
            os.environ["ROCM_PATH"] = _root
            os.environ.setdefault("HIP_PATH", _root)
except Exception:
    pass


# Fill the vllm._C op gaps with pure-torch fallbacks, if the module
# rides in this seat. Silent by design: the stone cmds run the loud
# check; a seat hook must never break an interpreter start.
try:
    import vllm_c_fallbacks  # noqa: F401
except Exception:
    pass
