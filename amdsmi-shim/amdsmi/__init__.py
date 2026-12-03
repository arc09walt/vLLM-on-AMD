"""amdsmi, answered by torch - a Windows shim for the vLLM-on-AMD road.

vLLM 0.34 finds its ROCm platform by asking AMD's amdsmi library, and
its ROCm platform module asks amdsmi for the card's arch, memory and
uuid. amdsmi does not exist for Windows. On this road the answers are
already known to PyTorch - the KTransformers brick (TheRock torch on
the Windows ROCm line) sees the card directly - so this shim answers
vLLM's amdsmi questions from torch, and raises AmdSmiException where
it has no honest answer, so vLLM's own fallbacks engage.

Stone-four mend (the recursion): torch itself counts AMD devices
THROUGH amdsmi when the module exists - torch.cuda.device_count()
detours into amdsmi_get_processor_handles(). A shim that answers that
call with torch.cuda.device_count() chases its own tail. So every
answer here comes from torch's raw C bindings (torch._C._cuda_*),
which count and describe devices through the HIP runtime directly
and never consult amdsmi. The detour is answered from below it.

Part of vLLM made Windows on the RX 6800 (Road B, off the
KTransformers brick). Packaging by Songwright.
"""

import hashlib
import uuid as _uuid
from enum import Enum

__version__ = "0.1.2+brick"


class AmdSmiException(Exception):
    """Mirror of amdsmi's exception type, so vLLM's handlers catch ours."""


class AmdSmiMemoryType(Enum):
    VRAM = 0
    VIS_VRAM = 1
    GTT = 2


def _raw_count() -> int:
    """Device count from torch's C binding - no amdsmi detour."""
    import torch

    try:
        return int(torch._C._cuda_getDeviceCount())
    except Exception as e:
        raise AmdSmiException(str(e)) from e


def _raw_props(handle):
    """Device properties via torch's public API. Stone four's report
    proved this road works in this build: vLLM's own arch fallback
    used it to resolve gfx1030 when the C-binding name missed.
    Only device_count detours through amdsmi; properties do not."""
    import torch

    try:
        return torch.cuda.get_device_properties(int(handle))
    except Exception as e:
        raise AmdSmiException(str(e)) from e


def amdsmi_init(*args, **kwargs):
    return None


def amdsmi_shut_down(*args, **kwargs):
    return None


def amdsmi_get_processor_handles():
    """One handle per device; a handle is its device index."""
    return list(range(_raw_count()))


def amdsmi_get_gpu_asic_info(handle):
    props = _raw_props(handle)
    arch = getattr(props, "gcnArchName", "") or ""
    arch = arch.split(":")[0].strip()
    if not arch:
        raise AmdSmiException("torch reports no GCN arch for this device")
    return {
        "target_graphics_version": arch,
        "market_name": getattr(props, "name", ""),
    }


def amdsmi_get_gpu_memory_total(handle, memory_type):
    props = _raw_props(handle)
    return int(props.total_memory)


def amdsmi_get_gpu_device_uuid(handle):
    props = _raw_props(handle)
    seed = "%s:%s" % (getattr(props, "name", "gpu"), int(handle))
    digest = hashlib.md5(seed.encode("utf-8")).hexdigest()
    return str(_uuid.UUID(digest))


def amdsmi_topo_get_link_type(handle, peer_handle):
    # A single-card desk has no peer links to describe.
    return 0


def amdsmi_topo_get_numa_node_number(handle):
    return 0
