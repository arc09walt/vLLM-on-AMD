"""Pure-torch fallbacks for the vllm._C ops this road does not have.

vLLM's fused kernels live in a compiled extension (vllm._C) that has
no build for Windows-ROCm. The layers bind those ops by name -
torch.ops._C.silu_and_mul and friends - and die at the binding when
the extension is absent, even though every one of these ops has a
plain meaning in torch. This module registers faithful pure-torch
implementations for the missing ops, under their real names and
schemas, before vLLM starts. An op torch already has is never
touched; only the gaps are filled, and each fill is the op's own
documented math (the same formulas as vLLM's forward_native paths).

Registered so far, each added when the road named it:
- silu_and_mul (stone ten): the SwiGLU activation every MLP binds.
- rotary_embedding (stone ten): the rope rotation, in place on
  query and key, mirroring RotaryEmbedding.forward_static.
- rms_norm (stone eleven): named by the first profile forward -
  the IR priority routes rms_norm to the vllm_c impl, whose first
  act is the missing op. fp32 variance math, as the kernel does.
- fused_add_rms_norm (stone eleven): the same forward's second
  norm, certain to be named next; residual carries the sum,
  input leaves normalized, the kernel's own contract.

Imported by the seat's sitecustomize at interpreter start.
Part of vLLM made Windows on the RX 6800 (Road B). By Songwright.
"""

import torch
import torch.nn.functional as F

REGISTERED = []


def _have(opname: str) -> bool:
    ns, _, name = opname.partition("::")
    try:
        return hasattr(getattr(torch.ops, ns), name)
    except Exception:
        return False


def _register(opname: str, schema: str, impl) -> None:
    if _have(opname):
        return
    torch.library.define(opname, schema)
    torch.library.impl(opname, "CUDA", impl)
    torch.library.impl(opname, "CPU", impl)
    REGISTERED.append(opname)


def _silu_and_mul(out: torch.Tensor, x: torch.Tensor) -> None:
    d = x.shape[-1] // 2
    out.copy_(F.silu(x[..., :d]) * x[..., d:])


def _apply_rotary(x, cos, sin, is_neox_style):
    cos = cos.unsqueeze(-2).to(x.dtype)
    sin = sin.unsqueeze(-2).to(x.dtype)
    if is_neox_style:
        x1, x2 = torch.chunk(x, 2, dim=-1)
    else:
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    if is_neox_style:
        return torch.cat((o1, o2), dim=-1)
    return torch.stack((o1, o2), dim=-1).flatten(-2)


def _rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox):
    positions = positions.flatten()
    num_tokens = positions.shape[0]
    cos_sin = cos_sin_cache.index_select(0, positions)
    cos, sin = cos_sin.chunk(2, dim=-1)
    rotary_dim = cos_sin_cache.shape[-1]

    def apply(t):
        if t is None or t.numel() == 0:
            return
        shape = t.shape
        v = t.view(num_tokens, -1, head_size)
        rotated = _apply_rotary(v[..., :rotary_dim], cos, sin, is_neox)
        whole = torch.cat((rotated, v[..., rotary_dim:]), dim=-1)
        t.copy_(whole.reshape(shape))

    apply(query)
    apply(key)


def _rms_norm(out: torch.Tensor, x: torch.Tensor, weight, epsilon) -> None:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    y = xf * torch.rsqrt(var + epsilon) * weight.float()
    out.copy_(y.to(x.dtype))


def _fused_add_rms_norm(x: torch.Tensor, residual: torch.Tensor, weight, epsilon) -> None:
    summed = x.float() + residual.float()
    residual.copy_(summed.to(residual.dtype))
    var = summed.pow(2).mean(dim=-1, keepdim=True)
    y = summed * torch.rsqrt(var + epsilon) * weight.float()
    x.copy_(y.to(x.dtype))


def register_all() -> list:
    _register(
        "_C::silu_and_mul",
        "(Tensor(a!) out, Tensor input) -> ()",
        _silu_and_mul,
    )
    _register(
        "_C::rms_norm",
        "(Tensor(a!) out, Tensor input, Tensor weight, float epsilon) -> ()",
        _rms_norm,
    )
    _register(
        "_C::fused_add_rms_norm",
        "(Tensor(a!) input, Tensor(b!) residual, Tensor weight, float epsilon) -> ()",
        _fused_add_rms_norm,
    )
    _register(
        "_C::rotary_embedding",
        "(Tensor positions, Tensor(a!) query, Tensor(b!) key, "
        "int head_size, Tensor cos_sin_cache, bool is_neox) -> ()",
        _rotary_embedding,
    )
    return REGISTERED


register_all()
