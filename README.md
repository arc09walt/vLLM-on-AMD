# vLLM on AMD - the RX 6800 (gfx1030) on Windows

vLLM generating and serving natively on a single AMD Radeon
RX 6800 (gfx1030) under Windows 11 - no WSL2, no Linux - on the
PyTorch-on-Windows-ROCm brick first proven by the
KTransformers-on-AMD road.

## The result

Both proofs stand, run on the desk machine below and recorded
verbatim in PROOF.txt:

- Engine: Qwen/Qwen2.5-0.5B-Instruct, eager, TRITON_ATTN.
  KV cache 11.88 GiB / 1,038,016 tokens; engine init 35.62 s;
  first tokens out.
- Serve: Qwen/Qwen2.5-3B-Instruct on 127.0.0.1:8000 -
  /health, /v1/models and /v1/chat/completions all answered
  200, and the chat knock answered "The capital of Japan is
  Tokyo."
- Pace, honestly: the serve log showed about 2.9 tok/s prompt
  processing and about 0.5 tok/s generation. This is an eager
  proof road with pure-torch fallback ops, not a speed road.
  See Limits.

## The machine

- GPU: AMD Radeon RX 6800, 16 GB (gfx1030)
- CPU: AMD Ryzen 7 3700X; RAM 64 GB DDR4-2667
- OS: Windows 11 Pro, build 26200
- AMD driver: 32.0.21045.29003

## The stack

- torch 2.13.0+rocm10.0.0 - the KTransformers brick (TheRock
  ROCm for Windows, gfx1030 target)
- vLLM 0.34.0, installed --no-deps into a Python 3.12 venv
- triton-windows 3.6.0.post26
- amdsmi and uvloop answered by shims (neither exists on
  Windows); vllm._C bypassed - its core ops (silu_and_mul,
  rotary_embedding, rms_norm, fused_add_rms_norm) run as
  pure-torch fallbacks registered under their real op names.

## Why this square

Official vLLM has no Windows support at all; the project's
answer is WSL2. Two community roads run vLLM natively on
Windows with AMD cards:

- sebastianmechno-sys/vllm-rocm-windows-rdna2 - RX 6750 XT
  (gfx1031), ROCm 7.15, 59-62 tok/s on Qwen3.5-4B. Faster than
  this road, and its own known-issues list leaves gfx1030
  untested, with rocBLAS named as the suspect.
- ThePie88/vLLM-ROCm-Windows - RDNA3 (gfx1100).

gfx1030 - the RX 6800 itself - was the unproven corner. On
this stack it generates and serves: the rocBLAS question that
hangs over gfx1030 did not block the rocm10 brick. This road
is independent of both roads above - different torch line,
different mends - and stands on the KTransformers brick, so
the two proofs reinforce the same foundation.

## The road

1. Put this folder anywhere. The folder is the seat; the
   build writes only inside it.
2. Run build-vllm.cmd once. It stands the venv, lays the
   brick, installs vLLM and its dependencies, lays the
   shims, fallbacks, seat hook and mends, then knocks the
   engine itself; the knock lines are appended to PROOF.txt.
   A good build ends with VLLM BUILD OK; the full log is
   build-report.txt. The downloads are several GB - the
   torch/ROCm brick - and models land in the seat's hf-cache.
3. Serve, from the seat folder:

   set HF_HOME=%CD%\hf-cache
   set VLLM_ENABLE_V1_MULTIPROCESSING=0
   .venv\Scripts\vllm.exe serve Qwen/Qwen2.5-3B-Instruct --host 127.0.0.1 --port 8000 --enforce-eager --attention-backend TRITON_ATTN --gpu-memory-utilization 0.85 --max-model-len 4096

   The two set lines are part of the road: HF_HOME keeps
   model downloads inside the seat, and multiprocessing off
   keeps the engine on TCP instead of the Windows ipc path
   that kills it.

## The pieces

- build-vllm.cmd - the one-press build: the campaign's
  stones 1-18 folded into one pass, in their proven order.
- vllm-brick-mend.py - the canonical mend patcher (platform,
  sampler seed, the ZMQ/TCP and event-loop mends, the
  serve_http signal-handler guard).
- vllm_c_fallbacks.py - the pure-torch ops named above.
- sitecustomize.py - the seat hook: points ROCM_PATH and
  HIP_PATH at the venv's own ROCm tree for triton, and loads
  the fallbacks at interpreter start.
- amdsmi-shim/ - answers vLLM's amdsmi queries from torch
  (there is no amdsmi library on Windows; on this brick,
  torch is the device API).
- uvloop-shim/ - answers uvloop's surface from asyncio
  (uvloop does not build on Windows).
- knock.py - the engine self-knock the build runs.
- PROOF.txt - the desk proof lines, verbatim.

## Limits, plainly

- Eager only: --enforce-eager, no torch.compile, no CUDA
  graphs. Generation is slow (see the pace above).
- No compiled vllm._C: the fallback ops are correct, not
  fast. A kernel road (compiled HIP ops, attention) is the
  known next brick and is not in this repo.
- Single GPU only. TCP, not ipc. Context as served here:
  --max-model-len 4096.
- Proven on the one machine above. Other RDNA2 cards are
  the same shape of road, not a promise.

## The series

Third-party engines stood up on one RX 6800 under Windows,
each as its own walkable road: Edge0-on-AMD, Maya-on-AMD,
KTransformers-on-AMD, and this one.

Proofed by Songwright.
