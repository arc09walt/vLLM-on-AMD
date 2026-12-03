# VLLM ON AMD - the app build's self-knock. The same two knocks the
# stones ran: the platform knock (does vLLM believe it stands on
# ROCm?), then the engine knock - a tiny model, eager, TRITON_ATTN,
# one short generation. Run by build-vllm.cmd with the seat's own
# python; its lines land in the seat's PROOF.txt.
#
# Part of vLLM made Windows on the RX 6800 (Road B). By Songwright.

import traceback

print("--- platform knock ---")
try:
    from vllm.platforms import current_platform

    p = current_platform
    print("platform class:", type(p).__name__)
    print("platform module:", type(p).__module__)
    print("device type:", getattr(p, "device_type", "?"))
    print("PLATFORM KNOCK ANSWERED")
except Exception:
    traceback.print_exc()
    print("PLATFORM KNOCK: ERROR LOGGED")

print("--- engine knock ---")
try:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        enforce_eager=True,
        attention_backend="TRITON_ATTN",
        gpu_memory_utilization=0.85,
        max_model_len=2048,
    )
    out = llm.generate(
        ["The capital of France is"],
        SamplingParams(temperature=0, max_tokens=16),
    )
    print("FIRST TOKENS:", out[0].outputs[0].text)
    print("VLLM APP ENGINE OK")
except Exception:
    traceback.print_exc()
    print("VLLM APP: ENGINE ERROR LOGGED")
