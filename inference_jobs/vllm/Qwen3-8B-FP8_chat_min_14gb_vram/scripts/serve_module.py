"""Stock Qwen3-8B in FP8 (the official Qwen/Qwen3-8B-FP8), one 16 GB card.

The "before" side of a fine-tune comparison. ../Qwen3-8B-FP8_base-vs-adapters_min_14gb_vram
serves this model with the same engine settings plus LoRA adapters, so a
difference in answers comes from the fine-tune and not from context length,
KV cache or sampling. Keep the two engine_kwargs identical.

NEEDS the Ray 2.60.0 image (vLLM 0.29.0, CUDA 13, driver R580+).
Written 2026-12-19; booted 2026-12-20 on one RTX 5070 Ti 16 GB: KV cache 33,856 tokens.

    "assistant" -> Qwen/Qwen3-8B-FP8    POST /v1/chat/completions

First boot downloads 9.5 GB from Hugging Face into the worker's cache volume.
"""
from ray.serve.llm import LLMConfig, build_openai_app


MODEL = "Qwen/Qwen3-8B-FP8"
REVISION = "220b46e3b2180893580a4454f21f22d3ebb187d3"


llm_config = LLMConfig(
    model_loading_config=dict(
        model_id="assistant",
        model_source=MODEL,
    ),

    accelerator_type=None,                        # consumer GPUs carry no Ray accelerator label

    deployment_config=dict(
        autoscaling_config=dict(min_replicas=1, max_replicas=1),
        max_ongoing_requests=8,
        max_queued_requests=32,
        graceful_shutdown_timeout_s=120,
    ),

    engine_kwargs=dict(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        max_model_len=16384,                      # prompt + thinking + answer
        max_num_seqs=4,
        gpu_memory_utilization=0.90,              # needs ~14.3 GiB free at boot: nothing else on the card
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        dtype="auto",                             # FP8 Linear layers, BF16 the rest
        # KV cache stays BF16 (the default). fp8 would double the context but
        # is one more thing that can fail at boot on this card; try it after
        # the first clean boot: kv_cache_dtype="fp8".

        revision=REVISION,
        tokenizer_revision=REVISION,

        enable_auto_tool_choice=True,
        tool_call_parser="hermes",                # Qwen3-8B (qwen3_coder is for Qwen3-Coder)
        reasoning_parser="qwen3",                 # <think>…</think> goes to the `reasoning` field
    ),

    # No phone-home: vLLM otherwise sends a usage report at boot (model, GPU,
    # versions; no prompt text).
    runtime_env=dict(env_vars={
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }),
)


app = build_openai_app({"llm_configs": [llm_config]})
