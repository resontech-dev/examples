# Stock Qwen3-8B, FP8: the baseline for a fine-tune

Serves the official `Qwen/Qwen3-8B-FP8`. [`Qwen3-8B-FP8_base-vs-adapters_min_14gb_vram`](../Qwen3-8B-FP8_base-vs-adapters_min_14gb_vram/)
serves it with the same engine settings plus the fine-tuned adapters, so the same tests on both
show what the fine-tune changed.

Status: booted 2026-12-20 on one RTX 5070 Ti 16 GB (KV cache 33,856 tokens). One 16 GB card holds one
of the two jobs at a time: stop the other first.

```bash
cp .env.example .env
python submit.py
python predict.py              # one engineering question, thinking on
```

Quality tests for both: `reson_inference_benchmarks/quality`, sets `custom/engineering_numeric`,
`code/humanevalplus`, `code/mbppplus`, `text/aime_2025`.
