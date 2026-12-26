# examples Rules

> Umbrella multi-repo guide: [../gpuflex-combined/AGENTS.md](../gpuflex-combined/AGENTS.md)

## Overview & Stack
Copy-paste-ready inference and federated-training job templates for the ResonTech platform (`https://github.com/resontech-dev/examples`), targeting the published Python SDK (`resontech>=0.2.1`, Python 3.11+).

- **No root build/test runner:** Each job folder is self-contained with its own `README.md`, `.env.example`, and config/submit files (`inference.yaml` + `submit.py`/`predict.py` for inference; `configs/config_fed_*.json`, `requirements/`, `build_shards*.py` for NVFlare).
- **CodeGraph:** Indexed (`.codegraph/` present; prefer `codegraph_explore`).

## Layout
- `README.md` — Top-level catalog (note: still links a removed `sectors/` dir and older job counts).
- `inference_jobs/`
  - `README.md`, `inference.yaml.template`, `template_serve.py` — Predictor contract reference and starter templates (`predict(data: bytes) -> dict`, optional `load_weights`, `warmup`, `health`).
  - `docs/` — `custom_llm_inference_flow.md`, `openai_compatible_llm_flow.md`.
  - `vllm/` (52 `inference.yaml` jobs: 48 top-level + 4 under `ukrainian_models/`, plus `vllm/README.md`) — OpenAI-compatible Ray Serve vLLM endpoints (`engine: vllm_openai`), named `*_min_<x>gb_vram` (chat, coding, RAG bundles, multi-LoRA, vision, ASR, guards, frontier templates).
  - `predict/` (19 `inference.yaml` jobs) — Custom predictor-contract jobs (image/video gen, TTS/voice cloning, ASR, diarization, segmentation, classification, minimal echo).
- `training/nvflare/` (22 task folders + `notebooks/` + `run_local.py` + `README.md`)
  - NVFlare federated-learning jobs (`<model>_<task>_<method>`): vision, embeddings, ASR, LLM instruct/QLoRA/tool-calling/text-to-CAD, image/video LoRA, TTS voice LoRA, and from-scratch baselines.
  - `CNN_mnist_sdk-template/` — Clone-and-edit SDK submission starter (`model_def.py`, `build_shards.py`, `submit.py`).
  - `notebooks/` — Jupyter walkthroughs (`ViT-base_food-classify_finetune.ipynb`, `YOLO11m_coco-detect_finetune.ipynb`).
  - `run_local.py` — Single-GPU local runner producing `GLOBAL_MODEL.pt` without the platform.

## Common Commands
- **Install SDK:** `pip install -U "resontech>=0.2.1" python-dotenv`
- **Submit inference job:** `cp .env.example .env` inside a job dir, fill credentials, and run `python submit.py` (or upload via `https://beta.reson.tech/dashboard/inference/submit`).
- **Run FL job locally:** `cd training/nvflare/<job> && python build_shards.py && python ../run_local.py` (or `build_shards_hf.py`).
- **Syntax/YAML sanity check (no repo-wide CI):** `python3 -m py_compile <file>.py` and validate modified `inference.yaml` / `config_fed_*.json`.

## Cross-Repo Contracts & Caveats
- **Contract parity:** Inference jobs follow `../gpu-flex-api/docs/PREDICT_API.md` and `../reson_docs/docs/inference/predict-contract.md`; vLLM jobs depend on Ray/vLLM versions aligned with `../flare-dispatcher` and `../gpuflex-desktop-cli/docker/ray-llm/`. Many newer `vllm/` READMEs explicitly mark jobs as **written, not booted** or **needs Ray 2.60**.
- **Catalog presets:** `../gpu-flex-api/catalog/` hosts UI presets derived from/aligned with job specs (see `../reson_docs/docs/specs/ui-inference-presets.md`).
- **Uncommitted `.codegraph/`:** `.codegraph/` is currently untracked in git; do not commit it.
- **Root README drift:** `README.md` still references `sectors/` (absent) and outdated counts (16 vLLM / 20 NVFlare); trust folder listings and `inference_jobs/vllm/README.md` / `training/nvflare/README.md`.
