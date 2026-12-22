"""
Deploy the Wan2.2-TI2V-5B video predictor to ResonTech.

Ships this folder's ``inference.yaml`` and ``scripts/`` (recursively). No
weights upload: diffusers pulls the 34.2 GB repo from HF Hub in __init__.

Run
---
    cp .env.example .env  # fill in RESON_API_KEY (rsk_…) + S3 keys
    python submit.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from resontech import InferenceConfig, ResonTech, ResonTechConfig


HERE = Path(__file__).resolve().parent
os.chdir(HERE)
load_dotenv(HERE / ".env")


def _required(name: str) -> str:
    value = os.getenv(name)
    if not value:
        sys.exit(f"[submit] Missing required env var: {name}")
    return value


def main() -> None:
    sdk = ResonTech(
        ResonTechConfig(
            base_url=os.getenv("RESON_BASE_URL", "https://dev.api.beta.reson.tech"),
            s3_endpoint=os.getenv("RESON_S3_ENDPOINT", "https://s3.dev.beta.reson.tech"),
            platform_api_key=_required("RESON_API_KEY"),
            s3_access_key_id=_required("RESON_S3_KEY"),
            s3_secret_access_key=_required("RESON_S3_SECRET"),
        )
    )

    inference = InferenceConfig(
        visibility=os.getenv("VISIBILITY", "PRIVATE"),
        # Ordered GPU preference; the first entry is filled first. 24 GB+
        # cards render without memory pressure, 16 GB cards are the floor
        # (model offload; offload: "group" in inference.yaml if they OOM).
        gpu_models=["rtx_5090", "rtx_4090", "rtx_3090", "rtx_5080", "rtx_5070ti", "rtx_4080"],
        max_price_per_gpu_hour=float(os.getenv("MAX_PRICE_PER_GPU_HOUR", "2.50")),
        only_mine_workers=True,
    )

    # A LoRA trained with Wan2.2-TI2V-5B_video-style_lora is uploaded next to the scripts.
    weights = HERE / "model" / "GLOBAL_MODEL.pt"
    extra = {"model_file": str(weights)} if weights.exists() else {}

    job = sdk.rt_submit_inference(
        name=os.getenv("JOB_NAME", "Wan2.2-TI2V-5B"),
        inference=inference,
        inference_yaml=str(HERE / "inference.yaml"),
        scripts_dir=str(HERE / "scripts"),
        **extra,
    )

    print()
    print("[submit] Save these two values for predict.py:")
    print(f"    RESON_INFERENCE_URL = {job.endpoint}")
    print(f"    RESON_INFERENCE_API_KEY = {job.predict_api_key}")
    print()

    print("[submit] first boot pulls 34.2 GB from HF Hub: expect many minutes")
    print("[submit] waiting for deployment to become RUNNING…")
    job.wait_until_ready(timeout=3600, poll=15)
    print(f"[submit] ✅ {job.id} is RUNNING")


if __name__ == "__main__":
    main()
