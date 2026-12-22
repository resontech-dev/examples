"""
Deploy the FLUX 3 Image [klein] generation + editing predictor to ResonTech.

The repo is gated: accept the licence on the model page and put a read token of
that account into .env as HF_TOKEN. This script writes the token into a
temporary copy of inference.yaml, never into the file in this folder. The token
is stored with the submitted job, so use a read-only one.

With a trained LoRA, put GLOBAL_MODEL.pt into model/ and uncomment `path` in
inference.yaml.

Run
---
    cp .env.example .env  # RESON_API_KEY (rsk_…) + S3 keys + HF_TOKEN
    python submit.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from resontech import InferenceConfig, ResonTech, ResonTechConfig


HERE = Path(__file__).resolve().parent
os.chdir(HERE)
load_dotenv(HERE / ".env")
TOKEN_LINE = "    hf_token: null"


def _required(name: str) -> str:
    value = os.getenv(name)
    if not value:
        sys.exit(f"[submit] Missing required env var: {name}")
    return value


def _yaml_with_token(tmp: Path) -> Path:
    """inference.yaml with the HF token filled in, written outside the repo."""
    token = _required("HF_TOKEN")
    lines = (HERE / "inference.yaml").read_text().splitlines(keepends=True)
    hits = [i for i, line in enumerate(lines) if line.startswith(TOKEN_LINE)]
    if len(hits) != 1:
        sys.exit(f"[submit] expected one line starting with {TOKEN_LINE.strip()!r} in inference.yaml")
    lines[hits[0]] = f"    hf_token: {json.dumps(token)}\n"   # JSON string = valid YAML scalar
    path = tmp / "inference.yaml"
    path.write_text("".join(lines))
    return path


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
        # Ordered GPU preference (>= 16 GB VRAM per card); first entry is filled first.
        gpu_models=["rtx_5090", "rtx_4090", "rtx_3090", "rtx_5080", "rtx_5070ti", "rtx_4080"],
        max_price_per_gpu_hour=float(os.getenv("MAX_PRICE_PER_GPU_HOUR", "2.50")),
        only_mine_workers=True,
    )

    # A LoRA trained with FLUX.3-klein_image-style_lora is uploaded next to the scripts.
    weights = HERE / "model" / "GLOBAL_MODEL.pt"
    extra = {"model_file": str(weights)} if weights.exists() else {}

    with tempfile.TemporaryDirectory() as tmp:
        job = sdk.rt_submit_inference(
            name=os.getenv("JOB_NAME", "FLUX.3-image-klein"),
            inference=inference,
            inference_yaml=str(_yaml_with_token(Path(tmp))),
            scripts_dir=str(HERE / "scripts"),
            **extra,
        )

    print()
    print("[submit] Save these two values for predict.py:")
    print(f"    RESON_INFERENCE_URL = {job.endpoint}")
    print(f"    RESON_INFERENCE_API_KEY = {job.predict_api_key}")
    print()

    print("[submit] first boot pulls about 20 GB from HF Hub")
    print("[submit] waiting for deployment to become RUNNING…")
    job.wait_until_ready(timeout=3600, poll=15)
    print(f"[submit] ✅ {job.id} is RUNNING")


if __name__ == "__main__":
    main()
