"""FLUX 3 Image [klein], distilled: prompt in, image out; or image(s) + instruction in, edited image out.

Request (JSON via ``client.predict_json``):

    {"prompt": "A red fox sits on a wet stone in a pine forest at dawn. ...",
     "width": 1024, "height": 1024,          # optional, snapped to 16 px
     "images_b64": ["<PNG/JPEG>", ...],      # optional: edit / reference images
     "steps": 16,                             # optional; the model is 16-step distilled
     "seed": 42,                              # optional; random when omitted, always returned
     "num_images": 1,                         # optional, at most max_images
     "format": "png"}                         # png | jpeg | webp

Write the prompt as a full description of the picture, several sentences long.
The model was trained on such captions, and BFL runs a separate "prompt
upsampler" model in front of it. This job leaves that model out (it would not
fit next to the rest on 16 GB), so the caller, or an LLM in front, does it.

A bare text body is treated as {"prompt": <body>}.

Response:

    {"images_b64": ["<base64>", ...], "image_b64": "<the first one>",
     "mode": "t2i" | "edit", "width": 1024, "height": 1024, "steps": 16,
     "seeds": [42], "seed": 42, "format": "png", "elapsed_ms": 9300.0}
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import os
import random
import threading
import time
from typing import Any

import torch

GRID = 16
FLOW_SHIFT = 6.93          # the fixed schedule of FLUX 3 Image


class Flux3KleinImageGen:
    def __init__(
        self,
        model_id: str = "black-forest-labs/flux-3-image-klein",
        revision: str | None = None,
        hf_token: str | None = None,
        offload: str = "auto",
        default_steps: int = 16,
        max_steps: int = 32,
        default_side: int = 1024,
        max_area: int = 1536 * 1536,
        max_ref_area: int = 1024 * 1024,
        max_refs: int = 2,
        max_images: int = 2,
        max_prompt_tokens: int = 1024,
        lora_alpha: int | None = None,
    ) -> None:
        from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux3Transformer2DModel
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

        if offload not in ("auto", "on", "off"):
            raise ValueError(f"offload must be auto | on | off, got {offload!r}")
        self.model_id = model_id
        self.default_steps, self.max_steps = int(default_steps), int(max_steps)
        self.default_side = int(default_side)
        self.max_area, self.max_ref_area = int(max_area), int(max_ref_area)
        self.max_refs, self.max_images = int(max_refs), int(max_images)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.lora_alpha = lora_alpha
        self._lock = threading.Lock()
        self.pipe = None

        cuda = torch.cuda.is_available()
        self.device = "cuda" if cuda else "cpu"
        dtype = torch.bfloat16 if cuda else torch.float32
        # Transformer 11 GB, text encoder 9 GB: both stay on the GPU from 28 GB up.
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3 if cuda else 0
        self.offloaded = cuda and (offload == "on" or (offload == "auto" and vram_gb < 28))

        # The repo is gated: the token must belong to an account that accepted the licence.
        where = {"revision": revision, "token": hf_token or os.environ.get("HF_TOKEN") or None}
        self.parts = {
            "tokenizer": _TokenizerOnly(AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer", **where)),
            "text_encoder": Qwen3VLForConditionalGeneration.from_pretrained(
                model_id, subfolder="text_encoder", dtype=dtype, **where),
            "vae": AutoencoderKLFlux2.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype, **where),
            "transformer": Flux3Transformer2DModel.from_pretrained(
                model_id, subfolder="transformer", torch_dtype=dtype, **where),
            "scheduler": FlowMatchEulerDiscreteScheduler(shift=FLOW_SHIFT, use_dynamic_shifting=False),
        }
        if not self.parts["transformer"].config.flow_map:
            raise ValueError(f"{model_id} is not the distilled model; this job serves flux-3-image-klein")

    def load_weights(self, local_path: str) -> None:
        """Merge a LoRA trained by the `FLUX.3-klein_image-style_lora` federated job into the transformer."""
        self.parts["transformer"] = merge_lora(self.parts["transformer"], local_path, self.lora_alpha)

    def _pipeline(self):
        """Assembled on the first request, after load_weights had its chance."""
        if self.pipe is None:
            from diffusers import ComponentsManager
            from diffusers.modular_pipelines.flux3 import Flux3DistilledAutoBlocks

            blocks = Flux3DistilledAutoBlocks()
            blocks.sub_blocks.pop("prompt_upsampler")
            manager = ComponentsManager()
            if self.offloaded:
                manager.enable_auto_cpu_offload(device=self.device)
            pipe = blocks.init_pipeline(components_manager=manager)
            pipe.update_components(**self.parts)
            if not self.offloaded:
                pipe.to(self.device)
            pipe.set_progress_bar_config(disable=True)
            self.pipe = pipe
        return self.pipe

    def predict(self, data: bytes) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = _parse_request(data)
        prompt = str(req.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("missing 'prompt' field")

        originals = _decode_images(req, self.max_refs)
        refs = [_fit_area(img, self.max_ref_area) for img in originals]
        if refs and req.get("width") is None and req.get("height") is None:
            # Keep the first image's aspect ratio; small inputs come out at ~1 MP.
            ref_w, ref_h = refs[0].size
            area = min(self.max_area, max(ref_w * ref_h, self.default_side**2))
            aspect = ref_w / ref_h
            width, height = _snap_size(round((area * aspect) ** 0.5), round((area / aspect) ** 0.5), area)
        else:
            width, height = _snap_size(
                int(req.get("width") or self.default_side), int(req.get("height") or self.default_side), self.max_area)
        steps = max(1, min(int(req.get("steps") or self.default_steps), self.max_steps))
        count = max(1, min(int(req.get("num_images") or 1), self.max_images))
        base_seed = int(req["seed"]) if req.get("seed") is not None else random.randrange(2**31)
        fmt = str(req.get("format") or "png").lower()
        if fmt not in ("png", "jpeg", "webp"):
            raise ValueError(f"format must be png | jpeg | webp, got {fmt!r}")

        images_b64, seeds = [], []
        with self._lock, torch.inference_mode():
            pipe = self._pipeline()
            for i in range(count):
                kwargs: dict[str, Any] = dict(
                    prompt=prompt, width=width, height=height, num_inference_steps=steps,
                    max_sequence_length=self.max_prompt_tokens,
                    generator=torch.Generator("cpu").manual_seed(base_seed + i),
                )
                if refs:
                    kwargs["image"] = refs
                try:
                    image = pipe(**kwargs, output="images")[0]
                except torch.cuda.OutOfMemoryError as exc:
                    torch.cuda.empty_cache()
                    raise RuntimeError(
                        f"out of GPU memory at {width}x{height} with {len(refs)} reference image(s); "
                        "lower the size or send fewer references"
                    ) from exc
                images_b64.append(_encode(image, fmt))
                seeds.append(base_seed + i)

        return {
            "images_b64": images_b64,
            "image_b64": images_b64[0],
            "mode": "edit" if refs else "t2i",
            "width": width, "height": height, "steps": steps,
            "seeds": seeds, "seed": seeds[0], "format": fmt,
            "model_id": self.model_id,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "model_id": self.model_id, "offloaded": self.offloaded}


class _TokenizerOnly:
    """The pipeline wants a Qwen3-VL processor but uses only its tokenizer.

    The full processor would need torchvision, which has to match the image's torch.
    """

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.apply_chat_template = tokenizer.apply_chat_template


def merge_lora(transformer, local_path: str, lora_alpha: int | None = None):
    """Load LoRA weights saved by the federated job and fuse them into `transformer`."""
    from peft import LoraConfig, set_peft_model_state_dict

    state = torch.load(local_path, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    state = {k: torch.as_tensor(v) for k, v in state.items()}
    lora_a = {k: v for k, v in state.items() if "lora_A" in k}
    if not lora_a:
        raise ValueError(f"{local_path} holds no LoRA weights")
    rank = next(iter(lora_a.values())).shape[0]
    targets = sorted({k.split(".lora_A")[0] for k in lora_a})      # full module names
    transformer.add_adapter(LoraConfig(r=rank, lora_alpha=lora_alpha or rank, target_modules=targets))
    result = set_peft_model_state_dict(transformer, state)
    if getattr(result, "unexpected_keys", None):
        raise ValueError(f"adapter does not match this model: {result.unexpected_keys[:3]}")
    transformer.fuse_lora()
    transformer.unload_lora()
    return transformer


def _parse_request(data: bytes) -> dict[str, Any]:
    try:
        req = json.loads(data.decode("utf-8"))
        if isinstance(req, dict):
            return req
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass
    return {"prompt": data.decode("utf-8", errors="replace")}


def _decode_images(req: dict[str, Any], max_refs: int) -> list:
    from PIL import Image

    raw = req.get("images_b64")
    if raw is None:
        raw = [req["image_b64"]] if req.get("image_b64") else []
    if isinstance(raw, str):
        raw = [raw]
    if len(raw) > max_refs:
        raise ValueError(f"at most {max_refs} reference images, got {len(raw)}")
    images = []
    for i, item in enumerate(raw):
        if isinstance(item, str) and item.startswith("data:"):
            item = item.split(",", 1)[-1]      # accept data URLs from browsers
        try:
            blob = base64.b64decode(item, validate=False)
            images.append(Image.open(io.BytesIO(blob)).convert("RGB"))
        except (binascii.Error, ValueError, OSError) as exc:
            raise ValueError(f"images_b64[{i}] is not a base64 PNG/JPEG/WebP image") from exc
    return images


def _fit_area(image, max_area: int):
    """Downscale (never upscale) to max_area, dimensions on the 16-px grid."""
    from PIL import Image

    w, h = image.size
    scale = min(1.0, (max_area / (w * h)) ** 0.5)
    new_w = max(GRID, int(w * scale) // GRID * GRID)
    new_h = max(GRID, int(h * scale) // GRID * GRID)
    if (new_w, new_h) == (w, h):
        return image
    return image.resize((new_w, new_h), Image.LANCZOS)


def _snap_size(width: int, height: int, max_area: int) -> tuple[int, int]:
    """Floor to the 16-px grid first, then scale down if still over max_area."""
    width, height = max(256, width // GRID * GRID), max(256, height // GRID * GRID)
    if width * height > max_area:
        scale = (max_area / (width * height)) ** 0.5
        width = max(256, int(width * scale) // GRID * GRID)
        height = max(256, int(height * scale) // GRID * GRID)
    return width, height


def _encode(image, fmt: str) -> str:
    buf = io.BytesIO()
    if fmt == "png":
        image.save(buf, format="PNG")
    else:
        image.save(buf, format=fmt.upper(), quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")
