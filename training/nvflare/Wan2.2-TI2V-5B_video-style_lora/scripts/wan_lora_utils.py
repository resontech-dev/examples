"""Wan2.2-TI2V-5B + LoRA + NVFlare adapter: teach a video model a motion, an
effect, a style or a subject from a few short clips or still images.

Memory plan, so that the job fits one 16 GB card:

  1. the UMT5 text encoder (11.4 GB) encodes every caption once, then is freed;
  2. the VAE encodes every clip once, then is freed;
  3. only the 5B transformer stays on the GPU, for all rounds.

Only the LoRA adapter travels between workers and the server.

Public API:
    training_step(transformer, x0, prompt, ...)  -> loss
    make_fl_adapter(model_id, ...)               -> fl_train_model

Shard layout:
    shard_X.zip
        clips/<id>/000.jpg 001.jpg ...   # 24 fps, all the same size; one frame = a still image
        data.jsonl                       # {"clip": "clips/<id>", "frames": 49, "caption": "..."}
"""
import gc
import json
import os
import random

import torch

FLOW_SHIFT = 5.0        # the scheduler shift this model is sampled with
MAX_TEXT_TOKENS = 512   # what the inference pipeline uses
LORA_TARGETS = r"blocks\.\d+\.(attn1|attn2)\.(to_q|to_k|to_v|to_out\.0)|blocks\.\d+\.ffn\.net\.(0\.proj|2)"

# The client process lives across rounds: encode the shard and load the
# transformer once.
_CACHE = {}


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_clip(folder: str, frames: int) -> torch.Tensor:
    """(3, frames, H, W) in [-1, 1]."""
    import numpy as np
    from PIL import Image

    images = []
    for i in range(frames):
        with Image.open(os.path.join(folder, f"{i:03d}.jpg")) as img:
            images.append(torch.from_numpy(np.asarray(img.convert("RGB")).copy()))
    clip = torch.stack(images).permute(3, 0, 1, 2).float() / 127.5 - 1.0
    if clip.shape[2] % 32 or clip.shape[3] % 32 or (frames - 1) % 4:
        raise ValueError(f"{folder}: sides must be multiples of 32 and frames 4k+1; use build_shards.py")
    return clip


def encode_captions(model_id: str, revision, captions: list, device, dtype) -> dict:
    """One embedding per distinct caption, made by the inference pipeline's own code."""
    from diffusers import WanPipeline

    pipe = WanPipeline.from_pretrained(
        model_id, revision=revision, vae=None, transformer=None, scheduler=None, torch_dtype=dtype,
    )
    if device == "cuda" and torch.cuda.mem_get_info()[0] < 13 * 2**30:
        device = "cpu"                       # does not fit next to the desktop: slower, same result
        pipe.text_encoder.to(torch.float32)
    pipe.text_encoder.to(device)
    embeds = {}
    with torch.no_grad():
        for cap in captions:
            e, _ = pipe.encode_prompt(
                cap, do_classifier_free_guidance=False, max_sequence_length=MAX_TEXT_TOKENS, device=device,
            )
            embeds[cap] = e[0].to("cpu", dtype)
    del pipe
    _free()
    return embeds


def encode_clips(model_id: str, revision, data_root: str, rows: list, device) -> list:
    """Clips -> normalized latents (48, T, H/16, W/16), on the CPU afterwards."""
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(
        model_id, revision=revision, subfolder="vae", torch_dtype=torch.float32).to(device)
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(device)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(device)
    latents = []
    with torch.no_grad():
        for r in rows:
            px = _load_clip(os.path.join(data_root, r["clip"]), r["frames"]).unsqueeze(0).to(device)
            try:
                z = vae.encode(px).latent_dist.mode()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                vae.enable_tiling()
                z = vae.encode(px).latent_dist.mode()
            latents.append(((z - mean) / std)[0].half().cpu())
    del vae
    _free()
    return latents


def training_step(
    transformer, x0: torch.Tensor, prompt: torch.Tensor, keep_first_frame: bool,
    shift: float = FLOW_SHIFT, generator=None,
) -> torch.Tensor:
    """Flow-matching loss on `noise - latents` for one batch.

    With `keep_first_frame` the first latent frame stays clean and its tokens
    get timestep 0: that is how this model is conditioned on an image.
    """
    b, _, t, h, w = x0.shape
    noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
    u = torch.rand(b, device=x0.device, generator=generator)
    sigma = (shift * u / (1 + (shift - 1) * u)).view(-1, 1, 1, 1, 1)
    noisy = (1 - sigma) * x0 + sigma * noise
    mask = torch.ones(b, 1, t, h, w, device=x0.device)       # 1 = noisy, 0 = given
    if keep_first_frame and t > 1:
        mask[:, :, 0] = 0
        noisy = mask * noisy + (1 - mask) * x0
    if transformer.config.in_channels != x0.shape[1]:
        raise ValueError("this job supports Wan2.2-TI2V-5B only")
    # One timestep per token (the transformer patches latents 2 x 2).
    timestep = (mask[:, 0, :, ::2, ::2] * sigma.view(-1, 1, 1, 1) * 1000).flatten(1)
    pred = transformer(
        hidden_states=noisy, timestep=timestep, encoder_hidden_states=prompt, return_dict=False,
    )[0]
    error = (pred.float() - (noise - x0).float()) ** 2 * mask
    return error.sum() / (mask.sum() * x0.shape[1])


def train_steps(
    transformer, data: dict, steps: int, batch_size: int, lr: float,
    caption_dropout: float, i2v_share: float, device: str, autocast_dtype=None, logger=None,
) -> float:
    """Run `steps` optimizer steps. Returns the mean loss."""
    params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    # A batch needs clips of one shape: images and clips are batched separately.
    groups = {}
    for i, z in enumerate(data["latents"]):
        groups.setdefault(tuple(z.shape), []).append(i)
    transformer.train()
    total = 0.0
    for step in range(steps):
        first = random.randrange(len(data["latents"]))
        pool = groups[tuple(data["latents"][first].shape)]
        idx = [first] + [random.choice(pool) for _ in range(batch_size - 1)]
        x0 = torch.stack([data["latents"][i] for i in idx]).to(device).float()
        caps = ["" if random.random() < caption_dropout else data["captions"][i] for i in idx]
        prompt = torch.stack([data["embeds"][c] for c in caps]).to(device)
        with torch.autocast(device, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            loss = training_step(transformer, x0, prompt, keep_first_frame=random.random() < i2v_share)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        total += loss.item()
        if logger and (step + 1) % 25 == 0:
            logger({"msg": f"step {step + 1}/{steps} loss {total / (step + 1):.4f}"})
    return total / max(steps, 1)


def load_transformer(model_id: str, revision, quant, device: str, dtype):
    from diffusers import WanTransformer3DModel

    kwargs = {}
    if quant == "nf4":
        from diffusers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
        kwargs["device_map"] = {"": device}
    elif quant is not None:
        raise ValueError(f"QUANT must be None or 'nf4', got {quant!r}")
    transformer = WanTransformer3DModel.from_pretrained(
        model_id, revision=revision, subfolder="transformer", torch_dtype=dtype, **kwargs)
    return transformer if quant else transformer.to(device)


def add_lora(transformer, rank: int, alpha: int):
    from peft import LoraConfig

    transformer.requires_grad_(False)
    transformer.add_adapter(LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=0.0, init_lora_weights="gaussian", target_modules=LORA_TARGETS,
    ))
    # Keep the trainable matrices in fp32: bf16 cannot represent small updates.
    for p in transformer.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    transformer.enable_gradient_checkpointing()
    return transformer


def make_fl_adapter(
    model_id: str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    revision=None,
    lora_rank: int = 16,
    lora_alpha: int = 16,
    steps_per_round: int = 200,
    max_batch_size: int = 1,
    max_lr: float = 1e-4,
    caption_dropout: float = 0.05,
    i2v_share: float = 0.3,
    quant=None,
):
    """Build fl_train_model for a Wan2.2-TI2V-5B LoRA job."""

    def fl_train_model(payload, out_dir, logger=None):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        env = payload["env"]
        data_root = payload["dataset"]["data_root"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        if "data" not in _CACHE:
            with open(os.path.join(data_root, "data.jsonl"), encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            if not rows:
                raise ValueError("data.jsonl is empty")
            captions = [r["caption"] for r in rows]
            embeds = encode_captions(model_id, revision, sorted(set(captions)) + [""], device, dtype)
            latents = encode_clips(model_id, revision, data_root, rows, device)
            _CACHE["data"] = {"latents": latents, "captions": captions, "embeds": embeds}
            if logger:
                stills = sum(r["frames"] == 1 for r in rows)
                logger({"msg": f"shard: {len(rows) - stills} clips, {stills} images, "
                               f"largest latent {tuple(max((z.shape for z in latents), key=lambda s: s.numel()))}"})
        if "transformer" not in _CACHE:
            _CACHE["transformer"] = add_lora(
                load_transformer(model_id, revision, quant, device, dtype), lora_rank, lora_alpha)
        transformer, data = _CACHE["transformer"], _CACHE["data"]

        if payload.get("initial_weights"):
            set_peft_model_state_dict(
                transformer, {k: torch.as_tensor(v) for k, v in payload["initial_weights"].items()})

        # One "local epoch" is steps_per_round optimizer steps: with a few dozen
        # clips an epoch over the data would be far too short to be a round.
        loss = train_steps(
            transformer, data,
            steps=steps_per_round * int(env["local_epochs"]),
            batch_size=max(1, min(int(env["batch_size"]), max_batch_size)),
            lr=min(float(env.get("learning_rate", max_lr)), max_lr),
            caption_dropout=caption_dropout, i2v_share=i2v_share,
            device=device, autocast_dtype=torch.bfloat16 if device == "cuda" else None, logger=logger,
        )
        if logger:
            logger({"msg": f"round {env.get('CURRENT_ROUND')} mean loss {loss:.4f}"})
        weights = {k: v.detach().float().cpu().clone() for k, v in get_peft_model_state_dict(transformer).items()}
        return {"weights": weights, "samples": len(data["latents"])}

    return fl_train_model
