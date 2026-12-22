"""FLUX 3 Image [klein] + LoRA + NVFlare adapter: teach an image model a style, a
character or a product from a handful of captioned images.

The training step follows diffusers' `train_dreambooth_lora_flux3_klein.py`
(flow matching with a fixed shift of 6.93, loss on `noise - latents`). The
memory plan is ours, so that the job fits one 16 GB card:

  1. the Qwen3-VL text encoder (about 9 GB) encodes every caption once, then is freed;
  2. the VAE encodes every image once, then is freed;
  3. only the transformer stays on the GPU, in 4 bits by default.

Only the LoRA adapter travels between workers and the server.

Public API:
    encode_prompt(text_encoder, tokenizer, prompt, pad_to)  -> (tokens, 20480)
    train_steps(transformer, scheduler, data, ...)          -> mean loss
    make_fl_adapter(model_id, ...)                          -> fl_train_model

Shard layout:
    shard_X.zip
        images/<id>.jpg
        data.jsonl     # {"image": "images/<id>.jpg", "caption": "narbut_style. A mouse ..."}
"""
import gc
import json
import math
import os
import random

import torch

FLOW_SHIFT = 6.93                                   # the pipeline's own fixed schedule
IMAGE_ROPE_SCALE = 0.5                              # height and width position ids are halved
TEXT_PAD_MULTIPLE = 80                              # the text window grows in steps of 80 tokens
TEXT_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)        # Qwen3-VL hidden states the model reads
MAX_TOKENS = 512

# The client process lives across rounds: encode the shard and load the
# transformer once.
_CACHE = {}

LORA_TARGETS = ["to_q", "to_k", "to_v", "to_out.0", "ff.linear_in", "ff.linear_out"]


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ── inputs, as the FLUX 3 pipeline builds them ──────────────────────────────
@torch.no_grad()
def encode_prompt(text_encoder, tokenizer, prompt: str, pad_to: int = 0, layers=TEXT_LAYERS) -> torch.Tensor:
    """One caption -> stacked hidden states, padded to a multiple of 80 tokens.

    The transformer attends to the padding, so the window size is part of the
    input. `pad_to` gives the empty prompt the window of the caption it replaces.
    """
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    n = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_TOKENS)["input_ids"].shape[1]
    window = min(max(math.ceil(n / TEXT_PAD_MULTIPLE) * TEXT_PAD_MULTIPLE, pad_to), MAX_TOKENS)
    enc = tokenizer(text, return_tensors="pt", padding="max_length", padding_side="right",
                    truncation=True, max_length=window).to(text_encoder.device)
    mask = enc["attention_mask"]
    positions = torch.arange(window, device=mask.device)[None].masked_fill(mask == 0, 1)
    out = text_encoder(input_ids=enc["input_ids"], attention_mask=mask, position_ids=positions,
                       output_hidden_states=True, use_cache=False)
    return torch.cat([out.hidden_states[k] for k in layers], dim=-1)[0].cpu()


def patchify(z: torch.Tensor) -> torch.Tensor:
    """(1, C, H, W) -> (1, 4C, H/2, W/2)."""
    b, c, h, w = z.shape
    z = z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
    return z.reshape(b, c * 4, h // 2, w // 2)


def pack(z: torch.Tensor) -> torch.Tensor:
    return z.flatten(2).transpose(1, 2)              # (B, C, H, W) -> (B, H*W, C)


def image_ids(height: int, width: int) -> torch.Tensor:
    one = torch.arange(1)
    ids = torch.cartesian_prod(one, torch.arange(height), torch.arange(width), one).float()
    ids[:, 1:3] *= IMAGE_ROPE_SCALE
    return ids


def text_ids(n: int) -> torch.Tensor:
    ids = torch.zeros(n, 4)
    ids[:, 3] = torch.arange(n)
    return ids


# ── data ────────────────────────────────────────────────────────────────────
def _load_image(path: str, resolution: int) -> torch.Tensor:
    """Resize to about resolution x resolution pixels, keep the aspect ratio, scale to [-1, 1].

    Sides are multiples of 32, so a few pixels are cropped. Pictures longer than
    2:1 are cropped to 2:1.
    """
    import numpy as np
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    aspect = min(2.0, max(0.5, img.width / img.height))
    width = max(32, round(resolution * aspect**0.5 / 32) * 32)
    height = max(32, round(resolution / aspect**0.5 / 32) * 32)
    img = ImageOps.fit(img, (width, height), Image.LANCZOS)
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 127.5 - 1.0


def encode_shard(model_id: str, revision, data_root: str, resolution: int, device, dtype, logger=None) -> dict:
    """Captions -> text embeddings, images -> normalized VAE latents. Both on CPU afterwards."""
    from diffusers import AutoencoderKLFlux2
    from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

    with open(os.path.join(data_root, "data.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError("data.jsonl is empty")

    tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer", revision=revision)
    encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, subfolder="text_encoder", revision=revision, dtype=dtype).to(device).eval()
    captions = {c: encode_prompt(encoder, tokenizer, c) for c in sorted({r["caption"] for r in rows})}
    empty = {n: encode_prompt(encoder, tokenizer, "", pad_to=n) for n in {len(e) for e in captions.values()}}
    del encoder
    _free()

    vae = AutoencoderKLFlux2.from_pretrained(model_id, subfolder="vae", revision=revision, torch_dtype=dtype).to(device)
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    latents = []
    with torch.no_grad():
        for r in rows:
            px = _load_image(os.path.join(data_root, r["image"]), resolution).unsqueeze(0).to(device, dtype)
            z = patchify(vae.encode(px).latent_dist.mode())
            latents.append(((z - mean.to(z)) / std.to(z)).cpu())
    del vae
    _free()
    if logger:
        logger({"msg": f"image shard: {len(rows)} images at about {resolution}x{resolution}, "
                       f"{len(captions)} distinct captions"})
    return {"latents": latents, "captions": [r["caption"] for r in rows], "embeds": captions, "empty": empty}


# ── training ────────────────────────────────────────────────────────────────
def train_steps(
    transformer, scheduler, data: dict, steps: int, images_per_step: int, lr: float,
    caption_dropout: float = 0.05, device="cpu", autocast_dtype=None, logger=None,
) -> float:
    """Run `steps` optimizer steps of flow-matching LoRA training. Returns the mean loss.

    Images go through one at a time and gradients add up: every caption keeps
    the text window it would have in the pipeline, and memory does not grow.
    """
    params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sigmas = scheduler.sigmas.to(device)
    n_train = scheduler.config.num_train_timesteps
    transformer.train()
    total = 0.0
    for step in range(steps):
        for _ in range(images_per_step):
            i = random.randrange(len(data["latents"]))
            x0 = data["latents"][i].to(device)
            embeds = data["embeds"][data["captions"][i]]
            if random.random() < caption_dropout:
                embeds = data["empty"][len(embeds)]
            sigma = sigmas[torch.randint(0, n_train, (1,), device=device)].to(x0.dtype)
            noise = torch.randn_like(x0)
            noisy = (1.0 - sigma) * x0 + sigma * noise
            with torch.autocast(torch.device(device).type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                pred = transformer(
                    hidden_states=pack(noisy),
                    img_ids=image_ids(*x0.shape[-2:]).to(device),
                    timestep=sigma,                          # 0..1; the model scales it itself
                    encoder_hidden_states=embeds[None].to(device),
                    txt_ids=text_ids(len(embeds)).to(device),
                    return_dict=False,
                )[0]
            loss = torch.nn.functional.mse_loss(pred.float(), pack(noise - x0).float())
            (loss / images_per_step).backward()
            total += loss.item() / images_per_step
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if logger and (step + 1) % 25 == 0:
            logger({"msg": f"step {step + 1}/{steps} loss {total / (step + 1):.4f}"})
    return total / max(steps, 1)


def load_transformer(model_id: str, revision, quant, rank: int, alpha: int, device, dtype):
    from diffusers import Flux3Transformer2DModel
    from peft import LoraConfig

    kwargs = {}
    if quant == "nf4":
        from diffusers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
    elif quant is not None:
        raise ValueError(f'QUANT must be "nf4" or None, got {quant!r}')
    transformer = Flux3Transformer2DModel.from_pretrained(
        model_id, subfolder="transformer", revision=revision, torch_dtype=dtype, **kwargs)
    transformer.requires_grad_(False)
    transformer.enable_gradient_checkpointing()
    transformer.add_adapter(LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=0.0, init_lora_weights="gaussian",
        target_modules=LORA_TARGETS,
        exclude_modules=r"mode_blocks\.image_cond\..*",      # reference images: not used in text-to-image
    ))
    # Keep the trainable matrices in fp32: bf16 cannot represent small updates.
    for p in transformer.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return transformer.to(device)


def make_fl_adapter(
    model_id: str = "black-forest-labs/flux-3-image-klein-base",
    revision=None,
    quant="nf4",
    lora_rank: int = 16,
    lora_alpha: int = 16,
    resolution: int = 768,
    steps_per_round: int = 300,
    max_lr: float = 1e-4,
    caption_dropout: float = 0.05,
):
    """Build fl_train_model for a FLUX 3 klein LoRA FL job."""

    def fl_train_model(payload, out_dir, logger=None):
        from diffusers import FlowMatchEulerDiscreteScheduler
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        env = payload["env"]
        cuda = torch.cuda.is_available()
        device = "cuda" if cuda else "cpu"
        dtype = torch.bfloat16 if cuda else torch.float32

        if "data" not in _CACHE:
            _CACHE["data"] = encode_shard(
                model_id, revision, payload["dataset"]["data_root"], resolution, device, dtype, logger)
        if "transformer" not in _CACHE:
            _CACHE["transformer"] = load_transformer(model_id, revision, quant, lora_rank, lora_alpha, device, dtype)
        transformer, data = _CACHE["transformer"], _CACHE["data"]

        if payload.get("initial_weights"):
            set_peft_model_state_dict(
                transformer, {k: torch.as_tensor(v) for k, v in payload["initial_weights"].items()})

        # One "local epoch" is steps_per_round optimizer steps: with a few dozen
        # images an epoch over the data would be far too short to be a round.
        loss = train_steps(
            transformer, FlowMatchEulerDiscreteScheduler(shift=FLOW_SHIFT, use_dynamic_shifting=False), data,
            steps=steps_per_round * int(env["local_epochs"]),
            images_per_step=max(1, int(env["batch_size"])),
            lr=min(float(env.get("learning_rate", max_lr)), max_lr),
            caption_dropout=caption_dropout, device=device,
            autocast_dtype=torch.bfloat16 if cuda else None, logger=logger,
        )
        if logger:
            logger({"msg": f"round {env.get('CURRENT_ROUND')} mean loss {loss:.4f}"})
        weights = {k: v.detach().float().cpu() for k, v in get_peft_model_state_dict(transformer).items()}
        return {"weights": weights, "samples": len(data["latents"])}

    return fl_train_model
