"""FLUX.2 [klein] + LoRA + NVFlare adapter: teach an image model a style, a
character or a product from a handful of captioned images.

The training step follows diffusers' `train_dreambooth_lora_flux2_klein.py`
(flow matching, loss on `noise - latents`). What is different is the memory
plan, so the job fits one 16 GB card:

  1. the Qwen3 text encoder encodes every caption once, then is freed;
  2. the VAE encodes every image once, then is freed;
  3. only the 4B transformer stays on the GPU, for all rounds.

Only the LoRA adapter travels between workers and the server.

Public API:
    train_steps(transformer, scheduler, data, ...)  -> mean loss
    make_fl_adapter(model_id, ...)                  -> fl_train_model

Shard layout:
    shard_X.zip
        images/<id>.jpg
        data.jsonl     # {"image": "images/<id>.jpg", "caption": "a cat, yarn art style"}
"""
import gc
import json
import os
import random

import torch

# The client process lives across rounds: encode the shard and load the
# transformer once.
_CACHE = {}


def lora_targets(transformer) -> list:
    """Attention projections of both block types (the reference script's default)."""
    return ["to_k", "to_q", "to_v", "to_out.0", "to_qkv_mlp_proj"] + [
        f"single_transformer_blocks.{i}.attn.to_out" for i in range(len(transformer.single_transformer_blocks))
    ]


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


def encode_shard(model_id: str, data_root: str, resolution: int, device, dtype, logger=None) -> dict:
    """Captions -> text embeddings, images -> normalized VAE latents. Both on CPU afterwards."""
    from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline

    with open(os.path.join(data_root, "data.jsonl")) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        raise ValueError("data.jsonl is empty")

    # 1) text: one embedding per distinct caption, plus the empty prompt for caption dropout.
    #    The pipeline's own default hidden layers are used, so training sees
    #    exactly the embeddings inference will produce.
    captions = sorted({r["caption"] for r in rows})
    text_pipe = Flux2KleinPipeline.from_pretrained(
        model_id, vae=None, transformer=None, scheduler=None, torch_dtype=dtype,
    )
    text_pipe.text_encoder.to(device)
    embeds = {}
    with torch.no_grad():
        for cap in captions + [""]:
            e, ids = text_pipe.encode_prompt(prompt=cap, device=device)
            embeds[cap] = (e[0].cpu(), ids[0].cpu())
    del text_pipe
    _free()

    # 2) images
    vae = AutoencoderKLFlux2.from_pretrained(model_id, subfolder="vae", torch_dtype=dtype).to(device)
    bn_mean = vae.bn.running_mean.view(1, -1, 1, 1)
    bn_std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
    latents = []
    with torch.no_grad():
        for r in rows:
            px = _load_image(os.path.join(data_root, r["image"]), resolution).unsqueeze(0).to(device, dtype)
            z = Flux2KleinPipeline._patchify_latents(vae.encode(px).latent_dist.mode())
            latents.append(((z - bn_mean.to(z)) / bn_std.to(z))[0].cpu())
    del vae
    _free()

    if logger:
        logger({"msg": f"image shard: {len(rows)} images at about {resolution}x{resolution}, {len(captions)} distinct captions"})
    return {"latents": latents, "captions": [r["caption"] for r in rows], "embeds": embeds}


def train_steps(
    transformer, scheduler, data: dict, steps: int, batch_size: int, lr: float,
    grad_accum: int = 1, caption_dropout: float = 0.05, device="cpu", autocast_dtype=None, logger=None,
) -> float:
    """Run `steps` optimizer steps of flow-matching LoRA training. Returns the mean loss."""
    from diffusers import Flux2KleinPipeline

    params = [p for p in transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    n = len(data["latents"])
    sigmas_all = scheduler.sigmas.to(device)
    n_train = scheduler.config.num_train_timesteps
    transformer.train()
    total = 0.0

    for step in range(steps):
        for _ in range(grad_accum):
            first = random.randrange(n)
            same = [i for i in range(n) if data["latents"][i].shape == data["latents"][first].shape]
            idx = [first] + random.choices(same, k=batch_size - 1)      # one shape per batch
            x0 = torch.stack([data["latents"][i] for i in idx]).to(device)
            caps = [("" if random.random() < caption_dropout else data["captions"][i]) for i in idx]
            prompt_embeds = torch.stack([data["embeds"][c][0] for c in caps]).to(device)
            text_ids = torch.stack([data["embeds"][c][1] for c in caps]).to(device)

            noise = torch.randn_like(x0)
            t_idx = torch.randint(0, n_train, (len(idx),), device=device)
            sigma = sigmas_all[t_idx].view(-1, 1, 1, 1).to(x0.dtype)
            noisy = (1.0 - sigma) * x0 + sigma * noise          # z_t = (1 - t) x + t z
            img_ids = Flux2KleinPipeline._prepare_latent_ids(x0).to(device)
            packed = Flux2KleinPipeline._pack_latents(noisy)
            guidance = torch.ones(len(idx), device=device) if transformer.config.guidance_embeds else None

            with torch.autocast(device_type=torch.device(device).type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                pred = transformer(
                    hidden_states=packed,
                    timestep=sigma.flatten().to(packed.dtype),     # scheduler timestep / 1000
                    guidance=guidance,
                    encoder_hidden_states=prompt_embeds,
                    txt_ids=text_ids,
                    img_ids=img_ids,
                    return_dict=False,
                )[0]
            pred = pred[:, : packed.size(1)]
            pred = Flux2KleinPipeline._unpack_latents_with_ids(pred, img_ids)   # (B, C, H, W)
            loss = torch.nn.functional.mse_loss(pred.float(), (noise - x0).float())
            (loss / grad_accum).backward()
            total += loss.item() / grad_accum
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if logger and (step + 1) % 25 == 0:
            logger({"msg": f"step {step + 1}/{steps} loss {total / (step + 1):.4f}"})
    return total / max(steps, 1)


def add_lora(transformer, rank: int, alpha: int):
    from peft import LoraConfig

    transformer.requires_grad_(False)
    transformer.add_adapter(LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=0.0, init_lora_weights="gaussian",
        target_modules=lora_targets(transformer),
    ))
    # Keep the trainable matrices in fp32: bf16 cannot represent small updates.
    for p in transformer.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return transformer


def make_fl_adapter(
    model_id: str = "black-forest-labs/FLUX.2-klein-base-4B",
    lora_rank: int = 16,
    lora_alpha: int = 16,
    resolution: int = 768,
    steps_per_round: int = 200,
    max_batch_size: int = 1,
    grad_accum: int = 1,
    max_lr: float = 1e-4,
    caption_dropout: float = 0.05,
):
    """Build fl_train_model for a FLUX.2 klein LoRA FL job."""

    def fl_train_model(payload, out_dir, logger=None):
        from diffusers import FlowMatchEulerDiscreteScheduler, Flux2Transformer2DModel
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        env = payload["env"]
        data_root = payload["dataset"]["data_root"]
        cuda = torch.cuda.is_available()
        device = "cuda" if cuda else "cpu"
        dtype = torch.bfloat16 if cuda else torch.float32

        if "data" not in _CACHE:
            _CACHE["data"] = encode_shard(model_id, data_root, resolution, device, dtype, logger)
        if "transformer" not in _CACHE:
            transformer = Flux2Transformer2DModel.from_pretrained(model_id, subfolder="transformer", torch_dtype=dtype)
            transformer.enable_gradient_checkpointing()
            _CACHE["transformer"] = add_lora(transformer, lora_rank, lora_alpha).to(device)
            _CACHE["scheduler"] = FlowMatchEulerDiscreteScheduler.from_pretrained(model_id, subfolder="scheduler")
        transformer, data = _CACHE["transformer"], _CACHE["data"]

        if payload.get("initial_weights"):
            set_peft_model_state_dict(
                transformer, {k: torch.as_tensor(v) for k, v in payload["initial_weights"].items()}
            )

        # One "local epoch" is steps_per_round optimizer steps: with a few dozen
        # images an epoch over the data would be far too short to be a round.
        loss = train_steps(
            transformer, _CACHE["scheduler"], data,
            steps=steps_per_round * int(env["local_epochs"]),
            batch_size=min(int(env["batch_size"]), max_batch_size),
            lr=min(float(env.get("learning_rate", max_lr)), max_lr),
            grad_accum=grad_accum, caption_dropout=caption_dropout,
            device=device, autocast_dtype=torch.bfloat16 if cuda else None, logger=logger,
        )
        if logger:
            logger({"msg": f"round {env.get('CURRENT_ROUND')} mean loss {loss:.4f}"})

        weights = {k: v.detach().float().cpu() for k, v in get_peft_model_state_dict(transformer).items()}
        return {"weights": weights, "samples": len(data["latents"])}

    return fl_train_model
