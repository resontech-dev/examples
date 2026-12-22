"""Same prompts, same seeds, with and without the adapter: one picture to compare.

Draws a grid: a row per prompt, a column for the stock model and one for every
adapter. Pass the files of several rounds (run_local.py --keep-rounds) to see
where the style is in and the pictures are not yet over-baked.

    python preview.py --adapter local_run/GLOBAL_MODEL.pt \
        --prompt "narbut_style. A fox reading a newspaper in a cafe" \
        --prompt "A photo of a bicycle by a river"          # no trigger: should stay a photo
    python preview.py --adapter local_run/round_2.pt --adapter local_run/round_5.pt --prompt "..."
    python preview.py --adapter ... --base --prompt "..."      # the slow Base model, 50 steps

By default it draws with the distilled 4-step model that the inference job
serves. Text encoder and transformer are never on the GPU together, so 16 GB is
enough for either model (estimate).
"""
import argparse
import gc
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "inference_jobs/predict/FLUX.2-klein-4B_imagegen_edit_min_16gb_vram/scripts"))


def free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, action="append", required=True)
    ap.add_argument("--prompt", action="append", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--base", action="store_true", help="draw with FLUX.2-klein-base-4B, 50 steps, guidance 4")
    ap.add_argument("--model", help="another repo or a local folder")
    ap.add_argument("--lora-alpha", type=int, help="only if training used alpha != rank")
    ap.add_argument("--out", type=Path, default=HERE / "local_run" / "preview.jpg")
    a = ap.parse_args()

    from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
    from klein_serve import merge_lora

    repo = a.model or ("black-forest-labs/FLUX.2-klein-base-4B" if a.base else "black-forest-labs/FLUX.2-klein-4B")
    steps, guidance = (50, 4.0) if a.base else (4, 1.0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    pipe = Flux2KleinPipeline.from_pretrained(repo, transformer=None, torch_dtype=dtype)
    pipe.text_encoder.to(device)
    with torch.no_grad():
        embeds = [pipe.encode_prompt(prompt=p, device=device)[0].cpu() for p in a.prompt]
        empty = pipe.encode_prompt(prompt="", device=device)[0].cpu()
    pipe.text_encoder = None
    free()

    columns = []
    for adapter in [None, *a.adapter]:
        transformer = Flux2Transformer2DModel.from_pretrained(repo, subfolder="transformer", torch_dtype=dtype)
        if adapter:
            transformer = merge_lora(transformer, str(adapter), a.lora_alpha)
        pipe.transformer = transformer
        pipe.to(device)
        name = adapter.stem if adapter else "stock model"
        images = []
        for e in embeds:
            images.append(pipe(
                prompt_embeds=e.to(device), negative_prompt_embeds=empty.to(device) if a.base else None,
                width=a.size, height=a.size, num_inference_steps=steps, guidance_scale=guidance,
                generator=torch.Generator("cpu").manual_seed(a.seed),
            ).images[0])
            print(f"{name}: {len(images)}/{len(embeds)}", flush=True)
        columns.append((name, images))
        pipe.transformer = None
        del transformer
        free()

    side, bar = min(512, a.size), 24
    grid = Image.new("RGB", (side * len(columns), bar + side * len(a.prompt)), "white")
    draw = ImageDraw.Draw(grid)
    for x, (name, images) in enumerate(columns):
        draw.text((x * side + 6, 6), name, fill="black")
        for y, image in enumerate(images):
            grid.paste(image.resize((side, side), Image.LANCZOS), (x * side, bar + y * side))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(a.out, quality=92)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
