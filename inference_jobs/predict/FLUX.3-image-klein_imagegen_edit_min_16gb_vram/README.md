# FLUX 3 Image [klein]: text-to-image and image editing (predictor mode)

**Written 2026-12-21, not booted.** Black Forest Labs' 5.6B image model, distilled to
16 steps. Prompt in, image out; or image(s) + instruction in, edited image out. The
request format is the one of
[`../FLUX.2-klein-4B_imagegen_edit_min_16gb_vram`](../FLUX.2-klein-4B_imagegen_edit_min_16gb_vram/README.md).

**Take FLUX.2 klein first** if you serve customers: it is Apache-2.0, not gated, and
needs 4 steps instead of 16.

Checked with a tiny random model on a CPU, under the platform's `numpy<2`:
text-to-image, editing with two reference images, and merging a LoRA. The real
weights are gated and were not run.

## Licence

FLUX Kommunity License, not Apache-2.0. As we read version 1.0 (not legal advice):
commercial use of the images only below US$5 million of yearly revenue; giving end
users access does not count as non-commercial use; offering the model to others as an
API is not mentioned; commercial users must filter or review outputs and disclose AI
images where the law requires it. Ask BFL before you serve it to anyone else.

## Resources

| VRAM min→rec | CPU | RAM | Min free disk |
|---|---|---|---|
| 16 → 32 GB | 8 | 32 GB | ~40 GB (image 8 + weights 20) |

Estimates. In bf16 the transformer is 11 GB and the Qwen3-VL text encoder 9 GB. Below
28 GB of VRAM they take turns on the GPU and wait in RAM.

## Prompts

Describe the whole picture in several sentences: subject, action, place, light,
camera. BFL runs a separate "prompt upsampler" model in front of FLUX 3 and says not
to use the model without one. This job leaves it out, because it does not fit next to
the rest on 16 GB: let a chat model expand short prompts first.

## Request / response

| field | default | notes |
|---|---|---|
| `prompt` | required | a full description, or the edit instruction |
| `images_b64` | none | up to 2 base64 images; `image_b64` for one |
| `width` / `height` | 1024×1024, or the first image's aspect at ~1 MP | snapped to 16 px |
| `steps` | 16 | at most 32 |
| `num_images` | 1 | up to 2, seeds `seed`, `seed+1` |
| `seed`, `format` | random, `png` | `jpeg` / `webp` too |

Response: `images_b64`, `image_b64`, `mode`, `width`, `height`, `steps`, `seeds`, `elapsed_ms`.

## Deploy & test

Accept the licence on the
[model page](https://huggingface.co/black-forest-labs/flux-3-image-klein) and put a
read token into `.env` as `HF_TOKEN`. `submit.py` writes it into a temporary copy of
`inference.yaml`; the token is stored with the submitted job.

```bash
pip install -U "resontech>=0.2.1" python-dotenv   # Python 3.11+
cp .env.example .env
python submit.py            # first boot pulls about 20 GB
python predict.py
python predict.py --image photo.jpg "make the jacket dark green, keep everything else"
```

**Your own style or character:** train a LoRA with
[FLUX.3-klein_image-style_lora](../../../training/nvflare/FLUX.3-klein_image-style_lora/README.md), put
`GLOBAL_MODEL.pt` into `model/`, uncomment `path` in `inference.yaml`, submit.

## Before listing

1. Settle the licence question above.
2. Boot on a 16 GB card; record peak VRAM and the time for a 1024×1024 image.
3. Drop the "not booted" marker.
