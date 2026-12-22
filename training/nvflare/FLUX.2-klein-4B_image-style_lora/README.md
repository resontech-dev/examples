# FLUX.2-klein-4B_image-style_lora — teach FLUX.2 a style, a character or a product

LoRA fine-tune of [FLUX.2 [klein] 4B Base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)
(Apache-2.0) on a handful of captioned images. A base image model has never
seen your mascot, your product or your house style; after this job it draws
them on request. Only the adapter moves between the workers and the server;
the images stay in each worker's shard.

Training uses the undistilled Base model, which BFL
[recommends for fine-tuning](https://docs.bfl.ai/flux_2/flux2_klein_training).
The LoRA is then served on the fast 4-step
[FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B). The
two models have the same 169 tensors with the same shapes, and the three layers
we compared differ by about 3 %, so an adapter should carry over. BFL does not
promise it: check with `preview.py`, and serve on Base if the result is weak.

The training step follows diffusers'
[`train_dreambooth_lora_flux2_klein.py`](https://github.com/huggingface/diffusers/blob/v0.43.0/examples/dreambooth/train_dreambooth_lora_flux2_klein.py).

## Hardware

One GPU per worker. Settings live in `scripts/model_def.py`.

| Card | Settings |
|---|---|
| 16 GB | defaults: 768 px, rank 16, batch 1 |
| 24 GB | `RESOLUTION = 1024`, `LORA_RANK = 32`, `MAX_BATCH_SIZE = 2` |
| 48 GB+ | `BASE_MODEL = "black-forest-labs/FLUX.2-klein-base-9B"`, 1024 px, rank 32–64 (gated, **non-commercial licence**) |

These are sizing estimates and have not been measured on a GPU. The 16 GB
plan rests on never holding two big models at once: the Qwen3 text encoder
(about 8 GB in bf16) encodes the captions and is freed, the VAE encodes the
images and is freed, and then only the 4B transformer (about 8 GB) stays for
training with gradient checkpointing. Host RAM: 24 GB or more.

What was checked, on a CPU: the whole path from a folder of images through
training, averaging and `preview.py` to the serving-side merge, with a tiny
random FLUX.2 model; image encoding with the real FLUX.2 VAE; collecting images
from Commons and captioning them; two clients in the NVFlare simulator. A run
with the real 4B weights was not.

## Federated use

Several sites, one shard each: every studio or brand trains on its own
images and the server averages the adapters each round. Give every site its
own trigger word and the merged adapter knows all of them. With one site,
use one shard; more workers do not improve a single small image set.

## Data

15–40 images for one character or product, 20–200 for a style. Vary pose,
background and lighting; keep the subject, or the style, the only constant. Any
aspect ratio works: images are resized to about the same number of pixels and
not squared.

**Where to get images**

- **Your phone.** A pet, a mug, a toy, your own drawings: 20–30 photos from
  different sides, in different light, on different backgrounds. The best source,
  because you own them and the model has never seen the subject.
- **Public-domain art**, for a style:

  ```bash
  pip install pillow
  python collect_commons.py
  ```

  The default set is the book graphics of Heorhiy Narbut (1886–1920), the
  Ukrainian artist who drew the 1918 hryvnia notes: up to 27 pictures in one
  hand. Any other [Wikimedia Commons](https://commons.wikimedia.org) category
  works with `--category`. Only public-domain and CC0 files are taken, and
  `my_images/sources.csv` records where each one came from. Commons slows
  scripts down, so allow up to an hour. Delete covers, pages of text and
  duplicates afterwards.

**Captions.** A `.txt` with the same name next to each image, with a made-up
trigger word. Leave out what the adapter should learn: for a style, describe the
scene and not the drawing; for a character, name it and do not describe its
looks.

```
my_images/
    001.jpg   001.txt      # "sks_mascot standing on a beach"
    002.png                # no .txt -> DEFAULT_CAPTION
```

`caption_images.py` writes them with a local vision model (about 10 GB of VRAM).
Read them and fix the mistakes.

```bash
python caption_images.py --trigger narbut_style                     # a style
python caption_images.py --trigger sks_cat --subject "a ginger cat" # one subject
```

Use only images you have the rights to, and get permission before training
on a real person's likeness.

## Run

```bash
pip install pillow                           # + datasets for the demo set
python build_shards.py                       # my_images/ -> shards/
```

Without `my_images/` you get `Norod78/Yarn-art-style`, 18 captioned images in
one style (the dataset card states no license: demo use).

**On your own card**, without the platform:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # RTX 50 needs CUDA 12.8 builds
pip install -r requirements/requirements.txt
python ../run_local.py --keep-rounds         # -> local_run/GLOBAL_MODEL.pt, round_1.pt ...
```

**On the platform**: upload the folder (`scripts/`, `configs/`, `requirements/`,
`shards/`) in the dashboard or submit it with the SDK.

Defaults: 5 rounds × 200 optimizer steps per worker, LR 1e-4, rank 16,
alpha 16, 5 % caption dropout. BFL suggests 1500–2500 steps for a style and
1500–3000 for a character: start with 1000, look at `preview.py`, and add rounds
with `run_local.py --resume --rounds 3` if the style is still weak.

## How to tell it worked

```bash
python preview.py --adapter local_run/round_2.pt --adapter local_run/round_5.pt \
    --prompt "narbut_style. A fox reading a newspaper in a cafe" \
    --prompt "A photo of a bicycle by a river"
```

One picture: a row per prompt, the stock model in the first column, the
adapters next to it, the same seed everywhere. The prompt with the trigger word
should show the style on a subject that was not in the training set. The one
without it should still be a photo: if it is not, use an earlier round. For a
number, compare CLIP or DINOv2 embeddings of generated and held-out images.

## Serve the LoRA

The result is `model_out/GLOBAL_MODEL.pt`. The FLUX.2 klein inference job
merges it at start-up:

1. Copy `GLOBAL_MODEL.pt` to
   `inference_jobs/predict/FLUX.2-klein-4B_imagegen_edit_min_16gb_vram/model/GLOBAL_MODEL.pt`;
   `submit.py` uploads it. If you submit in the dashboard, put it in the job's
   bucket folder under the same path.
2. In its `inference.yaml` uncomment `path: "model/GLOBAL_MODEL.pt"`.
3. Deploy and prompt with the trigger word: `"narbut_style. A robot in a garden"`.

The adapter is fused into the base weights, so speed and memory are the same
as the stock model. If you changed `LORA_ALPHA` so it no longer equals
`LORA_RANK`, set `lora_alpha` in the job's `init_args` to the same value.
