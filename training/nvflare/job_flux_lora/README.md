# job_flux_lora — teach FLUX.2 a style, a character or a product

LoRA fine-tune of [FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
(Apache-2.0) on a handful of captioned images. A base image model has never
seen your mascot, your product or your house style; after this job it draws
them on request. Only the adapter moves between the workers and the server;
the images stay in each worker's shard.

The training step follows diffusers'
[`train_dreambooth_lora_flux2_klein.py`](https://github.com/huggingface/diffusers/blob/v0.43.0/examples/dreambooth/train_dreambooth_lora_flux2_klein.py).

## Hardware

One GPU per worker. Settings live in `scripts/model_def.py`.

| Card | Settings |
|---|---|
| 16 GB | defaults: 768 px, rank 16, batch 1 |
| 24 GB | `RESOLUTION = 1024`, `LORA_RANK = 32`, `MAX_BATCH_SIZE = 2` |
| 48 GB+ | `BASE_MODEL = "black-forest-labs/FLUX.2-klein-9B"`, 1024 px, rank 32–64 |

These are sizing estimates and have not been measured on a GPU. The 16 GB
plan rests on never holding two big models at once: the Qwen3 text encoder
(about 8 GB in bf16) encodes the captions and is freed, the VAE encodes the
images and is freed, and then only the 4B transformer (about 8 GB) stays for
training with gradient checkpointing. Host RAM: 24 GB or more.

What was checked, on CPU: the training step, weight exchange between rounds
and the serving-side merge with a tiny random FLUX.2 transformer; the shard
builder and image encoding with the real FLUX.2 VAE. The text-encoder call
and a full-size run were not.

## Federated use

Several sites, one shard each: every studio or brand trains on its own
images and the server averages the adapters each round. Give every site its
own trigger word and the merged adapter knows all of them. With one site,
use one shard; more workers do not improve a single small image set.

## Data

15–40 images for one character or product, 50–200 for a style. Vary pose,
background and lighting; keep the subject the only constant. Put a rare
trigger word in every caption and use it in prompts later.

```
my_images/
    001.jpg   001.txt      # "sks_mascot standing on a beach"
    002.png                # no .txt -> DEFAULT_CAPTION
```

Use only images you have the rights to, and get permission before training
on a real person's likeness.

## Run

```bash
pip install pillow datasets
# edit build_shards.py: IMAGES_DIR, DEFAULT_CAPTION, NUM_SHARDS
python build_shards.py
```

With the defaults you get `Norod78/Yarn-art-style`, 18 captioned images in
one style (the dataset card states no license: demo use). Then upload the
folder (`scripts/`, `configs/`, `requirements/`, `shards/`) in the dashboard
or submit it with the SDK.

Defaults: 5 rounds × 200 optimizer steps per worker, LR 1e-4, rank 16,
alpha 16, 5 % caption dropout. 1,000 steps is a common budget for one
subject; lower `STEPS_PER_ROUND` if the results look over-baked.

## Serve the LoRA

The result is `model_out/GLOBAL_MODEL.pt`. The FLUX.2 klein inference job
merges it at start-up:

1. Copy `GLOBAL_MODEL.pt` into the bucket folder of
   `inference_jobs/predict/FLUX.2-klein-4B_imagegen_edit_min_16gb_vram` as
   `model/GLOBAL_MODEL.pt`.
2. In its `inference.yaml` uncomment `path: "model/GLOBAL_MODEL.pt"`.
3. Deploy and prompt with the trigger word: `"a robot, yarn art style"`.

The adapter is fused into the base weights, so speed and memory are the same
as the stock model. If you changed `LORA_ALPHA` so it no longer equals
`LORA_RANK`, set `lora_alpha` in the job's `init_args` to the same value.

## How to tell it worked

Generate the same prompts and seeds with and without the adapter and look.
For a number, use an image-embedding similarity (CLIP or DINOv2) between
generated and held-out training images, and check a few prompts without the
trigger word to see that the model did not forget everything else.
