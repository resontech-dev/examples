# Wan2.2-TI2V-5B_video-style_lora — teach a video model a style, a character or a motion

LoRA fine-tune of [Wan2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers)
(Apache-2.0) on short clips and pictures with captions. One adapter serves
text-to-video and image-to-video. Only the adapter moves between the workers
and the server; the footage stays in each worker's shard.

Only the 5B model is supported. The 14B models of Wan2.2 are two transformers
that take turns, and this job does not train them.

## Hardware

One GPU per worker. Settings live in `scripts/model_def.py`; clip size and
length in `build_shards.py`.

| Card | Settings |
|---|---|
| 12 GB | `QUANT = "nf4"` |
| 16 GB | defaults: 832×480, 49 frames (2 s), rank 16, bf16 |
| 24 GB | `FRAMES = 81`, `LORA_RANK = 32` |
| 48 GB | `WIDTH, HEIGHT = 1280, 704`, the size the model was trained at |

These are sizing estimates, no GPU run has confirmed them. If 16 GB is not
enough, set `QUANT = "nf4"` or lower `FRAMES` to 33. The text encoder and the
VAE each run once and are freed before training, so only the transformer (10 GB
in bf16) stays on the card. Host RAM: 32 GB.

What was checked, on a CPU with a tiny random Wan model: the shard builder with
vertical, 60 fps, 30 fps and too short videos and a still image; two shards over
two rounds with averaging; that noise levels and first-frame conditioning match
the diffusers pipelines; that the loss falls when it trains on one clip; that
the inference job merges the adapter to the same output; two clients in the
NVFlare simulator. The real 5B weights, `nf4` and any GPU were not.

## Data

Start with still images: they need a fraction of the memory and time, and are
enough for a style or a character's looks. Motion needs clips.

- **Style or character**: 15–40 images, plus a few clips if you have them.
- **Motion or effect**: 10–30 clips of 2–4 seconds that all show it.

```
my_clips/
    pour.mp4   pour.txt     # "honeypour, honey pours over a wooden spoon, slow motion"
    mug.jpg    mug.txt      # a still image is a clip of one frame
```

Put a made-up trigger word in every caption and describe the rest of the scene:
what the caption leaves out is what the adapter learns. For images,
[`caption_images.py`](../FLUX.2-klein-4B_image-style_lora/caption_images.py) writes the captions and
[`collect_commons.py`](../FLUX.2-klein-4B_image-style_lora/collect_commons.py) collects
public-domain pictures. Your own phone footage works: videos are converted to
24 fps, cut and cropped for you, and vertical ones stay vertical.

Use only footage you have the rights to, and ask people before you train on
them. The demo set (`CLIPS_DIR = None`,
[`finetrainers/crush-smol`](https://huggingface.co/datasets/finetrainers/crush-smol))
was cut from YouTube videos and states no licence: private tests only.

## Run

```bash
pip install pillow imageio imageio-ffmpeg    # + huggingface_hub for the demo set
python build_shards.py
```

**On your own card**, without the platform:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 50 needs CUDA 12.8 builds
pip install -r requirements/requirements.txt
python ../run_local.py --rounds 1            # first: does it fit? The line at the end shows peak VRAM
python ../run_local.py --keep-rounds         # -> local_run/GLOBAL_MODEL.pt, round_1.pt ...
```

**On the platform**: upload the folder (`scripts/`, `configs/`, `requirements/`,
`shards/`) in the dashboard or submit it with the SDK. One shard per worker. The
result is `model_out/GLOBAL_MODEL.pt`.

Defaults: 5 rounds × 200 steps, batch 1, LR 1e-4. 30 % of the steps keep the
first frame, so that "animate this photo" learns too (`IMAGE_TO_VIDEO_SHARE`).

## Serve

1. Copy `GLOBAL_MODEL.pt` to
   `inference_jobs/predict/Wan2.2-TI2V-5B_videogen_min_16gb_vram/model/GLOBAL_MODEL.pt`.
2. In its `inference.yaml` uncomment `path: "model/GLOBAL_MODEL.pt"`.
3. Deploy and prompt with the trigger word.

The adapter is merged into the base weights: speed and memory do not change. If
you set `LORA_ALPHA` to something other than `LORA_RANK`, set `lora_alpha` in
the job's `init_args` to the same value.

## How to tell it worked

Generate the same prompts and seeds with and without the adapter and watch them
side by side, also one prompt without the trigger word: it should look like the
stock model. If the motion freezes or every video looks alike, use an earlier
round (`--keep-rounds`) or fewer steps.
