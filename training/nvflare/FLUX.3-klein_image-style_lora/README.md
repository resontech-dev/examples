# FLUX.3-klein_image-style_lora — a style, a character or a product for FLUX 3

LoRA fine-tune of [FLUX 3 Image [klein] Base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base)
(5.6B) on a handful of captioned images. Same idea and same shards as
[FLUX.2-klein-4B_image-style_lora](../FLUX.2-klein-4B_image-style_lora/README.md), on a newer and larger model.
**Start with FLUX.2-klein-4B_image-style_lora** unless you need FLUX 3: its weights are Apache-2.0
and not gated, and it is lighter.

The training step follows diffusers'
[`train_dreambooth_lora_flux3_klein.py`](https://github.com/huggingface/diffusers/blob/main/examples/dreambooth/train_dreambooth_lora_flux3_klein.py).

## Licence

The weights are under the FLUX Kommunity License, not Apache-2.0. As we read
version 1.0 (this is not legal advice, read it yourself):

- commercial use of the images is allowed only if your yearly revenue is below
  US$5 million;
- fine-tunes are allowed for non-commercial purposes and for the images of such
  a user, and the licence is personal: you cannot pass it on;
- giving end users access to the model does not count as non-commercial, and
  offering it to others as an API or on rented GPUs is not mentioned;
- commercial users must filter or review outputs, and tell people that images
  are AI-generated where the law requires it.

## Hardware

One GPU per worker. Settings live in `scripts/model_def.py`.

| Card | Settings |
|---|---|
| 16 GB | defaults: `QUANT = "nf4"`, 768 px, rank 16 |
| 24 GB | `QUANT = None` (bf16, 11 GB of weights), `RESOLUTION = 1024`, `LORA_RANK = 32` |

These are sizing estimates and have not been measured on a GPU. The Qwen3-VL
text encoder (9 GB) encodes the captions and is freed, the VAE encodes the
images and is freed, and only then the transformer is loaded. Host RAM: 32 GB.

What was checked, on a CPU with a tiny random FLUX 3 model: the text encoding is
the same, number for number, as in the diffusers pipeline; training over two
rounds; loading the adapter into the inference job; two clients in the NVFlare
simulator. The real weights are gated and were not run, and neither was `nf4`.

## Data

As in [FLUX.2-klein-4B_image-style_lora](../FLUX.2-klein-4B_image-style_lora/README.md#data): 15–40 images with
captions and a trigger word. `collect_commons.py` and `caption_images.py` from
that folder work here. One difference: FLUX 3 was trained on long captions, so
describe the whole scene in several sentences.

```bash
python ../FLUX.2-klein-4B_image-style_lora/collect_commons.py
python ../FLUX.2-klein-4B_image-style_lora/caption_images.py --trigger narbut_style --long
```

## Run

1. Accept the licence on the
   [model page](https://huggingface.co/black-forest-labs/flux-3-image-klein-base).
2. Create a read token at <https://huggingface.co/settings/tokens>.

```bash
pip install pillow
python build_shards.py                       # my_images/ -> shards/

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # RTX 50 needs CUDA 12.8 builds
pip install -r requirements/requirements.txt
hf auth login                                # paste the token
python ../run_local.py --keep-rounds         # -> local_run/GLOBAL_MODEL.pt
```

**On the platform** the worker needs the token too, as the environment variable
`HF_TOKEN`. The SDK (resontech 0.3.0) has no field for a secret in a training
job, so this works only on a worker where you can set the variable yourself.
Never write a token into the job folder.

Defaults: 5 rounds × 300 optimizer steps, LR 1e-4, rank 16, alpha 16, 5 %
caption dropout. `batch_size` is the number of images per step; they go through
one at a time, so a larger value costs time and not memory.

## Serve the LoRA

1. Copy `GLOBAL_MODEL.pt` to
   `inference_jobs/predict/FLUX.3-image-klein_imagegen_edit_min_16gb_vram/model/GLOBAL_MODEL.pt`.
2. In its `inference.yaml` uncomment `path: "model/GLOBAL_MODEL.pt"`.
3. Deploy, and prompt with the trigger word and a full description of the scene.

That job runs the distilled 16-step model. The adapter is trained on Base and
merged into the distilled weights; how well it carries over has not been tested.

## How to tell it worked

Generate the same prompts and seeds with and without the adapter, on subjects
that were not in the training set, and one prompt without the trigger word: that
one should look like the stock model.
