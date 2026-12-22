# SDK notebooks

One notebook per job that submits the **same FL run** through the
[ResonTech SDK](https://pypi.org/project/resontech/) instead of the platform's
prepared workspace files (`../<job>/{configs,scripts,requirements}/`).

Each notebook mirrors the job folder of the same name:
- Same model + pretrained weights
- Same hyperparameters (lr / batch / local_epochs / num_rounds)
- Same dataset shards (point `shards_dir` at `../<job>/shards`)
- Same training loop (translated into the SDK's
  `fl_train(model, env, out_dir, logger)` contract)

| Notebook | Job | Recipe source |
|---|---|---|
| `YOLOv5_csgo-detect_finetune.ipynb` | YOLOv5n CS:GO | `keremberke/yolov5n-csgo` |
| `YOLO11m_coco-detect_finetune.ipynb` | YOLO11m COCO | `Ultralytics/YOLO11` |
| `ViT-base_food-classify_finetune.ipynb` | ViT-base Food-101 | `nateraw/food` |
| `DenseNet121_skin-lesions_finetune.ipynb` | DenseNet121 HAM10000 | MONAI |
| `BGE-base_embeddings_finetune.ipynb` | BGE-base NLI | `BAAI/bge-base-en-v1.5` |
| `Whisper-small_asr_lora.ipynb` | Whisper-small LoRA LibriSpeech | `openai/whisper-small` + PEFT |
| `Phi-3.5-mini_alpaca-instruct_lora.ipynb` | Phi-3.5-mini LoRA Alpaca | `microsoft/Phi-3.5-mini-instruct` |
| `Llama-3.1-8B_tool-calling_qlora.ipynb` | Llama-3.1-8B Unsloth Glaive | `unsloth/llama-3.1-8b-Instruct-bnb-4bit` |
| `SDXL_pokemon-style_lora.ipynb` | SDXL LoRA Pokémon | `stabilityai/stable-diffusion-xl-base-1.0` |
| `ResNet-50_imagenet_from-scratch.ipynb` | ResNet-50 ImageNet (timm A2, from scratch) | `arXiv 2110.00476` |
| `Pythia-1B_pretrain_from-scratch.ipynb` | Pythia-1B Pile (from scratch) | EleutherAI Pythia |

## How to run

1. Install the SDK:
   ```bash
   pip install -U "resontech>=0.2.1" python-dotenv   # Python 3.11+
   ```
2. Mint a platform api key (dashboard → /profile → Developer) and provision
   an S3 bucket (Profile → Storage), then:
   ```bash
   cp .env.example .env   # fill in RESON_API_KEY, RESON_S3_KEY, RESON_S3_SECRET
   ```
3. Build shards for the matching job (only needed once per job):
   ```bash
   python ../<job>/build_shards_hf.py
   ```
4. Open the notebook and run all cells.

## Regenerating

The notebooks are produced by `_gen.py` — edit per-job specs there and rerun:

```bash
python _gen.py
```
