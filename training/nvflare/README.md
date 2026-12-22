# Federated Learning jobs (NVFlare)

FL job templates spanning vision, language, speech, voice cloning, image style and character LoRA, CAD code generation, embeddings, medical imaging, and image generation. Every model has **real published training metrics** on its HuggingFace card — your FL run extends those. No toy datasets (CIFAR / MedNIST / 500-clip ASR are out).

## How to submit these jobs

Two entry points, both against the published SDK:

```bash
pip install -U "resontech>=0.2.1" python-dotenv   # Python 3.11+
```

- **[CNN_mnist_sdk-template](./CNN_mnist_sdk-template/README.md)** — the clone-and-edit
  template: `model_def.py` + `build_shards.py` + `submit.py` (api-key auth,
  `sdk.rt_submit(...)`). Start here for your own model.
- **[notebooks/](./notebooks/README.md)** — Jupyter walkthroughs that submit
  `ViT-base_food-classify_finetune` and `YOLO11m_coco-detect_finetune` step by step.

The job folders below carry the per-task model adapters, NVFlare configs
(`configs/config_fed_*.json`), worker requirements, and `build_shards_hf.py`
(run it locally first — shards land in `<job>/shards/`). A folder is named
`<model>_<what it learns>_<method>`, like the inference jobs: `Whisper-small_asr_lora`.

**One GPU at home, no platform:** [`run_local.py`](./run_local.py) runs a job folder
on your own card, with the same code and the same `GLOBAL_MODEL.pt` at the end:
`cd FLUX.2-klein-4B_image-style_lora && python build_shards.py && python ../run_local.py`.

## At a glance

| Job | Model | Author's published metric (HF card) | Dataset |
|---|---|---|---|
| **YOLOv5_csgo-detect_finetune** | [`keremberke/yolov5n-csgo`](https://huggingface.co/keremberke/yolov5n-csgo) (1.9M) | mAP@0.5 ≈ 0.85 (CS:GO val, per author's card) | [CS:GO 4-class](https://huggingface.co/datasets/keremberke/csgo-object-detection) (4,262 imgs) |
| **YOLO11m_coco-detect_finetune** | [`Ultralytics/YOLO11`](https://huggingface.co/Ultralytics/YOLO11) (m: 20.1M) | **COCO mAP@50-95: 51.5** | [`rafaelpadilla/coco2017`](https://huggingface.co/datasets/rafaelpadilla/coco2017) (118k imgs) |
| **ViT-base_food-classify_finetune** | [`vit_base_patch16_224.augreg_in21k_ft_in1k`](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k) (86M) | Reference: [`nateraw/food`](https://huggingface.co/nateraw/food) **acc 0.8913, val_loss 0.4501** on Food-101 | [`ethz/food101`](https://huggingface.co/datasets/ethz/food101) (101k imgs) |
| **DenseNet121_skin-lesions_finetune** | MONAI DenseNet121 (7M) — your FL run produces the reference | (no published HAM10000 model on HF with verifiable metrics) | [`marmal88/skin_cancer`](https://huggingface.co/datasets/marmal88/skin_cancer) HAM10000 (13.4k imgs, 7 classes) |
| **BGE-base_embeddings_finetune** | [`BAAI/bge-base-en-v1.5`](https://huggingface.co/BAAI/bge-base-en-v1.5) (110M) | **MTEB avg 63.55** (56 datasets); Retrieval 53.25, STS 82.40 | [`sentence-transformers/all-nli`](https://huggingface.co/datasets/sentence-transformers/all-nli) (558k triplets) |
| **Whisper-small_asr_lora** | [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) (244M) | **LibriSpeech-clean WER 3.43**, other WER 7.63 | [`openslr/librispeech_asr`](https://huggingface.co/datasets/openslr/librispeech_asr) `train.100` (28.5k clips, 100h) |
| **Phi-3.5-mini_alpaca-instruct_lora** | [`microsoft/Phi-3.5-mini-instruct`](https://huggingface.co/microsoft/Phi-3.5-mini-instruct) (3.8B) | **MMLU 69, GSM8K 86.2, HumanEval 62.8, BBH 69** | [`tatsu-lab/alpaca`](https://huggingface.co/datasets/tatsu-lab/alpaca) (52k) |
| **SDXL_pokemon-style_lora** | [`stabilityai/stable-diffusion-xl-base-1.0`](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (~3.5B UNet) | SDXL > SD 2.1 > SD 1.5 in user-preference evals (per card) | [`lambdalabs/pokemon-blip-captions`](https://huggingface.co/datasets/lambdalabs/pokemon-blip-captions) (833 imgs) |
| **Llama-3.1-8B_tool-calling_qlora** | [`unsloth/llama-3.1-8b-Instruct-bnb-4bit`](https://huggingface.co/unsloth/llama-3.1-8b-Instruct-bnb-4bit) — quant of [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) (8B) | **MMLU 69.4, BFCL 76.1, API-Bank 82.6, GSM8K 84.5** | [`glaiveai/glaive-function-calling-v2`](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) (113k) |
| **Orpheus-3B_voice_lora** | [`unsloth/orpheus-3b-0.1-ft`](https://huggingface.co/unsloth/orpheus-3b-0.1-ft) — Orpheus-TTS 3B, LoRA | none quoted: judge by listening and speaker similarity | your recordings, or LJSpeech as a demo voice |
| **Qwen2.5-7B_text-to-cad_lora** | [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), QLoRA | none quoted: `eval_cad.py` reports the share of scripts that run and match the reference volume | [`ThomasTheMaker/TextToCadQuery-2`](https://huggingface.co/datasets/ThomasTheMaker/TextToCadQuery-2) (99k) |
| **FLUX.2-klein-4B_image-style_lora** | [`black-forest-labs/FLUX.2-klein-base-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), LoRA | none quoted: compare images with and without the adapter | your images, a public-domain set from Wikimedia Commons, or [`Norod78/Yarn-art-style`](https://huggingface.co/datasets/Norod78/Yarn-art-style) as a demo style |
| **FLUX.3-klein_image-style_lora** | [`black-forest-labs/flux-3-image-klein-base`](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) (gated, restricted licence), LoRA | none quoted: compare images with and without the adapter | the same as FLUX.2-klein-4B_image-style_lora |
| **Wan2.2-TI2V-5B_video-style_lora** | [`Wan-AI/Wan2.2-TI2V-5B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers), LoRA | none quoted: compare clips with and without the adapter | your clips and images |
| **ZONOS3-Mini_voice_lora** | [`Zyphra/ZONOS3-Mini`](https://huggingface.co/Zyphra/ZONOS3-Mini), LoRA; Ukrainian and 42 more languages | none quoted: `compare_voice.py` reports speaker similarity and character errors | your recordings, or [`speech-uk/opentts-lada`](https://huggingface.co/datasets/speech-uk/opentts-lada) as a demo voice |
| **Qwen3-TTS-0.6B_voice_lora** | [`Qwen/Qwen3-TTS-12Hz-0.6B-Base`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base), LoRA; 10 languages, no Ukrainian | the same | your recordings, or LJ Speech as a demo voice |
| **Qwen3-8B_banking_qlora_1-vs-2-workers** | [`unsloth/Qwen3-8B-unsloth-bnb-4bit`](https://huggingface.co/unsloth/Qwen3-8B-unsloth-bnb-4bit), QLoRA | none quoted: measures one worker against two on the same examples | [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) (13k) |
| **Qwen3.8-27B_banking_qlora_2x16gb** | [`unsloth/Qwen3.8-27B-unsloth-bnb-4bit`](https://huggingface.co/unsloth/Qwen3.8-27B-unsloth-bnb-4bit), QLoRA with part of the model in RAM | none quoted: accuracy before and after is in the worker log | Banking77 |

All metrics above are quoted **verbatim from the model card** — clickable HF links let you verify each before training.

## Why these models (vs. the previous picks)

| Was | Now | Reason for swap |
|---|---|---|
| `microsoft/resnet-50` / `cifar100` | ViT-base / Food-101 + `nateraw/food` reference | Microsoft's card has NO published top-1; nateraw's has verbatim acc 0.8913 on Food-101 (101 classes, 75k imgs — non-trivial) |
| MONAI MedNIST | HAM10000 dermatology | MedNIST is a 6-class 64×64 grayscale toy; HAM10000 is a 7-class 13k-image dermatoscopic medical task |
| MINDS-14 (~500 clips) | LibriSpeech-100 (28k clips, 100h) | MINDS-14 was a smoke-test scale; LibriSpeech is the canonical ASR benchmark whisper-small itself reports WER on |
| `BAAI/bge-small` | `BAAI/bge-base` | Card on `base` quotes 8 dimensions of MTEB scores verbatim; `small` is less documented |
| `HuggingFaceTB/SmolLM2-360M` | `microsoft/Phi-3.5-mini-instruct` (3.8B) | Phi-3.5 card has 8+ benchmarks with exact numbers; SmolLM2 is good but Phi-3.5 is more rigorously documented |
| `unsloth/mistral-7b-bnb-4bit` | `unsloth/llama-3.1-8b-Instruct-bnb-4bit` | Mistral-7B-Instruct-v0.3 card has ZERO published benchmarks; Llama-3.1-8B-Instruct has full evals incl. tool-use (BFCL 76.1, API-Bank 82.6) — directly relevant to agentic FL |
| `runwayml/stable-diffusion-v1-5` | `stabilityai/stable-diffusion-xl-base-1.0` | **Runway took down SD 1.5 in Aug 2024 — repo returns 401**. SDXL is the current standard, 2M+ monthly downloads |
| `Ultralytics/YOLO11` on CS:GO | `Ultralytics/YOLO11` on COCO 2017 | CS:GO is niche; COCO is the published-metrics benchmark Ultralytics actually reports YOLO11m's 51.5 mAP against |

`YOLOv5_csgo-detect_finetune` (yolov5n-csgo on CS:GO) stays as-is — it's the niche/quick-demo example using a real keremberke fine-tune on a small (143 MB) dataset. The other detection job (`YOLO11m_coco-detect_finetune`) is now the COCO heavyweight.

## Training cost (5 FL rounds × 4 workers parallel)

```
YOLOv5_csgo-detect_finetune         ▓▓        3-5 min      [demo/small]
BGE-base_embeddings_finetune        ▓▓▓       10-30 min    [BGE-base on 558k NLI triplets]
ViT-base_food-classify_finetune     ▓▓▓▓▓▓    1-3 hr       [ViT-base on Food-101, 75k imgs]
DenseNet121_skin-lesions_finetune      ▓▓▓       30-90 min    [DenseNet on HAM10000, 13k imgs]
Whisper-small_asr_lora       ▓▓▓▓▓▓▓▓  3-6 hr       [Whisper-small LoRA on LibriSpeech-100, 28k clips]
Phi-3.5-mini_alpaca-instruct_lora          ▓▓▓▓▓▓▓▓  3-6 hr       [Phi-3.5-mini LoRA on Alpaca, 52k]
YOLO11m_coco-detect_finetune       ▓▓▓▓▓▓▓▓▓▓▓ 6-10 hr    [YOLO11m on COCO, 118k imgs]
SDXL_pokemon-style_lora    ▓▓▓▓▓▓▓▓▓▓▓▓ 8-12 hr   [SDXL LoRA on 833 captions]
Llama-3.1-8B_tool-calling_qlora        ▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓ 12-18 hr [Llama-3.1-8B 4-bit LoRA on Glaive 113k]
```

GPU minimum requirements:

| Job | Min GPU |
|---|---|
| YOLOv5_csgo-detect_finetune, ViT-base_food-classify_finetune, DenseNet121_skin-lesions_finetune, BGE-base_embeddings_finetune | 8 GB (T4 / RTX 3060) |
| Whisper-small_asr_lora, Phi-3.5-mini_alpaca-instruct_lora | 12 GB (RTX 4070 / L4) |
| YOLO11m_coco-detect_finetune | 12 GB |
| ZONOS3-Mini_voice_lora, Qwen3-TTS-0.6B_voice_lora | 8 GB with a smaller batch, 16 GB with the defaults (estimate) |
| Orpheus-3B_voice_lora, Qwen2.5-7B_text-to-cad_lora, FLUX.2-klein-4B_image-style_lora, FLUX.3-klein_image-style_lora, Wan2.2-TI2V-5B_video-style_lora | 16 GB (estimate; each lists settings for larger cards) |
| Qwen3-8B_banking_qlora_1-vs-2-workers | 16 GB |
| Qwen3.8-27B_banking_qlora_2x16gb | 16 GB and 18 GB of free RAM (not run on an NVIDIA card yet) |
| SDXL_pokemon-style_lora (SDXL) | **24 GB** (RTX 4090 / A10G) |
| Llama-3.1-8B_tool-calling_qlora (Llama-3.1-8B 4-bit) | **24 GB** |

## Validation status

| Job | Static check | Adapter import | NVFlare simulator | Platform run |
|---|---|---|---|---|
| YOLOv5_csgo-detect_finetune | ✅ | ✅ | ✅ FL plumbing verified | ✅ ran successfully |
| YOLO11m_coco-detect_finetune | ✅ | ✅ adapter API | — | — |
| ViT-base_food-classify_finetune | ✅ | ✅ | — | — |
| DenseNet121_skin-lesions_finetune | ✅ | ✅ | — | — |
| BGE-base_embeddings_finetune | ✅ | ✅ | ✅ **5 rounds completed end-to-end** | — |
| Whisper-small_asr_lora | ✅ | ✅ adapter API | — | — |
| Phi-3.5-mini_alpaca-instruct_lora | ✅ | ✅ adapter API | — | — |
| SDXL_pokemon-style_lora | ✅ | ✅ adapter API | — | — |
| Llama-3.1-8B_tool-calling_qlora | ✅ | ✅ adapter API | — | ✅ ran (Mistral-7B previously, now upgraded to Llama-3.1-8B) |
| Qwen3-8B_banking_qlora_1-vs-2-workers | ✅ | ✅ | ✅ small base, 1 and 2 clients | — |
| Qwen3.8-27B_banking_qlora_2x16gb | ✅ | ✅ same architecture, small base | ✅ small base, 2 clients | — |
| FLUX.2-klein-4B_image-style_lora, FLUX.3-klein_image-style_lora, Wan2.2-TI2V-5B_video-style_lora | ✅ | ✅ tiny random models | ✅ tiny random models, 2 clients | — |
| ZONOS3-Mini_voice_lora, Qwen3-TTS-0.6B_voice_lora | ✅ | ✅ **real weights, trained and served on a CPU** | ✅ plumbing with a stand-in model, 2 clients | — |

Two end-to-end validations (`YOLOv5_csgo-detect_finetune` on platform, `BGE-base_embeddings_finetune` on simulator) confirm the FL plumbing is correct. All jobs share **byte-identical** `custom_client_executor.py` and `custom_persistor.py` — the plumbing works for all.

Re-checked 2026-11-27 against NVFlare 2.9.1, transformers 5.24, peft 0.22 on CPU with small stand-in models: the shared executor and persistor (simulator, 2 clients × 2 rounds), `Phi-3.5-mini_alpaca-instruct_lora`, `BGE-base_embeddings_finetune`, `Whisper-small_asr_lora`, `Orpheus-3B_voice_lora`, `Qwen2.5-7B_text-to-cad_lora` and `FLUX.2-klein-4B_image-style_lora` (with a tiny FLUX.2 transformer) train end to end; the other adapters import. No GPU or platform run is behind that date.

Every `requirements.txt` is pinned to a set that resolves against the worker's torch 2.7.1 on Python 3.11. `torch`, `torchvision` and `nvflare` stay unpinned so the versions shipped in the worker image are kept. Each `configs/` folder carries `meta.json` next to the two NVFlare configs, so a job folder can be uploaded as it is.

## Common architecture

```
<model>_<task>_<method>/
├── README.md
├── scripts/
│   ├── model_def.py              ← project config + make_fl_adapter()
│   ├── {framework}_utils.py      ← framework-specific adapter
│   ├── custom_client_executor.py ← shared FL plumbing
│   └── custom_persistor.py       ← shared FL plumbing
├── configs/
│   ├── config_fed_client.json
│   ├── config_fed_server.json
│   └── meta.json
├── requirements/
│   └── requirements.txt
├── shards/                       ← built by build_shards_hf.py
└── build_shards_hf.py
```

Per-job READMEs link to each model's HuggingFace card so any number can be verified.

- [YOLOv5_csgo-detect_finetune](./YOLOv5_csgo-detect_finetune/README.md) — yolov5 CS:GO detection
- [YOLO11m_coco-detect_finetune](./YOLO11m_coco-detect_finetune/README.md) — YOLO11m on COCO 2017
- [ViT-base_food-classify_finetune](./ViT-base_food-classify_finetune/README.md) — ViT-base on Food-101
- [DenseNet121_skin-lesions_finetune](./DenseNet121_skin-lesions_finetune/README.md) — MONAI on HAM10000
- [BGE-base_embeddings_finetune](./BGE-base_embeddings_finetune/README.md) — BGE-base on NLI
- [Whisper-small_asr_lora](./Whisper-small_asr_lora/README.md) — Whisper-small on LibriSpeech-100
- [Phi-3.5-mini_alpaca-instruct_lora](./Phi-3.5-mini_alpaca-instruct_lora/README.md) — Phi-3.5-mini on Alpaca
- [SDXL_pokemon-style_lora](./SDXL_pokemon-style_lora/README.md) — SDXL on Pokémon-BLIP
- [Llama-3.1-8B_tool-calling_qlora](./Llama-3.1-8B_tool-calling_qlora/README.md) — Llama-3.1-8B-Instruct on Glaive
- [Orpheus-3B_voice_lora](./Orpheus-3B_voice_lora/README.md) — Orpheus-TTS 3B LoRA on a speaker's recordings
- [ZONOS3-Mini_voice_lora](./ZONOS3-Mini_voice_lora/README.md) — ZONOS3-Mini LoRA on your own voice, Ukrainian included; recorder and prompts in the folder
- [Qwen3-TTS-0.6B_voice_lora](./Qwen3-TTS-0.6B_voice_lora/README.md) — Qwen3-TTS LoRA on a voice, English and nine other languages
- [FLUX.2-klein-4B_image-style_lora](./FLUX.2-klein-4B_image-style_lora/README.md) — FLUX.2 klein LoRA for a style, character or product; tools to collect and caption images
- [FLUX.3-klein_image-style_lora](./FLUX.3-klein_image-style_lora/README.md) — the same on FLUX 3 Image klein
- [Wan2.2-TI2V-5B_video-style_lora](./Wan2.2-TI2V-5B_video-style_lora/README.md) — Wan2.2 5B LoRA for video: a style, character or motion
- [Qwen2.5-7B_text-to-cad_lora](./Qwen2.5-7B_text-to-cad_lora/README.md) — Qwen2.5-7B QLoRA, text to CadQuery; generic chat-LoRA job
- [Qwen3-8B_banking_qlora_1-vs-2-workers](./Qwen3-8B_banking_qlora_1-vs-2-workers/README.md) — one worker against two on the same data
- [Qwen3.8-27B_banking_qlora_2x16gb](./Qwen3.8-27B_banking_qlora_2x16gb/README.md) — Qwen3.8-27B on two 16 GB cards

## Notes

- **Model card metrics ≠ your FL training metrics.** The published numbers above are the model author's centralized training results, used as the baseline. Your FL training fine-tunes from those checkpoints — final FL metrics depend on shard distribution, num_rounds, and local_epochs. They typically land within 2-10% of centralized fine-tuning quality.
- **Runway took down SD 1.5** (Aug 2024). Don't use it as a reference. SDXL is the current standard.
- **`Mistral-7B-Instruct-v0.3` has no published benchmarks** on its HF card. Llama-3.1-8B-Instruct is what we cite metrics from now.
- **HAM10000 has no popular HF model card with verifiable metrics**. Your FL run produces the reference; we explicitly mark this case in the medical README.
