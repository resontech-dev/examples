# Qwen3-TTS-0.6B_voice_lora — a voice for English and nine other languages

LoRA fine-tune of [Qwen3-TTS 0.6B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base)
(Apache-2.0) on recordings of one or more speakers. Languages: Chinese,
English, Japanese, Korean, German, French, Russian, Portuguese, Spanish,
Italian. **No Ukrainian**: use [ZONOS3-Mini_voice_lora](../ZONOS3-Mini_voice_lora/README.md).

The loss is the one from Qwen's own
[fine-tuning script](https://github.com/QwenLM/Qwen3-TTS/tree/main/finetuning):
the first codebook plus 0.3 of the other fifteen. Only LoRA layers are trained
here, so the result is a 95 MB adapter instead of a full checkpoint, and it
carries one speaker embedding per voice.

## Consent

Clone a voice only with the speaker's permission. `build_shards.py` will not
write shards until `CONSENT` names the speakers and the agreement, the
statement is stored in every shard as `consent.json`, and training refuses to
start without it. That file is a record, not a legal check: keep the signed
agreement yourself.

## Hardware

One GPU per worker. Settings live in `scripts/model_def.py`.

| Card | Settings |
|---|---|
| 8 GB | 0.6B, `MAX_BATCH_SIZE = 2` |
| 16 GB | defaults: 0.6B, batch 4; or 1.7B with `MAX_BATCH_SIZE = 2` |
| 24 GB+ | 1.7B, `MAX_BATCH_SIZE = 8` |

These are sizing estimates, no GPU run has confirmed them. What was checked, on
a CPU with the real 0.6B weights: the training input is the same, number for
number, as the one `generate_voice_clone` builds; a wrong text raises the loss
from 2.4 to 4.2; training on 18 clips (2 minutes) of LJ Speech lowered the
held-out loss from 2.39 to 2.33 and every later round was dropped as worse, so
two minutes are too little; in `compare_voice.py` the trained voice came out closer to the real one than a
plain clone (0.994 against 0.990, the real recordings 0.996) with as few
character errors as the recordings (6.7 % and 7.2 %). The 1.7B
model was not run.

## Data

10–30 minutes of clean speech of one person, clips of 3–15 seconds, in the
language you will use. `record.py` and `split_long.py` from the ZONOS3 job work
here too:

```bash
cd ../ZONOS3-Mini_voice_lora
python record.py --prompts my_english_text.txt --out ../Qwen3-TTS-0.6B_voice_lora/recordings
```

Without recordings, set `RECORDINGS_DIR = None`: the job then uses
[`MikhailT/lj-speech`](https://huggingface.co/datasets/MikhailT/lj-speech), the
public-domain LJ Speech voice.

## Run

```bash
pip install soundfile scipy numpy            # + datasets for the demo voice
# edit build_shards.py: VOICE, LANGUAGE, CONSENT
python build_shards.py
```

**On your own card**, without the platform:

```bash
pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128   # the workers' torch, CUDA 12.8 build for RTX 50
pip install -r requirements/requirements.txt
python ../run_local.py                       # -> local_run/GLOBAL_MODEL.pt
```

Use a separate virtual environment: `qwen-tts` pins transformers 4.57.3, and
the ZONOS3 job needs a newer one. The library prints that SoX is missing; the
job works without it.

**On the platform** you need no GPU of your own: `record.py` and
`build_shards.py` run on any laptop. Upload the folder (`scripts/`, `configs/`,
`requirements/`, `shards/`) in the dashboard or submit it with the SDK. One
shard per worker; several voices → one site each. The worker downloads the
model, trains, and returns `model_out/GLOBAL_MODEL.pt`. The shard holds the
recordings themselves, so they reach the platform's storage and the worker that
runs the job.
Not booted on a worker yet.

Defaults: 5 rounds × 3 epochs, batch 4, LR 1e-4. Ten clips are held out. A round
that makes their loss worse is dropped and the learning rate is halved.

## How to tell it worked

```bash
pip install scipy
python compare_voice.py --adapter local_run/GLOBAL_MODEL.pt
```

It speaks the held-out sentences with a plain clone and with your adapter, puts
the real recordings next to them, and prints speaker similarity and character
errors. Listen to the WAV files in `compare_out/`: that decides.

## Serve

1. Copy `GLOBAL_MODEL.pt` to
   `inference_jobs/predict/Qwen3-TTS-0.6B_tts_clone_min_6gb_vram/model/GLOBAL_MODEL.pt`.
2. In its `inference.yaml` uncomment `path: "model/GLOBAL_MODEL.pt"`. For a
   voice trained on 1.7B, also change `model_id` and `revision`.
3. `python submit.py`, then `python predict.py --voice <VOICE> "Hello!"`.

Tell listeners that the voice is synthetic.
