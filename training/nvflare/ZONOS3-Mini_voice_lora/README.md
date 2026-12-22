# ZONOS3-Mini_voice_lora — your own voice, in Ukrainian and 42 other languages

LoRA fine-tune of [ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini)
(Apache-2.0, 886M parameters) on recordings of one or more speakers. The model
already clones a voice from one clip. This job teaches it how that person
speaks: pace, intonation, pauses, and it needs no clip at request time.

The result is a 12 MB adapter plus one speaker embedding per voice. Recordings
stay in each worker's shard.

Other languages and models: [Qwen3-TTS-0.6B_voice_lora](../Qwen3-TTS-0.6B_voice_lora/README.md)
(10 languages, no Ukrainian), [Orpheus-3B_voice_lora](../Orpheus-3B_voice_lora/README.md) (Orpheus, English).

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
| 8 GB | `MAX_BATCH_SIZE = 4`, `MAX_AUDIO_S = 12` |
| 16 GB | defaults: rank 32, batch 8, clips up to 15 s |
| 24 GB+ | `MAX_BATCH_SIZE = 16`, `LORA_RANK = 64` for several hours of speech |

These are sizing estimates, no GPU run has confirmed them. What was checked, on
a CPU with the real weights: the input layout (a wrong text or shuffled audio
raises the loss as it should), three rounds on 20 clips, one minute of speech (held-out loss 6.11 →
5.64, the round that got worse was dropped), loading the adapter into the
inference job, and speech from it: Whisper-small made 5.4 % character errors on
it, against 5.2 % on the real recordings. With only 20 clips the trained voice
was as similar to the speaker as a plain clone (0.67 for both), so 20 clips are
too few. Averaging of several voices was checked with `run_local.py` and, with a
stand-in for the model, in the NVFlare simulator: every site's voice survives.

## Data

10–30 minutes of clean speech of one person, in clips of 3–15 seconds. One
microphone, one quiet room, one distance, no music. Not a Bluetooth headset
microphone: it records at 16–24 kHz and drops out; listen on the headphones, speak
into the built-in or a USB microphone. Read the way you want the
voice to sound: the model copies the mood and the room too.

**Record it.** `record.py` shows a sentence, records it, checks level and noise,
and goes on. `prompts_uk.txt` has 147 Ukrainian sentences, about 10 minutes of
speech; plan about 40 minutes for reading and retakes. Stop any time, the next
start continues where you left off.

```bash
pip install sounddevice soundfile numpy      # Linux also: sudo apt install libportaudio2
python record.py
python record.py --prompts prompts_uk_more.txt  # 197 more sentences, about 16 more minutes
python record.py --prompts my_text.txt       # your own text, one sentence per line
```

**Or cut what you have**: a podcast track, a lecture, voice memos.

```bash
python split_long.py talk.wav --language uk  # cuts at pauses, transcribes with Whisper
```

Then read `recordings/metadata.csv` and fix the text: the model learns exactly
what the transcript says.

**Or try the job first** with `RECORDINGS_DIR = None`: it downloads
[`speech-uk/opentts-lada`](https://huggingface.co/datasets/speech-uk/opentts-lada),
one Ukrainian speaker, Apache-2.0.

## Run

```bash
pip install soundfile scipy numpy            # + datasets for the demo voice
# edit build_shards.py: VOICE, CONSENT
python build_shards.py
```

**On your own card**, without the platform:

```bash
pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128   # the workers' torch, CUDA 12.8 build for RTX 50
pip install -r requirements/requirements.txt
python ../run_local.py                       # -> local_run/GLOBAL_MODEL.pt
```

**On the platform** you need no GPU of your own: `record.py` and
`build_shards.py` run on any laptop. Upload the folder (`scripts/`, `configs/`,
`requirements/`, `shards/`) in the dashboard or submit it with the SDK. One
shard per worker; several voices → one site each. The worker downloads the
model, trains, and returns `model_out/GLOBAL_MODEL.pt`. The shard holds the
recordings themselves, so they reach the platform's storage and the worker that
runs the job.
Not booted on a worker yet; the worker must reach github.com for the pinned
transformers (see below).

Defaults: 5 rounds × 3 epochs, batch 8, LR 1e-4. Ten clips are held out. A round
that makes their loss worse is dropped and the learning rate is halved, so extra
rounds cannot spoil the voice.

First run downloads 7 GB: the model (1.8 GB) and the ZAC-1 codec (5.3 GB). The
codec is only needed to encode the recordings and is freed before training.

`transformers` is pinned to a commit because ZONOS3-Mini was added on
2026-12-18, after release 5.27.1. Optional: `pip install flash-linear-attention
causal-conv1d` replaces the slow reference kernels the model falls back to. Not
tried here.

## How to tell it worked

```bash
pip install scipy zyphra-textnorm num2words
python compare_voice.py --adapter local_run/GLOBAL_MODEL.pt
```

It speaks the held-out sentences with a plain clone and with your adapter, puts
the real recordings next to them, and prints speaker similarity and character
errors. The WAV files are in `compare_out/`. Listen to them: that decides. If
`trained` is no closer than `clone`, record more before you change settings.

## Serve

1. Copy `GLOBAL_MODEL.pt` to
   `inference_jobs/predict/ZONOS3-Mini_tts_clone_min_10gb_vram/model/GLOBAL_MODEL.pt`.
2. In its `inference.yaml` uncomment `path: "model/GLOBAL_MODEL.pt"`.
3. `python submit.py`, then `python predict.py --voice <VOICE> "Привіт!"`.

The voice names travel inside the file. Tell listeners that the voice is
synthetic.
