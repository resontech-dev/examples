# ZONOS3-Mini: Ukrainian and 42 other languages, stock, cloned or your own voice (predictor mode)

**Written 2026-12-21, not booted on the platform.**
[ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) is an Apache-2.0 text-to-speech
model with 44.1 kHz output. Three ways to pick the voice:

- **a trained voice**: a LoRA from
  [ZONOS3-Mini_voice_lora](../../../training/nvflare/ZONOS3-Mini_voice_lora/README.md), asked for by name;
- **a cloned voice**: a 10–30 s clip in the request, with the speaker's consent;
- **a stock voice**: listed by `health()`.

Checked on a CPU with the real weights: cloning, loading a trained adapter and
Ukrainian speech. Whisper-small made 7.5 % character errors on the cloned voice and
5.4 % on the trained one, against 5.2 % on real recordings of the same sentences.

## Resources

| VRAM min→rec | CPU | RAM | Min free disk |
|---|---|---|---|
| 10 → 16 GB | 4 | 12 GB | ~25 GB (image, 1.8 GB model, 5.3 GB codec) |

Estimates: no GPU run yet. Most of the memory is the ZAC-1 codec, which turns
tokens into sound.

## Request / response

JSON via `predict_json`; only `text` is required.

| field | default | notes |
|---|---|---|
| `text` | required | up to 4000 characters, cut into sentences for you |
| `language` | `uk` | language code |
| `voice` | trained voice, else the model's choice | a trained or a stock name |
| `reference_audio_b64` | none | clone this clip instead: WAV, FLAC, OGG or MP3, up to 60 s |
| `reference_consent` | none | must be `true` with a clip: the speaker agreed |
| `guidance_scale` | 1.5 | holds the voice more firmly; 1 = off, half the compute |
| `speaking_rate`, `loudness`, `temperature`, `seed` | model defaults | see the header of `scripts/zonos3_serve.py` |

Response: `audio_b64` (16-bit WAV), `sample_rate` 44100, `duration_s`, `voice`,
`language`, `seed`, `elapsed_ms`.

- Numbers in Ukrainian are written out in the nominative case ("у 2026 році"
  comes out wrong). Write dates, prices and inflected numbers in words.
- One request is cut off after 300 s. Send long texts in parts.

## Deploy & test

```bash
pip install -U "resontech>=0.2.1" python-dotenv   # Python 3.11+
cp .env.example .env
python submit.py
python predict.py "Привіт! Це перевірка голосу."
python predict.py --reference me.wav --consent "Цей голос скопійовано з одного кліпу."
python predict.py --voice myvoice "Це мій голос."          # with a trained adapter
```

Or paste `scripts/zonos3_serve.py` + `inference.yaml` into
<https://beta.reson.tech/dashboard/inference/submit>.

**Your own voice:** put `GLOBAL_MODEL.pt` into `model/`, uncomment `path` in
`inference.yaml`, submit. The voice names travel inside the file.

## Before listing

1. Boot on a 16 GB card; record peak VRAM and seconds of compute per second of speech.
2. Check that the pinned transformers commit installs with the platform's
   `numpy<2`; replace it with 5.28 once that is released.
3. Drop the "not booted" marker.

Clone a voice only with the speaker's permission, and tell listeners it is synthetic.
