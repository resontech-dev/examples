# HolosTTS: fast Ukrainian speech in a voice from one clip (predictor mode)

**Written 2026-12-21, not booted on the platform.**
[HolosTTS](https://huggingface.co/patriotyk/HolosTTS) (MIT) speaks Ukrainian only, at
24 kHz. It builds the whole sentence in one pass, so it is fast: the author measured
0.011 s of compute per second of speech on an RTX 3090, and 0.074 s on a desktop CPU.
Send a clip of a voice with every request; it cannot be trained here.

Which Ukrainian voice job to take:

| | Take it when |
|---|---|
| HolosTTS (this) | speed matters: live answers, long texts, small cards |
| [ZONOS3-Mini](../ZONOS3-Mini_tts_clone_min_10gb_vram/README.md) | you want a voice trained on your recordings, or other languages too |
| [Piper](../Piper-TTS_tts_cpu_min_0gb_vram/README.md) | there is no GPU and stock voices are enough |

Checked on a CPU with the real weights: cloning from one clip and two Ukrainian
texts. Whisper-small wrote the one it was given down word for word.

## Resources

| VRAM min→rec | CPU | RAM | Min free disk |
|---|---|---|---|
| 4 → 8 GB | 4 | 8 GB | ~15 GB (image, 0.7 GB of weights, Stanza tagger) |

Estimates: no GPU run yet.

## Request / response

JSON via `predict_json`.

| field | default | notes |
|---|---|---|
| `text` | required | Ukrainian, up to 5000 characters |
| `reference_audio_b64` | required unless presets are on | 5–30 s of clean speech: WAV, FLAC, OGG or MP3 |
| `reference_consent` | none | must be `true` with a clip: the speaker agreed |
| `speed` | 1.0 | 0.5–2.0, higher is faster |

Response: `audio_b64` (16-bit WAV), `sample_rate` 24000, `duration_s`, `phonemes`
(what was actually spoken), `elapsed_ms`.

- **Stress** is set automatically and is wrong sometimes. Put U+0301 after the
  vowel to set it yourself: `за́мок`.
- **Latin letters are refused**: write names and abbreviations in Cyrillic.
- **Numbers** are written out in the nominative case ("у 2026 році" comes out
  wrong). Write dates, prices and inflected numbers in words.

## Preset voices

The model has preset voices, off by default (`allow_preset_voices: false`): its
author writes that the speakers were not asked for permission. Do not use them for
anything public.

## Deploy & test

```bash
pip install -U "resontech>=0.2.1" python-dotenv   # Python 3.11+
cp .env.example .env
python submit.py
python predict.py --reference me.wav --consent "Привіт! Це перевірка голосу."
```

Or paste `scripts/holos_serve.py` + `inference.yaml` into
<https://beta.reson.tech/dashboard/inference/submit>.

## Before listing

1. Boot on a GPU; record peak VRAM and the time for a 10 s sentence.
2. Drop the "not booted" marker.

Clone a voice only with the speaker's permission, and tell listeners it is synthetic.
