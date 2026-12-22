# Qwen3-TTS 0.6B: voice cloning in 10 languages (predictor mode)

**Written 2026-12-21, not booted on the platform.**
[Qwen3-TTS Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base) (Apache-2.0)
speaks Chinese, English, Japanese, Korean, German, French, Russian, Portuguese,
Spanish and Italian in a voice you give it. **No Ukrainian**: use
[`../ZONOS3-Mini_tts_clone_min_10gb_vram`](../ZONOS3-Mini_tts_clone_min_10gb_vram/README.md).

- **a cloned voice**: a clip in the request, closer still with its transcript;
- **a trained voice**: a LoRA from
  [Qwen3-TTS-0.6B_voice_lora](../../../training/nvflare/Qwen3-TTS-0.6B_voice_lora/README.md), asked for by name.

The Base model has no stock voices, so without a trained adapter every request
needs a clip.

Checked on a CPU with the real weights: both ways of cloning, a trained adapter,
and six English sentences that Whisper-small wrote down with one missing word.

## Resources

| VRAM min→rec | CPU | RAM | Min free disk |
|---|---|---|---|
| 6 → 8 GB | 4 | 8 GB | ~20 GB (image, 2.5 GB of weights) |

Estimates: no GPU run yet.

## Request / response

JSON via `predict_json`.

| field | default | notes |
|---|---|---|
| `text` | required | up to 4000 characters, cut into sentences for you |
| `language` | `auto` | name or code: `en`, `de`, `zh`, … |
| `voice` | the trained voice | needs a trained adapter |
| `reference_audio_b64` | none | clone this clip: WAV, FLAC, OGG or MP3, up to 30 s |
| `reference_text` | none | what the clip says, word for word |
| `reference_consent` | none | must be `true` with a clip: the speaker agreed |
| `temperature`, `top_p`, `repetition_penalty`, `seed` | model defaults | |

Response: `audio_b64` (16-bit WAV), `sample_rate` 24000, `duration_s`, `voice`,
`language`, `seed`, `elapsed_ms`. One request is cut off after 300 s.

## Deploy & test

```bash
pip install -U "resontech>=0.2.1" python-dotenv   # Python 3.11+
cp .env.example .env
python submit.py
python predict.py --reference me.wav --consent "This voice was copied from one clip."
python predict.py --reference me.wav --reference-text "What the clip says." --consent "A closer copy."
python predict.py --voice myvoice "This voice was trained."      # with a trained adapter
```

Or paste `scripts/qwen3tts_serve.py` + `inference.yaml` into
<https://beta.reson.tech/dashboard/inference/submit>.

**Your own voice:** put `GLOBAL_MODEL.pt` into `model/`, uncomment `path` in
`inference.yaml`, submit.

## Variants

| Variant | Edits | Status |
|---|---|---|
| Qwen3-TTS 1.7B Base | `model_id: "Qwen/Qwen3-TTS-12Hz-1.7B-Base"`, its own `revision`, `min_vram_gb_per_worker: 10` | better quality by Qwen's numbers; not tried here |

## Before listing

1. Boot on a GPU; record peak VRAM and seconds of compute per second of speech.
2. `qwen-tts` pins transformers 4.57.3 and installs Gradio with it: check that this
   resolves in the platform's image.
3. Drop the "not booted" marker.

The log says that SoX is missing; the job works without it. Clone a voice only with
the speaker's permission, and tell listeners it is synthetic.
