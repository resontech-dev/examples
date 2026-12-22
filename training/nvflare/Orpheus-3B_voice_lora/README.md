# Orpheus-3B_voice_lora — teach a TTS model a new voice

LoRA fine-tune of [Orpheus-TTS 3B](https://huggingface.co/canopylabs/orpheus-3b-0.1-ft)
(Apache-2.0) on recordings of one or more speakers. Orpheus is a Llama-3.2-3B
that writes speech as [SNAC](https://huggingface.co/hubertsiuzdak/snac_24khz)
codec tokens, so a new voice is ordinary causal-LM fine-tuning on
`text → audio tokens` pairs. Only the adapter (tens of MB) moves between the
workers and the server; the recordings stay in each worker's shard.

The base is English. Other languages need a multilingual Orpheus checkpoint
or a different base model.

## Consent

Clone a voice only with the speaker's permission. `build_shards.py` will not
write shards until `CONSENT` names the speakers and the agreement, the
statement is stored in every shard as `consent.json`, and training refuses to
start without it. That file is a record, not a legal check: keep the signed
agreement yourself.

## Hardware

One GPU per worker. Settings live in `scripts/model_def.py`.

| Card | Settings | Notes |
|---|---|---|
| 12 GB | `LOAD_IN_4BIT = True`, `MAX_AUDIO_S = 12` | estimate |
| 16 GB | defaults: bf16 base, rank 32, clips up to 20 s, batch 2 | estimate |
| 24 GB+ | `LORA_RANK = 64`, `MAX_BATCH_SIZE = 4`, `MAX_AUDIO_S = 30` | estimate |

These are sizing estimates (3B weights in bf16 are about 7 GB; one second of
audio is about 85 × 7 tokens). Nothing here has run on a GPU yet: the job was
checked on CPU with a tiny stand-in model, the real tokenizer and the real
SNAC codec.

More workers do not make one voice better. They let several sites each
contribute a voice, or split many hours of one voice, in the same wall-clock.

## Data

10–30 minutes of clean speech per voice is a workable start; 1–3 hours is
better. One speaker per clip, no music, sentences of 3–20 seconds.

```
recordings/
    anna_001.wav
    anna_002.wav
    metadata.csv        # file|text   or   file|text|voice
```

No transcripts yet? Run the recordings through an ASR job first and correct
the text by hand; the model learns exactly what the transcript says.

## Run

```bash
pip install soundfile scipy numpy datasets
# edit build_shards.py: RECORDINGS_DIR, VOICE, NUM_SHARDS, CONSENT
python build_shards.py
```

Then upload the job folder (`scripts/`, `configs/`, `requirements/`,
`shards/`) in the dashboard, or submit it with the SDK. With the defaults
(`HF_DATASET = "MikhailT/lj-speech"`, the public-domain LJSpeech readings)
you get about one hour of a single demo voice named `lj`.

Defaults in `configs/`: 5 rounds × 2 local epochs, batch 2 × 4 accumulation,
LR 2e-4, constant schedule.

## Serve the voice

The result is `model_out/GLOBAL_MODEL.pt`, the LoRA weights. The Orpheus
inference job loads it directly:

1. Copy `GLOBAL_MODEL.pt` into the bucket folder of
   `inference_jobs/predict/Orpheus-TTS-3B_tts_min_8gb_vram` as `model/GLOBAL_MODEL.pt`.
2. In its `inference.yaml` uncomment `path: "model/GLOBAL_MODEL.pt"` and set
   `extra_voices: ["anna"]` to the voice names used in the shards.
3. Deploy and call it with `{"text": "...", "voice": "anna"}`.

The adapter is merged into the base at start-up, so generation speed is the
same as the stock voices.

## How to tell it worked

Listen first. For a number, synthesize 20 held-out sentences and compare
speaker embeddings (for example ECAPA cosine similarity) between the
synthesized and the real clips, before and after training; run the output
through ASR and check the word error rate so the voice did not cost
intelligibility.
