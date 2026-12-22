"""Build voice-cloning shards from your own recordings (or an open demo voice).

Input, one of:
  * a folder of recordings plus a transcript file:
        recordings/
            anna_001.wav  anna_002.wav ...
            metadata.csv          # file|text   or   file|text|voice
  * a Hugging Face dataset with an `audio` column and a transcript column
    (HF_DATASET / TEXT_FIELD below).

Each clip is converted to 24 kHz mono and clips longer than MAX_CLIP_S are
skipped (split long takes into sentences first). 10-30 minutes of clean speech
per voice is a workable start; 1-3 hours is better.

Only clone a voice with the speaker's permission. The script will not write
shards until CONSENT is filled in, and the statement travels with every shard.

Usage:
    pip install soundfile scipy numpy            # + datasets for the HF path
    python build_shards.py
"""
import csv
import io
import json
import sys
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# ── config ──────────────────────────────────────────────────────────────────
RECORDINGS_DIR = None                  # e.g. Path("recordings"); None = use HF_DATASET
HF_DATASET = "MikhailT/lj-speech"      # LJSpeech: one speaker, public-domain LibriVox readings, 24 h
TRAIN_SPLIT = "full"
TEXT_FIELD = "normalized_text"
VOICE = "lj"                           # default voice name; requests use "<voice>: <text>"
NUM_SHARDS = 1                         # one per worker; several voices -> one site each
MAX_CLIP_S = 20.0
MAX_EXAMPLES = 600                     # about one hour of LJSpeech; None = everything
CONSENT = {
    # Who agreed, to what, and where the signed record lives.
    "speakers": [],                    # e.g. ["Anna K."]
    "statement": "",                   # e.g. "Written consent to train and serve a TTS voice, 2026-11-27"
}
OUT_DIR = Path(__file__).resolve().parent / "shards"
SAMPLE_RATE = 24000
# ────────────────────────────────────────────────────────────────────────────


def to_24k_mono(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        ratio = Fraction(SAMPLE_RATE, sr)
        wav = resample_poly(wav, ratio.numerator, ratio.denominator)
    return wav.astype("float32")


def iter_local(folder: Path):
    meta = folder / "metadata.csv"
    with meta.open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="|"):
            if len(row) < 2 or not row[0].strip():
                continue
            wav, sr = sf.read(folder / row[0].strip(), dtype="float32")
            yield wav, sr, row[1].strip(), (row[2].strip() if len(row) > 2 and row[2].strip() else VOICE)


def iter_hf():
    from datasets import Audio, load_dataset

    # Streaming: stop after MAX_EXAMPLES without downloading the whole set.
    ds = load_dataset(HF_DATASET, split=TRAIN_SPLIT, streaming=True).cast_column("audio", Audio(decode=False))
    for ex in ds:
        a = ex["audio"]
        wav, sr = sf.read(io.BytesIO(a["bytes"]) if a.get("bytes") else a["path"], dtype="float32")
        yield wav, sr, ex[TEXT_FIELD].strip(), VOICE


def main():
    if not CONSENT["speakers"] or not CONSENT["statement"]:
        sys.exit("Fill in CONSENT (speakers + statement) before building shards.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    clips = []
    for wav, sr, text, voice in (iter_local(Path(RECORDINGS_DIR)) if RECORDINGS_DIR else iter_hf()):
        if not text or len(wav) / sr > MAX_CLIP_S:
            continue
        clips.append((to_24k_mono(wav, sr), text, voice))
        if MAX_EXAMPLES and len(clips) >= MAX_EXAMPLES:
            break
    if not clips:
        sys.exit("No usable clips found.")
    minutes = sum(len(c[0]) for c in clips) / SAMPLE_RATE / 60
    print(f"{len(clips)} clips, {minutes:.1f} min, voices: {sorted({c[2] for c in clips})}")

    for i in range(NUM_SHARDS):
        zip_path = OUT_DIR / f"shard_{i}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            lines = []
            for j, (wav, text, voice) in enumerate(clips[i::NUM_SHARDS]):
                buf = io.BytesIO()
                sf.write(buf, wav, SAMPLE_RATE, format="WAV", subtype="PCM_16")
                zf.writestr(f"audio/{j:06d}.wav", buf.getvalue())
                lines.append(json.dumps({"audio": f"audio/{j:06d}.wav", "text": text, "voice": voice}, ensure_ascii=False))
            zf.writestr("data.jsonl", "\n".join(lines) + "\n")
            zf.writestr("consent.json", json.dumps(CONSENT, ensure_ascii=False, indent=2))
        print(f"  -> {zip_path} ({len(lines)} clips, {zip_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
