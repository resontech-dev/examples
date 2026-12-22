"""Build voice shards for ZONOS3-Mini from your own recordings (or an open demo voice).

Input, one of:
  * recordings/ made by record.py or split_long.py:
        recordings/
            0001.wav  0002.wav ...
            metadata.csv          # file|text   or   file|text|voice
  * a Hugging Face dataset with an audio column and a transcript column
    (HF_DATASET below), to try the job before you record anything.

Every clip becomes 44.1 kHz mono with the silence at both ends trimmed. A few
clips are set aside as held-out: training never sees them, and the loss on them
decides which round is kept.

Only clone a voice with the speaker's permission. The script will not write
shards until CONSENT is filled in, and the statement travels with every shard.

Usage:
    pip install soundfile scipy numpy            # + datasets for the HF path
    python build_shards.py
"""
import csv
import io
import json
import random
import re
import sys
import zipfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# ── config ──────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
RECORDINGS_DIR = HERE / "recordings"   # None = use HF_DATASET
HF_DATASET = "speech-uk/opentts-lada"  # Ukrainian, one speaker, Apache-2.0
AUDIO_FIELD, TEXT_FIELD = "audio", "transcription"
VOICE = "myvoice"                      # voice name; requests to the TTS job use it
NUM_SHARDS = 1                         # one per worker; several voices -> one site each
MIN_CLIP_S, MAX_CLIP_S = 1.5, 15.0
MAX_EXAMPLES = None if RECORDINGS_DIR else 400   # 400 demo clips are about half an hour
HELD_OUT = 10                          # clips per shard that training never sees
CONSENT = {
    # Who agreed, to what, and where the signed record lives.
    "speakers": [],                    # e.g. ["Jane Doe"]
    "statement": "",                   # e.g. "My own voice, recorded by me for this model, 2026-12-26"
}
OUT_DIR = HERE / "shards"
SAMPLE_RATE = 44100
# ────────────────────────────────────────────────────────────────────────────


def to_mono(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != SAMPLE_RATE:
        ratio = Fraction(SAMPLE_RATE, sr)
        wav = resample_poly(wav, ratio.numerator, ratio.denominator)
    return wav.astype("float32")


def trim(wav: np.ndarray, keep_s: float = 0.12) -> np.ndarray:
    """Cut silence at both ends (40 dB below the clip's peak), keep a short margin."""
    hop = SAMPLE_RATE // 100
    n = len(wav) // hop
    if n == 0:
        return wav
    level = np.sqrt((wav[: n * hop].reshape(n, hop) ** 2).mean(1))
    loud = np.flatnonzero(level > level.max() * 0.01)
    if not len(loud):
        return wav[:0]
    margin = int(keep_s * SAMPLE_RATE)
    return wav[max(0, loud[0] * hop - margin): (loud[-1] + 1) * hop + margin]


def iter_local(folder: Path):
    with (folder / "metadata.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE):
            if len(row) < 2 or not row[0].strip():
                continue
            wav, sr = sf.read(folder / row[0].strip(), dtype="float32")
            yield wav, sr, row[1].strip(), (row[2].strip() if len(row) > 2 and row[2].strip() else VOICE)


def iter_hf():
    from datasets import Audio, load_dataset

    ds = load_dataset(HF_DATASET, split="train").cast_column(AUDIO_FIELD, Audio(decode=False))
    for ex in ds:
        a = ex[AUDIO_FIELD]
        try:
            wav, sr = sf.read(io.BytesIO(a["bytes"]) if a.get("bytes") else a["path"], dtype="float32")
        except sf.LibsndfileError:           # about 1 clip in 7 of this set
            continue
        yield wav, sr, ex[TEXT_FIELD].strip(), VOICE


def main():
    if not CONSENT["speakers"] or not CONSENT["statement"]:
        sys.exit("Fill in CONSENT (speakers + statement) at the top of build_shards.py first.")
    if RECORDINGS_DIR and not (Path(RECORDINGS_DIR) / "metadata.csv").exists():
        sys.exit(f"No {RECORDINGS_DIR}/metadata.csv. Run record.py, or set RECORDINGS_DIR = None for the demo voice.")

    clips, skipped, digits = [], 0, 0
    for wav, sr, text, voice in (iter_local(Path(RECORDINGS_DIR)) if RECORDINGS_DIR else iter_hf()):
        wav = trim(to_mono(wav, sr))
        if not text or not MIN_CLIP_S <= len(wav) / SAMPLE_RATE <= MAX_CLIP_S:
            skipped += 1
            continue
        if re.search(r"\d", text):
            digits += 1                      # the model reads Ukrainian text as written
            continue
        clips.append((wav, text, voice))
        if MAX_EXAMPLES and len(clips) >= MAX_EXAMPLES:
            break
    if len(clips) <= HELD_OUT * NUM_SHARDS:
        sys.exit(f"Only {len(clips)} usable clips; need more than {HELD_OUT * NUM_SHARDS}.")
    minutes = sum(len(c[0]) for c in clips) / SAMPLE_RATE / 60
    print(f"{len(clips)} clips, {minutes:.1f} min, voices: {sorted({c[2] for c in clips})}")
    if skipped:
        print(f"skipped {skipped} clips outside {MIN_CLIP_S}-{MAX_CLIP_S} s or without text")
    if digits:
        print(f"skipped {digits} clips with digits in the text: write numbers out in words")

    random.Random(0).shuffle(clips)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(NUM_SHARDS):
        zip_path = OUT_DIR / f"shard_{i}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as zf:
            lines = []
            for j, (wav, text, voice) in enumerate(clips[i::NUM_SHARDS]):
                buf = io.BytesIO()
                sf.write(buf, wav, SAMPLE_RATE, format="WAV", subtype="PCM_16")
                zf.writestr(f"audio/{j:06d}.wav", buf.getvalue())
                lines.append(json.dumps({
                    "audio": f"audio/{j:06d}.wav", "text": text, "voice": voice,
                    "split": "val" if j < HELD_OUT else "train",
                }, ensure_ascii=False))
            zf.writestr("data.jsonl", "\n".join(lines) + "\n")
            zf.writestr("consent.json", json.dumps(CONSENT, ensure_ascii=False, indent=2))
        print(f"  -> {zip_path} ({len(lines)} clips, {zip_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
