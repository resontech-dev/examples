"""Cut long recordings into sentences and transcribe them.

For speech you already have: a podcast track, a lecture, a voice memo. Cuts at
pauses into 3-14 s pieces, transcribes each with Whisper and adds them to
recordings/metadata.csv in the format build_shards.py reads.

    pip install soundfile numpy scipy torch transformers
    python split_long.py talk.wav more/*.flac --language uk
    # phone memos: ffmpeg -i memo.m4a memo.wav

Read metadata.csv afterwards and fix what Whisper misheard: the model learns
exactly what the text says. Only your own voice may be in the file; pieces with
other speakers or music have to be deleted by hand.
"""
import argparse
from math import gcd
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MIN_S, MAX_S = 3.0, 14.0


def pauses(wav: np.ndarray, sr: int, min_pause_s: float = 0.25) -> list:
    """Middle points (in samples) of the stretches quiet enough to cut at."""
    hop = sr // 50
    n = len(wav) // hop
    level = np.sqrt((wav[: n * hop].reshape(n, hop) ** 2).mean(1) + 1e-12)
    floor, speech = np.percentile(level, 10), np.percentile(level, 90)
    quiet = level < max(floor * 2, speech * 0.05)
    cuts, start = [], None
    for i, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * hop >= min_pause_s * sr:
                cuts.append(((start + i) // 2 * hop, i - start))
            start = None
    return cuts


def split(wav: np.ndarray, sr: int) -> list:
    """(start, end) pieces of MIN_S..MAX_S, each cut at the longest pause available."""
    cuts = pauses(wav, sr)
    pieces, start = [], 0
    while len(wav) - start > MIN_S * sr:
        window = [c for c in cuts if start + MIN_S * sr <= c[0] <= start + MAX_S * sr]
        if len(wav) - start <= MAX_S * sr:
            end = len(wav)
        elif window:
            end = max(window, key=lambda c: c[1])[0]
        else:                                   # no pause for 14 s: drop the stretch, do not cut a word
            later = [c for c in cuts if c[0] > start + MAX_S * sr]
            if not later:
                break
            start = later[0][0]
            continue
        pieces.append((start, end))
        start = end
    return pieces


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "recordings")
    ap.add_argument("--voice", default="")
    ap.add_argument("--language", default="uk")
    ap.add_argument("--asr", default="openai/whisper-large-v3-turbo")
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from transformers import pipeline

    cuda = torch.cuda.is_available()
    asr = pipeline("automatic-speech-recognition", model=args.asr,
                   dtype=torch.float16 if cuda else torch.float32, device=0 if cuda else -1)
    args.out.mkdir(parents=True, exist_ok=True)
    kept, seconds = 0, 0.0
    with (args.out / "metadata.csv").open("a", encoding="utf-8") as meta:
        for path in args.files:
            wav, sr = sf.read(path, dtype="float32")
            if wav.ndim == 2:
                wav = wav.mean(axis=1)
            for k, (a, b) in enumerate(split(wav, sr)):
                piece = wav[a:b]
                g = gcd(16000, sr)
                text = asr({"raw": resample_poly(piece, 16000 // g, sr // g).astype("float32"), "sampling_rate": 16000},
                           generate_kwargs={"language": args.language, "task": "transcribe"})["text"]
                text = " ".join(text.replace("|", " ").split())
                if not text:
                    continue
                name = f"{path.stem}_{k:04d}.wav"
                sf.write(args.out / name, piece, sr, subtype="PCM_16")
                meta.write("|".join([name, text] + ([args.voice] if args.voice else [])) + "\n")
                kept += 1
                seconds += len(piece) / sr
                print(f"{name}  {len(piece) / sr:4.1f} s  {text}")
    print(f"\n{kept} pieces, {seconds / 60:.1f} min -> {args.out}. Now read metadata.csv and correct the text.")


if __name__ == "__main__":
    main()
