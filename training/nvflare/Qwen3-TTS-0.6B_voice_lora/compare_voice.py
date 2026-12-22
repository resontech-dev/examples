"""Is the trained voice better than a plain clone? Measure and listen.

Speaks the held-out sentences of a shard three ways:

    clone     the stock model with a 15 s sample of the voice and its transcript
    trained   the stock model with your adapter
    real      the recordings themselves, as the ceiling

and prints two numbers for each: speaker similarity (cosine between speaker
embeddings, higher is better) and character error rate (what Whisper hears
against the text, lower is better). WAV files land in compare_out/ so that you
can listen, which matters more than either number.

    pip install -r requirements/requirements.txt scipy
    python compare_voice.py --adapter local_run/GLOBAL_MODEL.pt
    python compare_voice.py --adapter local_run/GLOBAL_MODEL.pt --text "Any sentence."

Similarity comes from the model's own speaker encoder, whose scores sit close
together: on LJ Speech a clone got 0.990, a trained voice 0.994 and the real
recordings 0.996. Compare the rows with each other, not with other models.
"""
import argparse
import base64
import gc
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
SERVE = HERE.parents[2] / "inference_jobs/predict/Qwen3-TTS-0.6B_tts_clone_min_6gb_vram/scripts"
sys.path[:0] = [str(HERE / "scripts"), str(SERVE)]


def load_shard(path: Path):
    train, held = [], []
    with zipfile.ZipFile(path) as zf:
        for line in zf.read("data.jsonl").decode("utf-8").splitlines():
            ex = json.loads(line)
            ex["wav"], ex["sr"] = sf.read(io.BytesIO(zf.read(ex["audio"])), dtype="float32")
            (train if ex["split"] == "train" else held).append(ex)
    return train, held


def sample_clip(train: list, voice: str, seconds: float = 15.0):
    """About 15 s of the voice, joined from training clips, with the words it says."""
    parts, words, total = [], [], 0
    for ex in train:
        if ex["voice"] == voice and total < seconds * ex["sr"]:
            parts.append(ex["wav"])
            words.append(ex["text"])
            total += len(ex["wav"])
    return np.concatenate(parts), train[0]["sr"], " ".join(words)


def wav_b64(wav, sr) -> str:
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def cer(ref: str, hyp: str) -> float:
    """Character error rate on letters only."""
    a, b = (re.sub(r"[^\w]", "", t.lower()) for t in (ref, hyp))
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1] / max(1, len(a))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--shard", type=Path, default=HERE / "shards" / "shard_0.zip")
    ap.add_argument("--text", action="append", help="speak this instead of the held-out sentences; repeatable")
    ap.add_argument("--language", default="en", help="language code of the texts")
    ap.add_argument("--out", type=Path, default=HERE / "compare_out")
    ap.add_argument("--asr", default="openai/whisper-large-v3-turbo", help="'' skips the error rate")
    args = ap.parse_args()

    import model_def
    from qwen3tts_serve import Qwen3TTS

    train, held = load_shard(args.shard)
    voice = train[0]["voice"]
    held = [h for h in held if h["voice"] == voice]
    texts = args.text or [h["text"] for h in held]
    args.out.mkdir(parents=True, exist_ok=True)

    tts = Qwen3TTS(model_def.BASE_MODEL, revision=model_def.REVISION, default_language=args.language)

    def embed(wav, sr):
        if sr != 24000:
            raise ValueError("expected 24 kHz audio")
        with torch.no_grad():
            e = tts.tts.model.extract_speaker_embedding(wav, sr)
        return torch.nn.functional.normalize(e.float().cpu().flatten(), dim=0)

    real = torch.stack([embed(h["wav"], h["sr"]) for h in held])

    def similarity(e, skip: int = -1) -> float:
        """Cosine to the mean held-out recording. A recording is not compared with itself."""
        rest = torch.stack([r for j, r in enumerate(real) if j != skip]).mean(0)
        return float(e @ torch.nn.functional.normalize(rest, dim=0))

    clips = []

    def speak(kind: str, request: dict):
        for i, text in enumerate(texts):
            r = tts.predict(json.dumps({"text": text, "seed": i, **request}).encode())
            wav, sr = sf.read(io.BytesIO(base64.b64decode(r["audio_b64"])), dtype="float32")
            clips.append((kind, i, text, wav, sr))

    ref, sr, words = sample_clip(train, voice)
    speak("clone", {"reference_audio_b64": wav_b64(ref, sr), "reference_text": words, "reference_consent": True})
    tts.load_weights(str(args.adapter))
    speak("trained", {"voice": voice})
    if not args.text:
        clips += [("real", i, h["text"], h["wav"], h["sr"]) for i, h in enumerate(held)]

    scores = {}
    for kind, i, text, wav, sr in clips:
        sf.write(args.out / f"{i:02d}_{kind}.wav", wav, sr, subtype="PCM_16")
        skip = i if kind == "real" and len(held) > 1 else -1
        scores.setdefault(kind, []).append([similarity(embed(wav, sr), skip), None])

    if args.asr:
        from math import gcd
        from scipy.signal import resample_poly
        from transformers import pipeline

        del tts
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        cuda = torch.cuda.is_available()
        asr = pipeline("automatic-speech-recognition", model=args.asr,
                       torch_dtype=torch.float16 if cuda else torch.float32, device=0 if cuda else -1)
        for kind, i, text, wav, sr in clips:
            g = gcd(16000, sr)
            heard = asr({"raw": resample_poly(wav, 16000 // g, sr // g).astype("float32"), "sampling_rate": 16000},
                        generate_kwargs={"language": args.language, "task": "transcribe"})["text"]
            scores[kind][i][1] = cer(text, heard)

    print(f"\n{'':10}{'similarity':>12}{'char errors':>14}")
    for kind, rows in scores.items():
        sim = np.mean([r[0] for r in rows])
        err = "" if rows[0][1] is None else f"{np.mean([r[1] for r in rows]):.1%}"
        print(f"{kind:10}{sim:12.3f}{err:>14}")
    print(f"\n{len(texts)} sentences, files in {args.out}")


if __name__ == "__main__":
    main()
