"""
Call the deployed Qwen3-TTS endpoint: text in, WAV out.

Run
---
    pip install python-dotenv resontech
    # .env needs RESON_INFERENCE_URL + RESON_INFERENCE_API_KEY (from submit.py)

    python predict.py --reference me.wav --consent "This voice was copied from one clip."
    python predict.py --reference me.wav --reference-text "What the clip says." --consent "A closer copy."
    python predict.py --voice myvoice "This voice was trained on my own card."      # with a trained adapter
"""
from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

from dotenv import load_dotenv

from resontech import InferenceClient

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", default="Hello! This voice runs on your own graphics card.")
    ap.add_argument("--voice", help="a trained voice")
    ap.add_argument("--language", help="language code, e.g. en, de, zh; default auto")
    ap.add_argument("--reference", type=Path, help="clip of the voice to clone, 10-30 s of clean speech")
    ap.add_argument("--reference-text", help="what the clip says, word for word; makes the clone closer")
    ap.add_argument("--consent", action="store_true", help="the speaker in the clip agreed to be cloned")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--out", type=Path, default=HERE / "out" / "speech.wav")
    a = ap.parse_args()

    payload = {"text": a.text, "voice": a.voice, "language": a.language, "seed": a.seed}
    if a.reference:
        if not a.consent:
            sys.exit("[predict] add --consent if the speaker in the clip agreed to be cloned")
        payload["reference_audio_b64"] = base64.b64encode(a.reference.read_bytes()).decode("ascii")
        payload["reference_consent"] = True
        payload["reference_text"] = a.reference_text
    payload = {k: v for k, v in payload.items() if v is not None}

    client = InferenceClient.from_env(timeout=300.0)
    result = client.predict_json(payload)
    client.close()
    if "error" in result:
        sys.exit(f"[predict] predictor returned an error: {result['error']}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes(base64.b64decode(result["audio_b64"]))
    print(f"[predict] {result['duration_s']} s of audio in {result['elapsed_ms']:.0f} ms, "
          f"voice {result['voice']}, seed {result['seed']} -> {a.out}")


if __name__ == "__main__":
    main()
