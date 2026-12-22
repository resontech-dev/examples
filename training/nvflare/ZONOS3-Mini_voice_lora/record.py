"""Record your voice sentence by sentence.

Shows one sentence from a text file at a time, records it, checks the level and
adds it to recordings/metadata.csv. Stop whenever you like: the next start
continues from the first sentence that has no recording yet.

    pip install sounddevice soundfile numpy      # Linux also: sudo apt install libportaudio2
    python record.py                             # prompts_uk.txt, about 10 minutes of speech
    python record.py --prompts my_text.txt --voice myvoice
    python record.py --list-devices              # then --device N to pick the microphone
    python record.py --device "MacBook Pro"      # part of the name works too

Read in the voice you want to hear back: the model copies the pace, the mood
and the room as well as the timbre. One microphone, one distance, one evening.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def check(wav: np.ndarray, sr: int) -> list:
    """What is wrong with a take, in words; empty list = keep it."""
    problems = []
    if len(wav) < sr:
        return ["shorter than one second"]
    peak = float(np.abs(wav).max())
    if peak == 0:
        return ["pure silence: the microphone sent nothing"]
    hop = sr // 50
    level = np.sqrt((wav[: len(wav) // hop * hop].reshape(-1, hop) ** 2).mean(1))
    speech = float(np.percentile(level, 90))
    room = float(np.percentile(level, 5))
    if peak >= 0.99:
        problems.append("clipped: move back or lower the input gain")
    if peak < 0.05:
        problems.append("too quiet: come closer or raise the input gain")
    elif speech / max(room, 1e-6) < 10:
        problems.append("noisy room: less than 20 dB between the voice and the background")
    if len(wav) / sr > 15:
        problems.append("longer than 15 s: training skips it")
    return problems


def record(sd, sr: int, device) -> np.ndarray:
    chunks = []
    with sd.InputStream(samplerate=sr, channels=1, dtype="float32", device=device,
                        callback=lambda data, *_: chunks.append(data[:, 0].copy())):
        input("   recording... Enter to stop ")
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype="float32")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=Path, default=HERE / "prompts_uk.txt", help="one sentence per line")
    ap.add_argument("--out", type=Path, default=HERE / "recordings")
    ap.add_argument("--voice", default="", help="voice name; empty = the one set in build_shards.py")
    ap.add_argument("--device", default=None, help="input device number or name")
    ap.add_argument("--rate", type=int, default=48000)
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args()

    import sounddevice as sd
    import soundfile as sf

    if args.list_devices:
        print(sd.query_devices())
        return
    device = int(args.device) if args.device and args.device.isdigit() else args.device
    mic = sd.query_devices(device, "input")
    print(f"Microphone: {mic['name']}, {mic['default_samplerate'] / 1000:g} kHz")
    if mic["default_samplerate"] < 44100:
        print("! This microphone records at a low rate, as Bluetooth headsets do: the voice\n"
              "  sounds muffled and the stream can drop to silence. Use the built-in or a USB\n"
              "  microphone and keep the headphones for listening: --list-devices, --device.")
        if input("  Record with it anyway? y / N: ").strip().lower() != "y":
            return

    prompts = [line.strip() for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    args.out.mkdir(parents=True, exist_ok=True)
    meta = args.out / "metadata.csv"
    done, used = set(), set()
    if meta.exists():
        with meta.open(newline="", encoding="utf-8") as f:
            for row in csv.reader(f, delimiter="|", quoting=csv.QUOTE_NONE):
                if len(row) >= 2:
                    used.add(row[0])
                    done.add(row[1])
    todo = [p for p in prompts if p not in done]
    print(f"{len(prompts) - len(todo)} of {len(prompts)} sentences recorded. "
          "Enter = record, s = skip, q = quit.\n")

    seconds, number = 0.0, 1
    for i, text in enumerate(todo, 1):
        while True:
            print(f"[{i}/{len(todo)}]  {text}")
            key = input("   Enter / s / q: ").strip().lower()
            if key == "q":
                print(f"Recorded {seconds / 60:.1f} min in this session.")
                return
            if key == "s":
                break
            wav = record(sd, args.rate, device)
            problems = check(wav, args.rate)
            print(f"   {len(wav) / args.rate:.1f} s" + "".join(f"\n   ! {p}" for p in problems))
            if not len(wav) or not np.abs(wav).max():
                print("   not saved. If this repeats, quit and pick another microphone: --list-devices, --device")
                continue
            answer = None
            while answer not in ("", "r"):
                answer = input("   Enter = keep, p = play, r = again: ").strip().lower()
                if answer == "p":
                    sd.play(wav, args.rate)
                    sd.wait()
            if answer == "r":
                continue
            while f"{number:04d}.wav" in used:
                number += 1
            name = f"{number:04d}.wav"
            used.add(name)
            sf.write(args.out / name, wav, args.rate, subtype="PCM_16")
            with meta.open("a", encoding="utf-8") as f:
                f.write("|".join([name, text] + ([args.voice] if args.voice else [])) + "\n")
            seconds += len(wav) / args.rate
            break
        print()
    print(f"All sentences done. Recorded {seconds / 60:.1f} min in this session. Next: python build_shards.py")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nStopped. Finished takes are saved.")
