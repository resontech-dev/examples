"""Build the shards: one zip per worker, each with its own training part and the same test.

    python build_shards.py --workers 2 --per-intent 16 --test 1000
    python build_shards.py --workers 1 --per-intent 16 --test 1000     # the same examples in one shard

Data: Banking77 (PolyAI, CC BY 4.0), 13,083 messages of bank customers with one of 77 intents.
Standard library only. The files are pinned to a commit and checked by hash.

The task has a right answer, so "did it learn?" is a percentage and not an opinion. The list of
intents is in every prompt: the untouched base gets a fair chance.
"""
import argparse
import csv
import hashlib
import io
import json
import random
import re
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMIT = "9d081458ff52e53cf7e848f414e6e9344e4e6696"
URL = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{COMMIT}/banking_data/"
SHA256 = {"train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
          "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d"}
SEED = 7


def fetch(name):
    path = HERE / "shards" / f"banking77_{name}"         # git ignores shards/
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL + name, timeout=60) as r:
            path.write_bytes(r.read())
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256[name]:
        raise SystemExit(f"{path} is not the expected file: delete it and run again")
    return [(r["text"].strip(), r["category"].strip()) for r in csv.DictReader(io.StringIO(raw.decode("utf-8")))]


def pick(rows, n, rng):
    """n rows, spread evenly over the intents."""
    by = {}
    for text, intent in rows:
        by.setdefault(intent, []).append((text, intent))
    for v in by.values():
        rng.shuffle(v)
    names, out = sorted(by), []
    rng.shuffle(names)
    while len(out) < n and any(by.values()):
        for name in names:
            if by[name] and len(out) < n:
                out.append(by[name].pop())
    return out


def check_config():
    text = (HERE / "scripts" / "model_def.py").read_text()
    rounds = int(re.search(r"^TRAIN_ROUNDS = (\d+)", text, re.M).group(1))
    server = json.loads((HERE / "configs" / "config_fed_server.json").read_text())
    have = next(w for w in server["workflows"] if w["id"] == "scatter_and_gather")["args"]["num_rounds"]
    if have != rounds + 1:
        raise SystemExit(f"num_rounds is {have} in configs/config_fed_server.json; TRAIN_ROUNDS = {rounds} needs "
                         f"{rounds + 1}: without the last round the final model is never tested")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, required=True, help="one shard per worker")
    ap.add_argument("--per-intent", type=int, default=16, help="training examples per intent, over all workers (at most 35)")
    ap.add_argument("--test", type=int, default=1000, help="test questions, the same on every worker (at most 3080)")
    args = ap.parse_args()
    check_config()

    rng = random.Random(SEED)
    train, test = fetch("train.csv"), fetch("test.csv")
    asked = {t.lower() for t, _ in test}
    train = [(t, c) for t, c in train if t.lower() not in asked]
    intents = sorted({c for _, c in train})
    system = ("You route messages of bank customers. Answer with the name of exactly one intent from the list "
              "and nothing else.\nIntents: " + ", ".join(intents))
    test = pick(test, args.test, rng)
    train = pick(train, args.per_intent * len(intents), rng)
    rng.shuffle(train)

    def lines(rows):
        return "\n".join(json.dumps({"messages": [
            {"role": "system", "content": system}, {"role": "user", "content": t},
            {"role": "assistant", "content": c}]}, ensure_ascii=False) for t, c in rows) + "\n"

    out = HERE / "shards"
    out.mkdir(exist_ok=True)
    for old in out.glob("shard_*.zip"):
        old.unlink()
    for i in range(args.workers):
        part = train[i::args.workers]
        with zipfile.ZipFile(out / f"shard_{i}.zip", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("data.jsonl", lines(part))
            z.writestr("eval.jsonl", lines(test))
        print(f"shards/shard_{i}.zip: {len(part)} training examples, {len({c for _, c in part})} intents")
    print(f"test: {len(test)} questions, {len({c for _, c in test})} intents; none of them is in the training part")


if __name__ == "__main__":
    main()
