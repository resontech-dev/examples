"""Build text -> CadQuery shards in chat format.

Default source: `ThomasTheMaker/TextToCadQuery-2` (about 99k pairs of a part
description and the CadQuery script that builds it). The dataset card states no
license; check that before using a model trained on it commercially.

To train on your own data instead, set LOCAL_JSONL to a file where every line
is either {"messages": [...]} or {"input": "...", "output": "..."}.

A held-out file `eval.jsonl` is written next to the shards and is never
uploaded; `eval_cad.py` uses it.

Usage:
    pip install datasets
    python build_shards_hf.py
"""
import json
import random
import sys
import zipfile
from pathlib import Path

# ── config ──────────────────────────────────────────────────────────────────
HF_DATASET = "ThomasTheMaker/TextToCadQuery-2"
HF_DATA_FILE = "data_train.jsonl"
LOCAL_JSONL = None                     # e.g. Path("my_pairs.jsonl")
NUM_SHARDS = 2                         # one per worker
MAX_EXAMPLES = 8000                    # None = everything (~99k)
EVAL_EXAMPLES = 200
MAX_OUTPUT_CHARS = 3000                # drop very long scripts; they would be truncated anyway
SEED = 0
SYSTEM_PROMPT = (
    "You are a CAD engineer. Write a complete CadQuery Python script that builds the "
    "described part and assigns the final solid to a variable. Output only the code."
)
OUT_DIR = Path(__file__).resolve().parent / "shards"
# ────────────────────────────────────────────────────────────────────────────


def to_messages(row: dict):
    if "messages" in row:
        return row["messages"]
    text, code = (row.get("input") or "").strip(), (row.get("output") or "").strip()
    if not text or not code or len(code) > MAX_OUTPUT_CHARS:
        return None
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
        {"role": "assistant", "content": code},
    ]


def load_rows():
    if LOCAL_JSONL:
        with open(LOCAL_JSONL, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    from datasets import load_dataset

    return list(load_dataset(HF_DATASET, data_files=HF_DATA_FILE, split="train"))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    examples = [m for m in (to_messages(r) for r in load_rows()) if m]
    random.Random(SEED).shuffle(examples)
    eval_set, train = examples[:EVAL_EXAMPLES], examples[EVAL_EXAMPLES:]
    if MAX_EXAMPLES:
        train = train[:MAX_EXAMPLES]
    print(f"train {len(train)}, eval {len(eval_set)}")

    with (OUT_DIR / "eval.jsonl").open("w", encoding="utf-8") as f:
        for m in eval_set:
            f.write(json.dumps({"messages": m}, ensure_ascii=False) + "\n")

    for i in range(NUM_SHARDS):
        part = train[i::NUM_SHARDS]
        zip_path = OUT_DIR / f"shard_{i}.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("data.jsonl", "".join(json.dumps({"messages": m}, ensure_ascii=False) + "\n" for m in part))
        print(f"  -> {zip_path} ({len(part)} examples, {zip_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
