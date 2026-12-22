"""Score a text -> CadQuery model on the held-out set from build_shards_hf.py.

Two numbers per model:
  runs      share of generated scripts that execute and produce a solid
  matches   share whose volume is within 5 % of the reference script's solid

Compare the base model with the tuned adapter (same endpoint, different
`--model`), or with a large API model:

    pip install cadquery
    export RESON_INFERENCE_URL=https://.../v1  RESON_INFERENCE_API_KEY=...
    python eval_cad.py --model qwen-7b                 # base
    python eval_cad.py --model text2cad-v1             # base + adapter

Generated code is executed. Each script runs in its own Python process with a
timeout, but that is not a sandbox: run this on a throwaway machine or
container, not on a workstation with secrets.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Runs one script and prints the volume of the last CadQuery object it defines.
RUNNER = r"""
import sys, cadquery as cq
ns = {}
exec(compile(open(sys.argv[1]).read(), "generated", "exec"), ns)
shapes = [v for v in ns.values() if isinstance(v, (cq.Workplane, cq.Assembly, cq.Shape))]
obj = shapes[-1]
if isinstance(obj, cq.Assembly):
    obj = obj.toCompound()
if isinstance(obj, cq.Workplane):
    obj = obj.combine().val() if len(obj.vals()) > 1 else obj.val()
print("VOLUME", obj.Volume())
"""


def volume_of(code: str, timeout: int):
    """Volume of the solid a script builds, or None if it fails."""
    with tempfile.TemporaryDirectory() as tmp:
        script = Path(tmp) / "part.py"
        script.write_text(code)
        try:
            out = subprocess.run(
                [sys.executable, "-c", RUNNER, str(script)],
                capture_output=True, text=True, timeout=timeout, cwd=tmp,
            ).stdout
        except subprocess.TimeoutExpired:
            return None
    m = re.search(r"VOLUME ([-0-9.eE+]+)", out)
    return float(m.group(1)) if m else None


def strip_fences(text: str) -> str:
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def ask(url: str, key: str, model: str, messages: list, max_tokens: int) -> str:
    body = json.dumps({"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}).encode()
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}", "X-API-Key": key},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.load(resp)["choices"][0]["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="model id on the endpoint")
    ap.add_argument("--predictions", help="JSONL with one {'code': ...} per eval row, instead of calling an endpoint")
    ap.add_argument("--eval-file", default=str(HERE / "shards" / "eval.jsonl"))
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--tolerance", type=float, default=0.05, help="allowed volume error; 0.01 for exact catalogue parts")
    args = ap.parse_args()
    if not args.model and not args.predictions:
        ap.error("give --model or --predictions")

    rows = [json.loads(line) for line in open(args.eval_file, encoding="utf-8")][: args.limit]
    preds = [json.loads(line)["code"] for line in open(args.predictions)] if args.predictions else None
    url, key = os.environ.get("RESON_INFERENCE_URL", ""), os.environ.get("RESON_INFERENCE_API_KEY", "")

    scored = runs = matches = 0
    for i, row in enumerate(rows):
        messages = row["messages"]
        ref = volume_of(messages[-1]["content"], args.timeout)
        if not ref:
            continue                          # reference itself does not build: not a fair test
        code = preds[i] if preds else strip_fences(ask(url, key, args.model, messages[:-1], args.max_tokens))
        vol = volume_of(code, args.timeout)
        scored += 1
        runs += vol is not None
        matches += vol is not None and abs(vol - ref) <= args.tolerance * abs(ref)
        print(f"[{i + 1}/{len(rows)}] runs={vol is not None} volume={vol} reference={ref:.4g}", flush=True)

    if not scored:
        sys.exit("no reference script could be built; is cadquery installed?")
    print(f"\n{args.model or args.predictions}: {scored} parts scored")
    print(f"  runs     {runs / scored:.1%}")
    print(f"  matches  {matches / scored:.1%}  (volume within {args.tolerance:.0%} of the reference)")


if __name__ == "__main__":
    main()
