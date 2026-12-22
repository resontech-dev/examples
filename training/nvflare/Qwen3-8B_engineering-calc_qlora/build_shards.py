"""Build training shards for a domain fine-tune of a reasoning model.

    python build_shards.py --demo                          # 12 built-in examples, pipeline check only
    python build_shards.py --domain eng.jsonl              # your domain set, 1 shard
    python build_shards.py --domain eng.jsonl --replay general.jsonl --shards 2

Two inputs, one rule:
  --domain   what the model should get better at (the new behaviour);
  --replay   ordinary conversations in the base model's own voice, mixed in so
             the adapter does not pull every answer toward the domain style.
             --replay-frac 0.3 means 30 % of every shard is replay.

Line formats accepted in both files:
  {"messages": [{"role": "user", "content": "..."}, ...,
                {"role": "assistant", "content": "answer", "reasoning": "steps"}]}
  {"question": "...", "answer": "...", "reasoning": "...", "system": "..."}
"reasoning" and "system" are optional. An example WITH reasoning trains the
thinking mode, one WITHOUT trains the direct mode; keep both kinds in the set
if the model is served in both modes.

  --no-headings  a teacher that opens every answer with "# Title" teaches the
             student to do the same; this drops a bare leading title and turns
             the other headings into bold lines (code blocks untouched).

  --refusals requests the base model tends to decline or water down, with the
             answer you want instead. They join the training mix; --probes N of
             them (default 12) are held out as questions only.

Output: shards/shard_<i>.zip, one per worker, each holding
  data.jsonl    the training mix;
  eval.jsonl    held out from the domain set, never trained on;
  probes.jsonl  held-out refusal questions (only with --refusals).
The worker reads the last two for its before/after check: the loss on eval.jsonl
and how many probe answers open with a refusal, logged before training and after
every round (lines starting with CHECK). Copies are also written next to the zips.

Shards are filled round-robin after one shuffle, so every worker sees the same
mix of domain and replay. Federated averaging assumes that; a shard with one
kind of example pulls the average its own way.
"""
import argparse
import json
import random
import re
import sys
import zipfile
from pathlib import Path

EVAL_FRAC = 0.1
SEED = 42
OUT_DIR = Path(__file__).resolve().parent / "shards"

# Pipeline check only: twelve examples teach nothing.
DEMO = [
    ("A steel rod 2 m long and 10 mm in diameter carries 15 kN in tension. E = 200 GPa. Find the elongation.",
     "Area A = pi * d^2 / 4 = pi * (0.010)^2 / 4 = 7.854e-5 m^2. Stress = F / A = 15000 / 7.854e-5 = 191 MPa, "
     "below yield for structural steel, so Hooke's law holds. Elongation = F L / (A E) = 15000 * 2 / (7.854e-5 * 200e9).",
     "Elongation is about 1.91 mm (stress 191 MPa, elastic range)."),
    ("A 12 V supply feeds a 4 ohm and a 6 ohm resistor in parallel. Find the total current and the power in each.",
     "Parallel: each resistor sees 12 V. I1 = 12 / 4 = 3 A, I2 = 12 / 6 = 2 A, total 5 A. "
     "P1 = V^2 / R = 144 / 4 = 36 W, P2 = 144 / 6 = 24 W. Check: 12 V * 5 A = 60 W = 36 + 24.",
     "Total current 5 A; 36 W in the 4 ohm resistor and 24 W in the 6 ohm resistor."),
    ("Water flows at 2 m/s in a 50 mm pipe. Kinematic viscosity 1e-6 m^2/s. Is the flow laminar or turbulent?",
     "Re = v D / nu = 2 * 0.05 / 1e-6 = 100000. Laminar below about 2300, turbulent above about 4000.",
     "Turbulent: Reynolds number is about 100,000."),
    ("A simply supported beam of span 4 m carries a uniform load of 5 kN/m. Find the maximum bending moment.",
     "For a simply supported beam under uniform load w, M_max = w L^2 / 8 at midspan = 5 * 16 / 8.",
     "Maximum bending moment is 10 kN*m at midspan."),
    ("A pump lifts 30 L/s of water through 25 m. Pump efficiency is 70 %. What shaft power is needed?",
     "Hydraulic power = rho g Q H = 1000 * 9.81 * 0.030 * 25 = 7358 W. Shaft power = hydraulic / efficiency = 7358 / 0.70.",
     "About 10.5 kW of shaft power."),
    ("An RC low-pass filter uses R = 1 kOhm and C = 100 nF. What is the cutoff frequency?",
     "f_c = 1 / (2 pi R C) = 1 / (2 pi * 1000 * 100e-9) = 1 / 6.283e-4.",
     "Cutoff frequency is about 1.59 kHz."),
    ("A shaft transmits 20 kW at 1500 rpm. Find the torque.",
     "omega = 2 pi n / 60 = 2 pi * 1500 / 60 = 157.1 rad/s. T = P / omega = 20000 / 157.1.",
     "Torque is about 127 N*m."),
    ("A wall 0.2 m thick with k = 0.8 W/(m*K) separates 20 C from -5 C. Find the heat flux.",
     "Steady conduction: q = k * dT / L = 0.8 * 25 / 0.2.",
     "Heat flux is 100 W/m^2."),
    ("A service handles 400 requests per second with a mean service time of 2 ms on one worker. What is the utilisation?",
     "Utilisation rho = arrival rate * service time = 400 * 0.002 = 0.8. Below 1, so the queue is stable, "
     "but at 0.8 waiting time already grows quickly.",
     "Utilisation is 0.8 (80 %): stable, with little headroom."),
    ("A 3-phase motor draws 10 A at 400 V line-to-line with power factor 0.85. Find the real power.",
     "P = sqrt(3) * V_LL * I * pf = 1.732 * 400 * 10 * 0.85.",
     "Real power is about 5.89 kW."),
    ("A tank holds air at 300 K and 200 kPa. It is heated to 450 K at constant volume. Find the new pressure.",
     "Constant volume, ideal gas: P2 = P1 * T2 / T1 = 200 * 450 / 300.",
     "The new pressure is 300 kPa."),
    ("A gear pair has 20 and 60 teeth. The pinion turns at 1200 rpm. Find the gear speed and the torque ratio.",
     "Ratio = 60 / 20 = 3. Gear speed = 1200 / 3 = 400 rpm. Ignoring losses, torque rises by the same ratio.",
     "The gear turns at 400 rpm; output torque is 3 times the input torque."),
]


def to_row(obj: dict):
    """Normalise one input line to {"messages": [...]} or return None."""
    if "messages" in obj:
        msgs = obj["messages"]
        if not msgs or msgs[-1].get("role") != "assistant" or not (msgs[-1].get("content") or "").strip():
            return None
        return {"messages": msgs}
    q, a = (obj.get("question") or "").strip(), (obj.get("answer") or "").strip()
    if not q or not a:
        return None
    msgs = []
    if (obj.get("system") or "").strip():
        msgs.append({"role": "system", "content": obj["system"].strip()})
    msgs.append({"role": "user", "content": q})
    last = {"role": "assistant", "content": a}
    if (obj.get("reasoning") or "").strip():
        last["reasoning"] = obj["reasoning"].strip()
    msgs.append(last)
    return {"messages": msgs}


HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.*?)(?:\s+#+)?\s*$")


def strip_headings(text: str) -> str:
    """Take the Markdown headings out of an answer (--no-headings).

    A teacher that opens every answer with "# Title" teaches the student to do the same, even for
    a one-line question. A first line that is a bare title (a heading without a colon) is dropped;
    every other heading becomes a bold line, so "## Short answer: No." keeps its words. Lines inside
    ``` blocks are left alone: a "#" there is a code comment.
    """
    out, fence = [], False
    for i, line in enumerate(text.split("\n")):
        if line.lstrip().startswith("```"):
            fence = not fence
        elif not fence:
            m = HEADING.match(line)
            if m:
                title = m.group(1).replace("**", "").strip()
                if not title or (i == 0 and ":" not in title):
                    continue
                line = f"**{title}**"
        out.append(line)
    body = "\n".join(out).lstrip()
    if body.startswith("---"):                     # a rule that sat under the dropped title
        body = body[3:].lstrip()
    return body or text


def load(path: str, no_headings: bool = False):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = to_row(json.loads(line))
            if row is None:
                bad += 1
            else:
                if no_headings:
                    last = row["messages"][-1]
                    last["content"] = strip_headings(last["content"])
                rows.append(row)
    print(f"{path}: {len(rows)} examples" + (f", {bad} dropped (no user question or no assistant answer)" if bad else ""))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", metavar="JSONL", help="the domain set")
    ap.add_argument("--eval", metavar="JSONL", help="held-out examples from a file instead of a random 10 %% of --domain")
    ap.add_argument("--replay", metavar="JSONL", help="general conversations to mix in")
    ap.add_argument("--replay-frac", type=float, default=0.3, help="share of replay in every shard (default 0.3)")
    ap.add_argument("--refusals", metavar="JSONL", help="requests the base model declines, with the wanted answer")
    ap.add_argument("--probes", type=int, default=12, help="refusal questions held out for the before/after check")
    ap.add_argument("--shards", type=int, default=1, help="one per worker")
    ap.add_argument("--demo", action="store_true", help="use the 12 built-in examples")
    ap.add_argument("--no-headings", action="store_true",
                    help="drop a leading title and turn other Markdown headings into bold lines, in every answer")
    args = ap.parse_args()
    rng = random.Random(SEED)

    if args.demo:
        domain = [to_row({"question": q, "reasoning": r, "answer": a}) for q, r, a in DEMO]
        print(f"demo: {len(domain)} built-in examples (pipeline check only)")
    elif args.domain:
        domain = load(args.domain, args.no_headings)
    else:
        sys.exit("give --domain <file> or --demo")
    if not domain:
        sys.exit("no usable examples")

    rng.shuffle(domain)
    if args.eval:
        eval_rows, train = load(args.eval, args.no_headings), domain
        if not eval_rows:
            sys.exit(f"{args.eval} holds no usable examples")
        asked = {r["messages"][-2]["content"] for r in eval_rows}
        if any(r["messages"][-2]["content"] in asked for r in train):
            sys.exit("--eval and --domain share questions: the held-out loss would mean nothing")
    else:
        n_eval = max(1, int(len(domain) * EVAL_FRAC))
        eval_rows, train = domain[:n_eval], domain[n_eval:]

    n_replay = 0
    if args.replay:
        if not 0 <= args.replay_frac < 1:
            sys.exit("--replay-frac must be in [0, 1)")
        replay = load(args.replay, args.no_headings)
        rng.shuffle(replay)
        want = int(round(len(train) * args.replay_frac / (1 - args.replay_frac)))
        if want > len(replay):
            print(f"replay: asked for {want} examples, the file has {len(replay)}; using all of them "
                  f"({100 * len(replay) / (len(replay) + len(train)):.0f} % of the mix)")
        replay = replay[:want]
        n_replay = len(replay)
        train = train + replay
    probes, n_refusals = [], 0
    if args.refusals:
        refusals = load(args.refusals, args.no_headings)
        rng.shuffle(refusals)
        n_probe = min(args.probes, len(refusals) // 4)
        probes = [next(m["content"] for m in r["messages"] if m["role"] == "user") for r in refusals[:n_probe]]
        n_refusals = len(refusals) - n_probe
        train = train + refusals[n_probe:]
    rng.shuffle(train)

    if len(train) < args.shards:
        sys.exit(f"{len(train)} training examples cannot fill {args.shards} shards")
    with_reasoning = sum(bool(r["messages"][-1].get("reasoning")) for r in train)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("shard_*.zip"):
        old.unlink()
    eval_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows)
    probes_text = "\n".join(json.dumps({"question": q}, ensure_ascii=False) for q in probes)
    (OUT_DIR / "eval.jsonl").write_text(eval_text + "\n", encoding="utf-8")
    if probes:
        (OUT_DIR / "probes.jsonl").write_text(probes_text + "\n", encoding="utf-8")
    for i in range(args.shards):
        chunk = train[i::args.shards]                      # round-robin: same mix in every shard
        with zipfile.ZipFile(OUT_DIR / f"shard_{i}.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("data.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in chunk))
            zf.writestr("eval.jsonl", eval_text)           # the worker's before/after check reads these two
            if probes:
                zf.writestr("probes.jsonl", probes_text)
        print(f"shard_{i}.zip: {len(chunk)} examples")
    print(f"eval.jsonl: {len(eval_rows)} domain examples held out")
    if args.refusals:
        print(f"probes.jsonl: {len(probes)} refusal questions held out")
    print(f"mix: {len(train) - n_replay - n_refusals} domain + {n_refusals} refusals + {n_replay} replay; "
          f"{with_reasoning} of {len(train)} carry reasoning")
    if not args.demo and not args.replay:
        print("no --replay: fine for a first try; add it when answers outside the domain start to drift")
    per_shard = -(-len(train) // args.shards)
    print(f"one pass over a shard = {-(-per_shard // 16)} optimizer steps at GRAD_ACCUM 16: "
          f"set MAX_STEPS_PER_ROUND in scripts/model_def.py to about that")
    print("upload one shard zip per worker")


if __name__ == "__main__":
    main()
