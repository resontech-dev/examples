"""Calculation problems with a checked number, written by a bigger model (the teacher).

    # TEACHER_URL and TEACHER_KEY from the environment or from .env in this folder
    python make_calc_set.py --topics topics_calc.txt --per-topic 15   # calc_problems.jsonl + calc_eval_problems.jsonl
    python make_fast_set.py --problems calc_problems.jsonl --out fast_train.jsonl            # the model being trained
    python make_fast_set.py --problems calc_eval_problems.jsonl --out fast_eval.jsonl        # solves them

  1. the teacher writes problems on a topic (text only, thinking off);
  2. in a separate request, thinking on, it turns one problem into a few lines of Python, and this script
     computes them (arithmetic and math functions only, nothing else is executed).

The solutions come from make_fast_set.py: the student solves each problem with thinking on, and an answer is
kept when it lands on the number the teacher's code gave. Two models then agree on every kept example. A
misconception both hold still gets through: read a sample before training.

Measured on 108 problems with Qwen3.8-27B (2026-12-21): code written with thinking off gave the same number as
code written with thinking on in 54 of 75 cases, so thinking stays on here (--code-tokens is its limit).

The problem texts are the teacher's and the solutions are the student's. Do not add problems written by a model
whose terms forbid training on its output; the Claude usage policy is one that does.

Whole topics are held out for the eval file, so the held-out loss is read on problems of a kind the student did
not train on. --exclude drops problems that resemble a benchmark question.

Standard library only. Re-running continues where the files stop. Rejected problems and the reason are in
calc_rejected.jsonl.
"""
import argparse
import ast
import json
import math
import operator
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from make_distill_set import chat

HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()
BATCH = 5           # problems per request: more in one go repeat each other

WRITE = """Write {n} distinct calculation problems on the topic: {topic}.

Each problem:
- is what a practising engineer would really have to work out, and has one numeric answer;
- needs at least three calculations that build on each other and combines two or more physical relations. A problem
  that a single formula answers, or that only restates a given number, is not acceptable;
- does not quote a formula, name the method or define a standard quantity: choosing them is part of the work;
- states every number, unit, material constant and simplifying assumption it needs, so that two experts get the same
  result, and claims nothing that is physically wrong;
- uses realistic values, and differs from the others in what is asked, not only in the numbers;
- is plain text: no LaTeX, no headings, no figure to look at, no request to round the result;
- ends with a sentence, in your own words and different each time, that names the unit and asks for the working,
  with a last line that reads Result: <number> <unit>
{used}
Reply with a JSON list and nothing else. Each element is an object with the keys
"question": the full problem text including that last sentence;
"unit": the unit of the answer.
Do not solve the problems."""

CODE = """Turn this problem into Python that computes its answer.

{question}

Use only assignments, arithmetic and functions of the math module: no loops, no functions, no print, no comments.
Assign the final value, in the unit the problem asks for, to the variable result.
If the problem lacks data, has no single answer, or states something physically wrong, reply with the word UNSOLVABLE.
Otherwise reply with one ```python block and nothing else."""

NUMBER = r"[-+\u2212]?\d[\d,]*(?:\.\d+)?(?:\s*(?:[eE]|[x*\u00d7]\s*10\^?|\\times\s*10\^?)\s*\{?[-+\u2212]?\d+\}?)?"


# ── the teacher's code, without running Python on it ─────────────────────────
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
FUNCS = {n: getattr(math, n) for n in dir(math) if callable(getattr(math, n)) and not n.startswith("_")
         and n not in ("factorial", "comb", "perm", "prod", "fsum", "dist", "sumprod", "gcd", "lcm", "isqrt")}
FUNCS.update(abs=abs, min=min, max=max, round=round, float=float)
CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf}


def compute(code):
    """Value of `result` after the assignments in `code`. Anything but arithmetic raises ValueError."""
    names = {}

    def ev(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return float(n.value)                       # floats only: no huge integers
        if isinstance(n, ast.Name):
            if n.id in names:
                return names[n.id]
            if n.id in CONSTS:
                return CONSTS[n.id]
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "math" and n.attr in CONSTS:
            return CONSTS[n.attr]
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        if isinstance(n, ast.Call) and not n.keywords:
            f = n.func
            name = f.id if isinstance(f, ast.Name) else f.attr if (
                isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "math") else None
            if name in FUNCS:
                args = [ev(a) for a in n.args]
                return FUNCS[name](args[0], int(args[1])) if name == "round" and len(args) == 2 else FUNCS[name](*args)
        raise ValueError(f"not allowed: {type(n).__name__}")

    for node in ast.parse(code).body:
        if isinstance(node, ast.Import) and all(a.name == "math" and not a.asname for a in node.names):
            continue
        if isinstance(node, ast.ImportFrom) and node.module == "math" and not any(a.asname for a in node.names):
            continue
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            raise ValueError(f"not allowed: {type(node).__name__}")
        names[node.targets[0].id] = ev(node.value)
    value = names.get("result")
    if isinstance(value, complex) or value is None or not math.isfinite(value) or value == 0:
        raise ValueError("no usable result")
    return float(value)


# ── reading what the teacher wrote ───────────────────────────────────────────
def to_float(s):
    s = s.replace(",", "").replace("\u2212", "-").replace("{", "").replace("}", "")
    s = re.sub(r"\s*(?:\\times|[x*\u00d7])\s*10\^?\s*", "e", s)
    try:
        return float(re.sub(r"\s", "", s))
    except ValueError:
        return None


def read_result(text, fmt):
    """The number the answer commits to, or None when it does not follow the requested format."""
    text = text.strip()
    if fmt == "bare":
        if len(text) > 40 or "\n" in text:
            return None
        m = re.match(rf"[$*\s]*({NUMBER})", text)
    else:
        last = text.splitlines()[-1] if text else ""
        m = re.match(rf"[$*\s]*Result:?[$*\s:]*({NUMBER})", last, re.I)
    return to_float(m.group(1)) if m else None


def runs(text):
    """Five-word runs with the numbers masked: how alike two problems are, whatever their values."""
    w = re.sub(r"\d[\d.,]*", "#", text.lower()).split()
    return {tuple(w[i:i + 5]) for i in range(len(w) - 4)}


def alike(a, b):
    return len(a & b) / max(1, min(len(a), len(b)))


def parse_problems(text):
    m = re.search(r"\[.*\]", text, re.S)
    try:
        rows = json.loads(m.group(0), strict=False)
    except (AttributeError, ValueError):
        return []
    return [{"question": r["question"].strip(), "unit": r["unit"].strip()} for r in rows if isinstance(r, dict)
            and all(isinstance(r.get(k), str) and r[k].strip() for k in ("question", "unit"))]


# ── the work ─────────────────────────────────────────────────────────────────
def write_batch(args, topic, n, used):
    note = ""
    if used:
        note = "\nAlready written, do not repeat the idea:\n" + "\n".join(f"- {q[:160]}" for q in used[-12:]) + "\n"
    text, _, finish, _ = chat(args, [{"role": "user", "content": WRITE.format(n=n, topic=topic, used=note)}],
                              False, 4000, 0.8)
    rows = [] if finish == "length" else parse_problems(text)[:n]
    return rows, "" if rows else "batch_cut" if finish == "length" else "batch_unreadable"


def code_for(args, question):
    """(code, None) or (None, status). Its own request, so the code does not lean on a written solution."""
    text, _, finish, _ = chat(args, [{"role": "user", "content": CODE.format(question=question)}],
                              True, args.code_tokens, 0.6)
    if finish == "length":
        return None, "code_too_long"
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return (m.group(1), None) if m else (None, "unsolvable" if "UNSOLVABLE" in text else "code_failed")


def check(args, p):
    """(status, row or None, details). `p` is one problem as the teacher wrote it."""
    if not re.search(r"result\s*:", p["question"], re.I):
        return "format_unclear", None, {}
    try:
        code, status = code_for(args, p["question"])
    except Exception as e:
        print(f"  error: {repr(e)[:120]}", flush=True)
        return "error", None, {}
    if status:
        return status, None, {}
    try:
        gold = compute(code)
    except (ValueError, SyntaxError, ArithmeticError, TypeError, RecursionError) as e:
        return "code_failed", None, {"why": str(e)[:120], "code": code}
    return "kept", dict(question=p["question"], topic=p["topic"], gold=gold, unit=p["unit"], format="line", code=code), {}


def load_env(path):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    load_env(HERE / ".env")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topics", default=str(HERE / "topics_calc.txt"), help="one topic per line; # starts a comment")
    ap.add_argument("--per-topic", type=int, default=15, help="problems wanted per topic")
    ap.add_argument("--limit-topics", type=int, help="only the first N training topics (a trial run)")
    ap.add_argument("--eval-topics", type=int, default=4, help="topics held out whole for --eval-out")
    ap.add_argument("--eval-per-topic", type=int, default=8)
    ap.add_argument("--out", default="calc_problems.jsonl")
    ap.add_argument("--eval-out", default="calc_eval_problems.jsonl")
    ap.add_argument("--rejected", default="calc_rejected.jsonl")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="JSONL",
                    help="benchmark items (field question): problems that resemble one are dropped")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--url", default=os.getenv("TEACHER_URL"))
    ap.add_argument("--key", default=os.getenv("TEACHER_KEY") or "")
    ap.add_argument("--model", default="assistant")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "xhigh"],
                    help="reasoning_effort for the code request")
    ap.add_argument("--code-tokens", type=int, default=8000, help="limit for thinking + code; 4000 cut 28 of 78")
    ap.add_argument("--concurrency", type=int, default=4, help="topics worked on at once = requests in flight")
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()
    if not args.url:
        sys.exit("set TEACHER_URL (environment, .env in this folder, or --url)")

    topics = [x.strip() for x in open(args.topics, encoding="utf-8") if x.strip() and not x.startswith("#")]
    held = set(random.Random(args.seed).sample(topics, min(args.eval_topics, len(topics) - 1)))
    training = [x for x in topics if x not in held][:args.limit_topics]
    print(f"{len(training)} training topics, held out: {sorted(held)}")

    taken = [runs(r["question"]) for path in args.exclude for r in read_jsonl(path)]
    print(f"{len(taken)} benchmark questions to stay away from" if taken else "no --exclude: nothing keeps benchmark look-alikes out")
    kept = {x: [] for x in topics}
    for r in read_jsonl(args.out) + read_jsonl(args.eval_out):
        kept.setdefault(r["topic"], []).append(r["question"])
    stats = {}
    files = {k: open(p, "a", encoding="utf-8") for k, p in (("train", args.out), ("eval", args.eval_out), ("rej", args.rejected))}

    def one_topic(topic):
        want = args.eval_per_topic if topic in held else args.per_topic
        used = list(kept[topic])
        for _ in range(3 * -(-want // BATCH)):          # give up on a topic the teacher cannot do
            if len(kept[topic]) >= want:
                break
            try:
                batch, why = write_batch(args, topic, BATCH, used)
            except Exception as e:
                print(f"  error on {topic!r}: {repr(e)[:120]}", flush=True)
                batch, why = [], "error"
            if why:
                with LOCK:
                    stats[why] = stats.get(why, 0) + 1
            for p in batch:
                if len(kept[topic]) >= want:
                    break
                p["topic"], mine = topic, runs(p["question"])
                if any(alike(mine, b) > 0.35 for b in taken):
                    status, row, info = "like_benchmark", None, {}
                elif any(alike(mine, runs(q)) > 0.6 for q in used):
                    status, row, info = "duplicate", None, {}
                else:
                    status, row, info = check(args, p)
                used.append(p["question"])
                with LOCK:
                    stats[status] = stats.get(status, 0) + 1
                    if row:
                        kept[topic].append(row["question"])
                    f = files["rej"] if not row else files["eval" if topic in held else "train"]
                    f.write(json.dumps(row or {"status": status, **p, **info}, ensure_ascii=False) + "\n")
                    f.flush()
        with LOCK:
            print(f"[{topic[:50]}] {len(kept[topic])}/{want} | all: {stats}", flush=True)

    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(one_topic, training + sorted(held)))
    for f in files.values():
        f.close()
    print(f"done: {stats}")


if __name__ == "__main__":
    main()
