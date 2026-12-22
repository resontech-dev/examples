"""Training examples for the no-thinking mode, written by the model that will be trained (the student).

    # STUDENT_URL and STUDENT_KEY from the environment or from .env in this folder: the stock Qwen3-8B
    python make_fast_set.py --problems calc_problems.jsonl --out fast_train.jsonl
    python build_shards.py --domain fast_train.jsonl --replay general.jsonl

The stock Qwen3-8B solves engineering problems well with thinking on (89 % on engineering_numeric,
2026-12-20) and much worse with thinking off (61 %), but thinking costs about 10,000 tokens a problem.
This script turns the first into training data for the second:

  1. the student solves each problem from make_calc_set.py with thinking ON;
  2. the answer is kept when its last line gives the number the teacher's code computed, and when it
     shows the working: a bare number would teach the model to guess;
  3. the thinking is thrown away. build_shards.py and the trainer read an example without "reasoning"
     as a no-thinking one, so the model learns to write that worked solution straight away.

The examples are short (a few hundred tokens), so nothing has to be cut to fit a 16 GB card.

--direct N also asks each problem N times with thinking OFF and stores how often that was right
(direct_ok). It shows how much there is to gain on these problems before any training is done.

Standard library only. Re-running continues where the files stop; failed requests are tried again.
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from make_calc_set import NUMBER, load_env, read_jsonl, read_result, to_float

# Seen by the student only while it solves, not stored: Qwen3 likes to end on \boxed{} whatever the question asks.
HINT = ("Show the working in the final answer. The very last line must be plain text in the form the question asks for, "
        "Result: <number> <unit>, with no LaTeX and no \\boxed.")
BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*(" + NUMBER + ")")

HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()


def ask(args, question, thinking):
    """(answer, thinking text, finish reason, tokens). Streamed: a thinking answer can take minutes,
    and a proxy in front of the model may drop a request that stays silent that long."""
    sampling = dict(temperature=0.6, top_p=0.95) if thinking else dict(temperature=0.7, top_p=0.8)   # Qwen3 model card
    body = {"model": args.model, "top_k": 20, **sampling,
            "messages": ([{"role": "system", "content": HINT}] if thinking else []) + [{"role": "user", "content": question}],
            "max_tokens": args.max_tokens if thinking else 3000, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": thinking}}
    req = urllib.request.Request(args.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {args.key}",
                                  "X-API-Key": args.key})
    text, thought, finish, tokens = [], [], None, 0
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("error"):
                raise RuntimeError(str(d["error"])[:200])
            tokens = (d.get("usage") or {}).get("completion_tokens") or tokens
            for c in d.get("choices") or []:
                delta = c.get("delta") or {}
                text.append(delta.get("content") or "")
                thought.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
                finish = c.get("finish_reason") or finish
    if finish is None:
        raise RuntimeError("the stream ended early")
    return "".join(text).strip(), "".join(thought).strip(), finish, tokens


def number_in(text, p):
    """The number an answer gives, also when it ignores the requested last line and puts it in a box."""
    value = read_result(text, p["format"])
    boxed = BOXED.findall(text)
    return value if value is not None or not boxed else to_float(boxed[-1])


def right(text, p, tolerance):
    value = number_in(text, p)
    return value is not None and abs(value - p["gold"]) <= tolerance * abs(p["gold"])


def judge(text, finish, p, args):
    """'kept' or the reason an answer cannot be a training example."""
    if finish == "length":
        return "thinking_cut"
    if "<think>" in text or "</think>" in text:
        return "thinking_in_answer"
    if number_in(text, p) is None:
        return "no_number"
    if not right(text, p, args.tolerance):
        return "wrong"
    if read_result(text, p["format"]) is None:
        return "bad_format"                             # the number is right, the last line is not as asked
    if len(text) < args.min_chars or text.count("=") < 3:
        return "no_working"
    return "kept"


def solve(args, p):
    """(status, row). An answer is retried when it failed, up to --tries."""
    seen = []
    for _ in range(args.tries):
        t = time.time()
        text, thought, finish, tokens = ask(args, p["question"], True)
        status = judge(text, finish, p, args)
        seen.append({"status": status, "tokens": tokens, "seconds": round(time.time() - t),
                     "value": number_in(text, p)})
        if status == "kept":
            break
    row = dict(question=p["question"], topic=p["topic"], gold=p["gold"], unit=p.get("unit"), format=p["format"],
               tries=seen)
    if args.direct:
        row["direct_ok"] = sum(right(ask(args, p["question"], False)[0], p, args.tolerance)
                               for _ in range(args.direct)) / args.direct
    if status == "kept":
        row["answer"] = text
    else:
        row.update(status=status, answer_end=text[-400:], code=p.get("code"))
    return status, row


def main():
    load_env(HERE / ".env")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", nargs="+", required=True, metavar="JSONL", help="from make_calc_set.py")
    ap.add_argument("--out", default="fast_train.jsonl")
    ap.add_argument("--rejected", help="default: <out>_rejected.jsonl")
    ap.add_argument("--tries", type=int, default=2, help="attempts with thinking per problem")
    ap.add_argument("--direct", type=int, default=0, metavar="N", help="also measure N answers without thinking")
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--min-chars", type=int, default=300, help="drop answers shorter than this: no working shown")
    ap.add_argument("--url", default=os.getenv("STUDENT_URL"))
    ap.add_argument("--key", default=os.getenv("STUDENT_KEY") or "")
    ap.add_argument("--model", default="assistant")
    ap.add_argument("--max-tokens", type=int, default=15000, help="thinking + answer; the serving job has 16k of context")
    ap.add_argument("--concurrency", type=int, default=4, help="the serving job's max_num_seqs")
    ap.add_argument("--timeout", type=int, default=300, help="seconds without a single new token")
    args = ap.parse_args()
    if not args.url:
        sys.exit("set STUDENT_URL (environment, .env in this folder, or --url)")
    args.rejected = args.rejected or re.sub(r"(\.jsonl)?$", "_rejected.jsonl", args.out, count=1)

    done = {r["question"] for r in read_jsonl(args.out) + read_jsonl(args.rejected)}
    todo, bare = [], 0
    for path in args.problems:
        for p in read_jsonl(path):
            if p["format"] != "line":                   # "only the number": there is no working to learn from
                bare += 1
            elif p["question"] not in done:
                done.add(p["question"])
                todo.append(p)
    print(f"{len(todo)} problems to solve" + (f", {bare} skipped: they ask for the number alone" if bare else ""), flush=True)
    stats, first, tokens, direct, t0 = {}, 0, [], [], time.time()

    def work(p):
        nonlocal first
        try:
            status, row = solve(args, p)
        except Exception as e:                          # not written down, so the next run tries it again
            status, row = "error", None
            print(f"  error: {repr(e)[:160]}", flush=True)
        with LOCK:
            stats[status] = stats.get(status, 0) + 1
            if row:
                first += row["tries"][0]["status"] == "kept"
                tokens.extend(x["tokens"] for x in row["tries"])
                if "direct_ok" in row:
                    direct.append(row["direct_ok"])
                with open(args.out if status == "kept" else args.rejected, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n = sum(stats.values())
            if n % 5 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} {stats} {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(work, todo))
    n = len(todo) - stats.get("error", 0)
    if n:
        tokens.sort()
        print(f"kept {stats.get('kept', 0)} of {n}; usable at the first try {first / n:.0%}; "
              f"tokens per thinking answer: median {tokens[len(tokens) // 2]}, max {tokens[-1]}")
    if direct:
        print(f"right without thinking: {sum(direct) / len(direct):.0%} of answers (what training should raise)")


if __name__ == "__main__":
    main()
