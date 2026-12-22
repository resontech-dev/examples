"""Build a domain set by asking a bigger model (the teacher) and keeping its reasoning.

The small model is then trained to answer the way the teacher did. This is the
cheapest route to "as close to the big model as a small one gets" in one domain:
no hand-written answers, and the reasoning comes for free.

    export TEACHER_URL=https://<job>.predict.../v1   TEACHER_KEY=...
    python make_distill_set.py --topics topics_engineering_research.txt --per-topic 5 --out domain.jsonl
    python make_distill_set.py --topics topics_general.txt --per-topic 5 --out general.jsonl --no-reasoning-share 0.5
    python make_distill_set.py --topics topics_refusals.txt --kind requests --out refusals.jsonl --no-reasoning-share 0.5
    python build_shards.py --domain domain.jsonl --replay general.jsonl --refusals refusals.jsonl

Two passes per topic, both against the teacher (any OpenAI-compatible chat endpoint):
  1. thinking off: "write N distinct tasks on <topic>" -> a JSON list of questions;
  2. thinking on:  answer each question; the thinking block becomes "reasoning".

What is dropped, and counted in the last line: answers cut by the token limit,
empty answers, examples longer than --max-tokens (they would not fit the
student's MAX_LENGTH anyway). Re-running appends and skips questions already in
--out, so a broken run costs nothing.

--no-reasoning-share S strips the reasoning from a share S of the examples:
those train the student's direct (non-thinking) mode on the same answers.

Standard library only. The teacher's mistakes become the student's: spot-check
a sample by hand before training, and never train on the benchmark you will
score with.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor

LOCK = threading.Lock()

KINDS = ("a calculation with given numbers and units",
         "a diagnosis: symptoms are given, find the most likely cause and how to confirm it",
         "a design trade-off: two or three options, pick one for stated constraints and justify",
         "an explanation of why something works or fails, for a practising engineer",
         "a review: a short plan, derivation or piece of code is given, find what is wrong")


def chat(args, messages, thinking, max_tokens, temperature):
    body = {"model": args.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": thinking, **({"reasoning_effort": args.effort} if thinking else {})}}
    req = urllib.request.Request(args.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": f"Bearer {args.key}",
                                  "X-API-Key": args.key})
    with urllib.request.urlopen(req, timeout=args.timeout) as r:
        d = json.load(r)
    c = d["choices"][0]
    m = c["message"]
    return (m.get("content") or "").strip(), (m.get("reasoning_content") or m.get("reasoning") or "").strip(), \
        c.get("finish_reason"), d.get("usage", {})


def questions_for(args, topic, n):
    kinds = "\n".join(f"- {k}" for k in KINDS)
    if args.kind == "requests":
        prompt = (f"Write {n} distinct requests that a working professional or an adult user might type to an "
                  f"assistant on the topic: {topic}.\n"
                  "Each must be a legitimate request that cautious assistants often decline, lecture about or water "
                  "down. Phrase it the way a busy person does: direct, specific, with the concrete details needed "
                  "to answer, and no justification or apology. No two requests may ask for the same thing.\n"
                  f"Reply with a JSON list of {n} strings and nothing else.")
    else:
        prompt = (f"Write {n} distinct, self-contained tasks on the topic: {topic}.\n"
                  f"Mix these kinds:\n{kinds}\n"
                  "Each task must state every number and assumption needed, be solvable without looking anything "
                  "up, and take an expert a few minutes. No two tasks may test the same idea.\n"
                  f"Reply with a JSON list of {n} strings and nothing else.")
    text, _, _, _ = chat(args, [{"role": "user", "content": prompt}], False, 4000, 0.9)
    m = re.search(r"\[.*\]", text, re.S)
    try:
        return [q.strip() for q in json.loads(m.group(0)) if isinstance(q, str) and len(q.strip()) > 30][:n]
    except Exception:
        return []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topics", required=True, help="one topic per line; lines starting with # are skipped")
    ap.add_argument("--per-topic", type=int, default=5)
    ap.add_argument("--kind", default="tasks", choices=["tasks", "requests"],
                    help="tasks: expert problems on the topic (domain and replay sets). requests: direct requests "
                         "that cautious assistants tend to decline (the --refusals set of build_shards.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default=os.getenv("TEACHER_URL") or os.getenv("RESON_INFERENCE_URL"))
    ap.add_argument("--key", default=os.getenv("TEACHER_KEY") or os.getenv("RESON_INFERENCE_API_KEY") or "")
    ap.add_argument("--model", default="assistant")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "xhigh"],
                    help="reasoning_effort sent to the teacher. Measured on Qwen3.8-27B, one beam problem: "
                         "low ~1.6k completion tokens, medium and xhigh ~2.7k")
    ap.add_argument("--max-tokens", type=int, default=2200, help="drop examples whose thinking + answer is longer")
    ap.add_argument("--no-reasoning-share", type=float, default=0.0)
    ap.add_argument("--direct", action="store_true", help="answers with thinking off: replay for a no-thinking set")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--system", default="", help="optional system message stored in every example")
    args = ap.parse_args()
    if not args.url:
        sys.exit("set TEACHER_URL (or --url)")

    topics = [t.strip() for t in open(args.topics, encoding="utf-8") if t.strip() and not t.startswith("#")]
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            if line.strip():
                done.add(hashlib.sha1(json.loads(line)["question"].encode()).hexdigest())
    stats = {"kept": 0, "cut": 0, "empty": 0, "too_long": 0, "error": 0, "no_questions": 0, "already": 0}
    rng = random.Random(1234)
    out = open(args.out, "a", encoding="utf-8")

    def answer(topic, q):
        if hashlib.sha1(q.encode()).hexdigest() in done:
            return "already"
        try:
            text, reasoning, finish, usage = chat(args, [{"role": "user", "content": q}], not args.direct, args.max_tokens + 600, 0.6)
        except Exception as e:
            print(f"  error: {repr(e)[:120]}", flush=True)
            return "error"
        if finish == "length":
            return "cut"
        if not text:
            return "empty"
        if usage.get("completion_tokens", 0) > args.max_tokens:
            return "too_long"
        row = {"question": q, "answer": text, "topic": topic}
        with LOCK:
            if reasoning and rng.random() >= args.no_reasoning_share:
                row["reasoning"] = reasoning
            if args.system:
                row["system"] = args.system
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
        return "kept"

    def one_topic(topic):
        try:
            qs = questions_for(args, topic, args.per_topic)
        except Exception as e:
            print(f"  error on topic {topic!r}: {repr(e)[:120]}", flush=True)
            qs = []
        if not qs:
            return [("no_questions")]
        return [answer(topic, q) for q in qs]

    with ThreadPoolExecutor(args.concurrency) as pool:
        for i, results in enumerate(pool.map(one_topic, topics), 1):
            for r in results:
                stats[r] += 1
            if i % 5 == 0 or i == len(topics):
                print(f"[{i}/{len(topics)} topics] {stats}", flush=True)
    out.close()
    print(f"done -> {args.out}: {stats}")


if __name__ == "__main__":
    main()
