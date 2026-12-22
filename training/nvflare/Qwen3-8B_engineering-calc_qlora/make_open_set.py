"""Training examples for the no-thinking mode from open problems with human answers.

    # TEACHER_URL and TEACHER_KEY from the environment or from .env in this folder
    python make_open_set.py --out-dir data_open --exclude <benchmark items.jsonl> ...
    python build_shards.py --domain data_open/train.jsonl --eval data_open/eval.jsonl --replay general_direct.jsonl

  1. takes the calculation problems of TIGER-Lab/WebInstruct-verified (university physics, one numeric answer
     that a person wrote on the source page) and keeps the engineering-like ones that need no figure and ask
     for one thing;
  2. the teacher solves each with thinking OFF: a worked solution of a few hundred tokens, short enough for a
     16 GB card;
  3. the example is kept when the solution lands within 1 % of the human answer.

Why not problems written by the teacher: of 50 such problems 22 passed a two-model check and only 14 of them were
sound when read by hand (2026-12-21). Here a person and a model have to agree, on a problem a person wrote.

Half of the questions get a sentence asking for a certain last line, in many wordings, the other half are left as
they are. The sentences are the teacher's own (formats.json): a single wording would teach the model one habit.

About one problem in eleven goes to eval.jsonl and is never trained on. rejected.jsonl says why a problem was dropped.

Rights: the dataset card says Apache-2.0, but the problems were collected from public web pages. Check that before
a model trained on them is sold.

Standard library only. Re-running continues where the files stop.
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from make_calc_set import NUMBER, alike, load_env, read_jsonl, runs, to_float
from make_distill_set import chat

HERE = Path(__file__).resolve().parent
LOCK = threading.Lock()
DATASET = "TIGER-Lab/WebInstruct-verified"
WHERE = ["\"category\"='Physics' AND \"answer_type\"='Float' AND \"difficulty\"='University'",
         "\"category\"='Engineering' AND \"answer_type\"='Float'"]

AREAS = {       # the first area with a match names the topic
    "electrical": r"circuit|resistor|capacitor|inductor|transformer|voltage source|power supply|generator|transmission line|"
                  r"amplifier|impedance|diode|solenoid|wire|battery|rms",
    "thermal": r"heat (transfer|exchanger|pump|engine|loss|flux|sink)|thermal|conductivity|convection|insulat|refrigerat|"
               r"turbine|compressor|boiler|condenser|steam|Rankine|Brayton|Carnot|Otto|Diesel|entropy|enthalpy|adiabatic|"
               r"isentropic|piston|ideal gas|air conditioner|specific heat",
    "fluids": r"pipe|pump|nozzle|viscosity|Reynolds|Bernoulli|flow rate|hydraulic|manometer|venturi|drag|gauge pressure|"
              r"buoyan|fluid|reservoir|dam\b|wind tunnel",
    "mechanics": r"\bbeam\b(?! of (light|electron|proton|particle))|shaft|truss|stress|strain|modulus|bolt|weld|rivet|torque|"
                 r"gear|bearing|flywheel|pulley|crane|cable|column|yield strength|spring|damp|vibrat|moment of inertia|"
                 r"cantilever|hinge|brake|clutch|friction|angular (velocity|acceleration|speed)|elevator|truck|\bcar\b",
    "signals and waves": r"antenna|radar|microwave|bandwidth|decibel|\bdB\b|satellite|lens|diffraction|laser|sound level",
}
NO_GOOD = re.compile(r"figure|diagram|sketch|\bshown\b|picture|\bgraph\b|\btable\b|appendix|attached|previous (problem|part|question)|"
                     r"part \(?[a-d1-4]\b|https?:|\bimg\b|multiple choice|which of the following|\bfollowing (data|values)", re.I)
LOOKUP = re.compile(r"saturated|superheated|\bR-?\d{2,3}a?\b|refrigerant|psychrometric|relative humidity|quality of|\bsteam\b", re.I)
GIVEN_AWAY = re.compile(r"\b(solution|answer|ans)\s*[:=]", re.I)
PARTS = re.compile(r"(^|[\s(])(\(?[a-d]\)|\(?i{1,3}\)|[a-d]\.\s|[1-4]\)\s)")
DOUBT = re.compile(r"\bwait\b|\bhmm\b|let me re|let's re|re-?(check|read|evaluat|calculat|examin)|typo|not (provided|given|shown|specified)|"
                   r"\bmissing\b|\bfigure\b|ambiguous|(intended|expected|textbook) (answer|solution)|contradict|inconsisten|"
                   r"I (made|apolog)|correction:|(standard|classic|common|typical|original|well-known) (textbook )?(problem|version|question)|"
                   r"assum\w+ (that )?(the )?(pipes?|areas?|diameters?|dimensions?) [^.]{0,40}(same|equal|identical)", re.I)

FORMATS = """Write 40 different ways in which a person could end a calculation question by asking for the final answer on a
separate last line in a fixed form. Each is one sentence addressed to an assistant. Vary the length, the tone and the
label: for example some ask for a label such as "Answer", some for "Result", "Final value", "Solution" or other labels,
each followed by a colon, then the number and the unit. The sentence must contain the label exactly as it should appear,
with the colon. It must not contain an example value or a particular unit: write a placeholder such as <number> <unit>,
or describe in words what comes after the label.
Reply with a JSON list and nothing else. Each element: {"sentence": "...", "label": "the label without the colon"}"""


# ── the problems ─────────────────────────────────────────────────────────────
def fetch(where):
    """All rows of the dataset that match, 100 at a time, from the Hugging Face dataset server. It slows down callers
    that ask in parallel, so this goes page by page."""
    def page(offset):
        q = urllib.parse.urlencode(dict(dataset=DATASET, config="default", split="train", where=where, offset=offset, length=100))
        for attempt in range(6):
            try:
                with urllib.request.urlopen("https://datasets-server.huggingface.co/filter?" + q, timeout=60) as r:
                    return json.load(r)
            except Exception as e:
                error = e
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"offset {offset}: {error!r}")
    first = page(0)
    rest = [page(offset) for offset in range(100, first["num_rows_total"], 100)]
    return [r["row"] for d in [first] + rest for r in d["rows"]]


def clean(q):
    q = re.sub(r"\{eq\}(.*?)\{/eq\}", lambda m: f"${m.group(1).strip()}$" if m.group(1).strip() else "", q, flags=re.S)
    q = re.sub(r"\{eq\}|\{/eq\}|\\displaystyle\s*|\\rm\b\s*(?!\{)", "", q)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", re.sub(r" *\n *", "\n", q))).strip()


def area(q):
    return next((k for k, pattern in AREAS.items() if re.search(pattern, q, re.I)), None)


def human_number(answer):
    m = re.search(NUMBER, answer)
    return to_float(m.group(0)) if m else None


def usable(q, answer):
    """None when the problem can be used, or the reason why not."""
    if not 80 <= len(q) <= 1200:
        return "length"
    if NO_GOOD.search(q):
        return "needs_figure_or_table"
    if LOOKUP.search(q):
        return "needs_property_tables"                  # recalled table values cannot be learned from a few examples
    if GIVEN_AWAY.search(q):
        return "answer_in_question"
    if PARTS.search(q) or q.count("?") > 1:
        return "several_questions"
    if not area(q):
        return "not_engineering"
    if not human_number(answer):
        return "no_human_number"
    return None


# ── one example ──────────────────────────────────────────────────────────────
def numbers_at_end(text, label):
    """The numbers the answer may be committing to: the labelled last line, or a box and the last two lines."""
    lines = [x for x in text.splitlines() if x.strip()]
    if label:
        m = re.match(rf"[\s*_#>$]*{re.escape(label)}\s*[*_]*\s*:[\s*_$]*({NUMBER})", lines[-1] if lines else "", re.I)
        return [to_float(m.group(1))] if m else []
    tail = re.findall(r"\\boxed\{(.*)\}", text)[-1:] + lines[-2:]
    return [x for x in (to_float(n) for part in tail for n in re.findall(NUMBER, part)) if x is not None]


def solve(args, p):
    prompt = p["question"] + (("\n\n" if p["blank_line"] else " ") + p["format"]["sentence"] if p["format"] else "")
    status, text, tokens = "error", "", 0
    for temperature in (0.3, 0.7)[:args.tries]:
        text, _, finish, usage = chat(args, [{"role": "user", "content": prompt}], False, args.max_tokens, temperature)
        tokens = usage.get("completion_tokens", 0)
        found = numbers_at_end(text, p["format"] and p["format"]["label"])
        if finish == "length":
            status = "too_long"
        elif not found:
            status = "bad_format"
        elif not any(abs(x - p["human"]) <= args.tolerance * abs(p["human"]) for x in found):
            status = "differs_from_human"
        elif DOUBT.search(text):
            status = "doubts_itself"
        elif len(text) < 250 or text.count("=") < 2:
            status = "no_working"
        else:
            status = "kept"
            break
    row = dict(question=prompt, answer=text, topic=p["area"], human_answer=p["human_answer"], source_id=p["id"], tokens=tokens)
    return status, row


def main():
    load_env(HERE / ".env")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="data_open")
    ap.add_argument("--want", type=int, default=660, help="examples to keep, training and eval together")
    ap.add_argument("--limit", type=int, help="only the first N problems (a trial run)")
    ap.add_argument("--exclude", nargs="*", default=[], metavar="JSONL",
                    help="benchmark items (field question): problems that resemble one are dropped")
    ap.add_argument("--tries", type=int, default=2, choices=[1, 2])
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--max-tokens", type=int, default=1900, help="longest solution kept")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--url", default=os.getenv("TEACHER_URL"))
    ap.add_argument("--key", default=os.getenv("TEACHER_KEY") or "")
    ap.add_argument("--model", default="assistant")
    ap.add_argument("--effort", default="low", help="unused with thinking off; chat() expects it")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=240)
    args = ap.parse_args()
    if not args.url:
        sys.exit("set TEACHER_URL (environment, .env in this folder, or --url)")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    raw_path = out / "source_problems.jsonl"
    if not raw_path.exists():
        rows = [r for w in WHERE for r in fetch(w)]
        raw_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    raw = read_jsonl(raw_path)

    formats_path = out / "formats.json"
    if not formats_path.exists():
        text, _, _, _ = chat(args, [{"role": "user", "content": FORMATS}], False, 6000, 0.9)
        found = json.loads(re.search(r"\[.*\]", text, re.S).group(0), strict=False)
        good = [f for f in found if isinstance(f, dict) and f.get("label") and str(f["label"]) + ":" in str(f.get("sentence"))
                and not re.search(r"\d", f["sentence"])]
        if len(good) < 15:
            sys.exit(f"only {len(good)} usable format sentences, run again")
        formats_path.write_text(json.dumps(good, ensure_ascii=False, indent=1), encoding="utf-8")
    formats = json.loads(formats_path.read_text(encoding="utf-8"))

    taken = [runs(r["question"]) for path in args.exclude for r in read_jsonl(path)]
    why, picked, seen = {}, [], []
    for r in raw:
        q = clean(r["question"])
        reason = usable(q, r["answer"])
        mine = runs(q) if not reason else set()
        if not reason and any(alike(mine, b) > 0.35 for b in taken):
            reason = "like_benchmark"
        if not reason and any(alike(mine, b) > 0.6 for b in seen):
            reason = "duplicate"
        if reason:
            why[reason] = why.get(reason, 0) + 1
            continue
        seen.append(mine)
        rng = random.Random(f"{args.seed}:{r['id']}")             # the same choice on every run
        picked.append(dict(id=r["id"], question=q, human_answer=r["answer"], human=human_number(r["answer"]), area=area(q),
                           format=rng.choice(formats) if rng.random() < 0.5 else None, blank_line=rng.random() < 0.6))
    random.Random(args.seed).shuffle(picked)
    print(f"{len(raw)} source problems, {len(picked)} usable; dropped: {why}", flush=True)
    if not taken:
        print("no --exclude: nothing keeps benchmark look-alikes out")

    paths = {k: out / f"{k}.jsonl" for k in ("train", "eval", "rejected")}
    kept = sum(len(read_jsonl(paths[k])) for k in ("train", "eval"))
    done = {r["source_id"] for p in paths.values() for r in read_jsonl(p)}
    todo = [p for p in picked if p["id"] not in done][:args.limit]
    stats, tokens, t0 = {}, [], time.time()

    def work(p):
        nonlocal kept
        if kept >= args.want:
            return
        try:
            status, row = solve(args, p)
        except Exception as e:                                     # not written down, so the next run tries it again
            status, row = "error", None
            print(f"  error: {repr(e)[:140]}", flush=True)
        with LOCK:
            stats[status] = stats.get(status, 0) + 1
            if row:
                held = int(hashlib.sha1(p["id"].encode()).hexdigest(), 16) % 11 == 0
                name = "rejected" if status != "kept" else "eval" if held else "train"
                if status == "kept":
                    kept += 1
                    tokens.append(row["tokens"])
                else:
                    row["status"] = status
                with open(paths[name], "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n = sum(stats.values())
            if n % 50 == 0:
                print(f"{n} tried, {kept} kept in all, {time.time() - t0:.0f}s {stats}", flush=True)

    with ThreadPoolExecutor(args.concurrency) as pool:
        list(pool.map(work, todo))
    print(f"done in {time.time() - t0:.0f}s: {stats}; " + ", ".join(f"{k} {len(read_jsonl(p))}" for k, p in paths.items()))
    if tokens:
        tokens.sort()
        print(f"tokens per kept solution: median {tokens[len(tokens) // 2]}, max {tokens[-1]}")


if __name__ == "__main__":
    main()
