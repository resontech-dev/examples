"""One table from the worker logs of several runs.

    python compare_runs.py one=logs/one.txt two=logs/two_w0.txt,logs/two_w1.txt

name=log[,log...]: all workers of one run together. Standard library only.
"""
import json
import math
import re
import sys


def read(paths):
    rounds, tests = [], {}
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read().replace('\\"', '"')            # the log repeats every line as JSON
        mine = {}
        for m in re.finditer(r"ROUNDS (\{[^{}]*\})", text):
            row = json.loads(m.group(1))
            mine[row["round"]] = row
        if not mine:
            sys.exit(f"{path}: no ROUNDS lines, is this a worker log of this job?")
        rounds.append(mine)
        for m in re.finditer(r"TESTBITS round=(\d+) n=(\d+) ([0-9a-f]+)", text):
            r, n = int(m.group(1)), int(m.group(2))
            flags = bin(int(m.group(3), 16))[3:]
            assert len(flags) == n
            tests.setdefault(r, set()).add(flags)
    return rounds, tests


def sign_test(a, b):
    """Two-sided exact McNemar: only questions that one run got right and the other wrong count."""
    won = sum(x == "1" and y == "0" for x, y in zip(a, b))
    lost = sum(x == "0" and y == "1" for x, y in zip(a, b))
    n, k = won + lost, min(won, lost)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return won, lost, p


def main():
    if len(sys.argv) < 2 or any("=" not in a for a in sys.argv[1:]):
        sys.exit(__doc__)
    final = {}
    print("| run | workers | examples | test before | test after | training time | tokens/s per worker | peak GPU |")
    print("|---|---|---|---|---|---|---|---|")
    for arg in sys.argv[1:]:
        name, _, files = arg.partition("=")
        rounds, tests = read(files.split(","))
        first, last = min(tests), max(tests)
        for r, versions in tests.items():
            # Workers score the same averaged model; different cards may still flip a borderline answer.
            if len(versions) > 1:
                a, b = sorted(versions)[:2]
                print(f"<!-- {name}: workers disagree on {sum(x != y for x, y in zip(a, b))} questions in round {r} -->")
        base, done = sorted(tests[first])[0], sorted(tests[last])[0]
        final[name] = done
        seconds = max(sum(r["train_seconds"] for r in w.values()) for w in rounds)     # rounds wait for the slowest
        speed = [r["tokens_per_s"] for w in rounds for r in w.values() if r["tokens_per_s"]]
        peaks = [r["peak_gib"] for w in rounds for r in w.values() if r["peak_gib"]]
        print(f"| {name} | {len(rounds)} | {sum(r['examples'] for w in rounds for r in w.values())} "
              f"| {100 * base.count('1') / len(base):.1f} % | {100 * done.count('1') / len(done):.1f} % "
              f"| {seconds / 60:.1f} min | {sum(speed) / len(speed):.0f} | {max(peaks):.1f} GiB |" if peaks else
              f"| {name} | {len(rounds)} | {sum(r['examples'] for w in rounds for r in w.values())} "
              f"| {100 * base.count('1') / len(base):.1f} % | {100 * done.count('1') / len(done):.1f} % "
              f"| {seconds / 60:.1f} min | {sum(speed) / len(speed):.0f} | - |")
        won, lost, p = sign_test(done, base)
        print(f"<!-- {name} against its own base: {won} questions gained, {lost} lost, p = {p:.2g} -->")
    names = list(final)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if len(final[a]) != len(final[b]):
                print(f"\n{a} and {b} were tested on different questions: no comparison")
                continue
            won, lost, p = sign_test(final[a], final[b])
            print(f"\n{a} against {b}: {won} questions only {a} got right, {lost} only {b}; p = {p:.2g} "
                  + ("(a real difference)" if p < 0.05 else "(not distinguishable on this test)"))


if __name__ == "__main__":
    main()
