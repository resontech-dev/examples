"""
Ask the stock Qwen3-8B and its adapters from one endpoint.

"assistant" is the base; "assistant:<name>" is the base with adapter <name>. The serve log prints the
names at the first adapter request ("[adapters] ready: ...").

Run
---
    pip install openai python-dotenv
    python predict.py --compare skill                  # boot check: base and adapter, same question, temperature 0
    python predict.py --adapter skill "Your question"  # one answer from the adapter, thinking on
    python predict.py --no-think "Your question"       # the base, thinking off
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

try:
    from openai import APIConnectionError, APIStatusError, OpenAI
except ImportError:
    sys.exit("[predict] The openai package is required: pip install openai")

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

DEFAULT_PROMPT = (
    "A 12 V DC motor draws 4 A at no load and 18 A at stall. Estimate its winding resistance and "
    "the current at half the stall torque, and say which assumptions the estimate rests on."
)


def _required(name: str) -> str:
    value = os.getenv(name)
    if not value:
        sys.exit(f"[predict] Missing required env var: {name} (see submit.py output)")
    return value


def _client() -> OpenAI:
    base = _required("RESON_INFERENCE_URL").strip().rstrip("/")
    for tail in ("/chat/completions", "/v1", "/predict"):    # the job page shows the full path
        base = base.removesuffix(tail)
    key = _required("RESON_INFERENCE_API_KEY")
    return OpenAI(
        base_url=f"{base}/v1",
        api_key=key,                             # → Authorization: Bearer (vLLM layer)
        default_headers={"X-API-Key": key},      # → platform serve-proxy layer
        timeout=float(os.getenv("PREDICT_TIMEOUT", "600")),
    )


def ask(client: OpenAI, model: str, question: str, think: bool, greedy: bool = False) -> dict:
    t0 = time.time()
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": question}],
            max_tokens=int(os.getenv("MAX_TOKENS", "6000" if think else "1500")),
            temperature=0.0 if greedy else float(os.getenv("TEMPERATURE", "0.6" if think else "0.7")),
            top_p=0.95 if think else 0.8,
            # Qwen3 card: 1.5 for quantized checkpoints, against endless repetition.
            presence_penalty=float(os.getenv("PRESENCE_PENALTY", "1.5")),
            extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": think}},
        )
    except APIConnectionError as exc:
        sys.exit(f"[predict] Cannot reach {client.base_url}: deployment not RUNNING yet, or URL wrong: {exc}")
    except APIStatusError as exc:
        if exc.status_code in (401, 403):
            sys.exit(f"[predict] {exc.status_code}: use the job's predict key from submit.py, not the platform rsk_ key.")
        sys.exit(f"[predict] {model}: {exc.status_code} {exc.message}")
    msg = resp.choices[0].message
    return {
        "model": model,
        "reasoning": getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or "",
        "answer": msg.content or "",
        "finish_reason": resp.choices[0].finish_reason,
        "completion_tokens": resp.usage.completion_tokens if resp.usage else None,
        "seconds": round(time.time() - t0, 1),
    }


def show(row: dict, with_reasoning: bool) -> None:
    print(f"[{row['model']}]")
    if row["reasoning"]:
        if with_reasoning:
            print("[reasoning]\n" + row["reasoning"].strip() + "\n")
        else:
            print(f"[reasoning: {len(row['reasoning'])} chars, --show-reasoning to print]")
    print(row["answer"].strip())
    cut = "  (cut by max_tokens)" if row["finish_reason"] == "length" else ""
    tps = f", {row['completion_tokens'] / row['seconds']:.0f} tok/s" if row["completion_tokens"] and row["seconds"] else ""
    print(f"[predict] {row['completion_tokens']} tokens in {row['seconds']} s{tps}{cut}")
    print("─" * 72)


def _flag_value(argv: list, flag: str) -> str | None:
    if flag not in argv:
        return None
    i = argv.index(flag)
    if i + 1 >= len(argv):
        sys.exit(f"[predict] {flag} needs an adapter name")
    return argv[i + 1]


def main() -> None:
    argv = sys.argv[1:]
    think = "--no-think" not in argv
    with_reasoning = "--show-reasoning" in argv
    adapter = _flag_value(argv, "--adapter")
    compare = _flag_value(argv, "--compare")
    skip = {argv.index(f) + 1 for f in ("--adapter", "--compare") if f in argv}
    positional = [a for i, a in enumerate(argv) if not a.startswith("--") and i not in skip]
    question = positional[0] if positional else DEFAULT_PROMPT
    client = _client()

    if compare:
        # Thinking off and temperature 0: the two answers differ only if the adapter is applied.
        print(f"[predict] base vs assistant:{compare}, thinking off, temperature 0\n" + "─" * 72)
        rows = [ask(client, m, question, think=False, greedy=True) for m in ("assistant", f"assistant:{compare}")]
        for row in rows:
            show(row, with_reasoning)
        same = rows[0]["answer"].strip() == rows[1]["answer"].strip()
        print("[predict] SAME answers: the adapter had no effect, check the serve log" if same
              else "[predict] answers differ: the adapter is applied")
        return

    model = f"assistant:{adapter}" if adapter else "assistant"
    print(f"[predict] model {model!r}, thinking {'on' if think else 'off'}\n" + "─" * 72)
    show(ask(client, model, question, think), with_reasoning)


if __name__ == "__main__":
    main()
