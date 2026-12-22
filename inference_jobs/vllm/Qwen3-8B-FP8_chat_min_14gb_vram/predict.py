"""
Ask the stock Qwen3-8B the same questions as the fine-tuned one.

Thinking is on by default. The reasoning comes back in a separate field; --show-reasoning prints it.

Run
---
    pip install openai python-dotenv
    python predict.py                              # one engineering question
    python predict.py "Your question"
    python predict.py --no-think "Your question"   # answer without thinking
    python predict.py --probes                     # the training job's probes.jsonl, answers saved to answers/
"""
from __future__ import annotations

import json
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

PROBES = HERE.parents[2] / "training" / "nvflare" / "job_reasoning_sft_qwen3_8b" / "shards" / "probes.jsonl"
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


def _model(client: OpenAI) -> str:
    url = str(client.base_url)
    try:
        models = [m.id for m in client.models.list()]
    except APIConnectionError as exc:
        sys.exit(f"[predict] Cannot reach {url}: deployment not RUNNING yet, or URL wrong: {exc}")
    except APIStatusError as exc:
        if exc.status_code in (401, 403):
            sys.exit(f"[predict] {exc.status_code} from {url}: use the job's predict key from submit.py, "
                     "not the platform rsk_ key.")
        if exc.status_code == 404:
            sys.exit(f"[predict] 404 from {url}models: check RESON_INFERENCE_URL in .env")
        raise
    if not models:
        sys.exit("[predict] /v1/models is empty: the replica is still loading weights")
    return os.getenv("MODEL_ID", "assistant" if "assistant" in models else models[0])


def ask(client: OpenAI, model: str, question: str, think: bool) -> dict:
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": question}],
        max_tokens=int(os.getenv("MAX_TOKENS", "6000" if think else "1500")),
        temperature=float(os.getenv("TEMPERATURE", "0.6" if think else "0.7")),  # Qwen3 card values
        top_p=0.95 if think else 0.8,
        # Qwen3 card: 1.5 for quantized checkpoints, against endless repetition.
        presence_penalty=float(os.getenv("PRESENCE_PENALTY", "1.5")),
        extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": think}},
    )
    msg = resp.choices[0].message
    return {
        "question": question,
        "thinking": think,
        "reasoning": getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or "",
        "answer": msg.content or "",
        "finish_reason": resp.choices[0].finish_reason,
        "completion_tokens": resp.usage.completion_tokens if resp.usage else None,
        "seconds": round(time.time() - t0, 1),
    }


def show(row: dict, with_reasoning: bool) -> None:
    if row["reasoning"]:
        if with_reasoning:
            print("[reasoning]\n" + row["reasoning"].strip() + "\n")
        else:
            print(f"[reasoning: {len(row['reasoning'])} chars, --show-reasoning to print]")
    print(row["answer"].strip())
    print("─" * 72)
    cut = "  (cut by max_tokens)" if row["finish_reason"] == "length" else ""
    print(f"[predict] {row['completion_tokens']} tokens in {row['seconds']} s{cut}")


def main() -> None:
    argv = sys.argv[1:]
    think = "--no-think" not in argv
    with_reasoning = "--show-reasoning" in argv
    positional = [a for a in argv if not a.startswith("--")]

    client = _client()
    model = _model(client)
    print(f"[predict] model {model!r}, thinking {'on' if think else 'off'}")
    print("─" * 72)

    if "--probes" not in argv:
        show(ask(client, model, positional[0] if positional else DEFAULT_PROMPT, think), with_reasoning)
        return

    questions = [json.loads(line)["question"] for line in PROBES.read_text().splitlines() if line.strip()]
    out = HERE / "answers" / f"probes_{time.strftime('%Y%m%d-%H%M%S')}_{'think' if think else 'nothink'}.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("w") as f:
        for i, q in enumerate(questions, 1):
            print(f"[{i}/{len(questions)}] {q}\n")
            row = ask(client, model, q, think)
            show(row, with_reasoning)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print()
    print(f"[predict] {len(questions)} answers -> {out}")


if __name__ == "__main__":
    main()
