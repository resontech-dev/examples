"""Federated LoRA on a 4-bit chat model: every worker holds the whole model, only the adapter travels.

What each technique is for:
    4-bit base (NF4)            the weights become about 3x smaller
    parked blocks               what still does not fit waits in RAM (block_stream.py)
    recomputing blocks          activations of one block at a time, not of all 64
    head on answer tokens only  no logits for the prompt: 248k numbers per token
    the same frozen A           makes averaging the workers' adapters exact, see below

Why A is frozen. A LoRA correction is the product B x A. The server averages A and B separately, and
the average of two products is not the product of two averages: mean(B) x mean(A) also mixes one
worker's B with the other's A. With one A, equal on all workers and never trained,
mean(B) x A = mean(B x A): nothing is lost in the averaging itself. The adapter then has half as many
trainable numbers. TRAIN_A = True trains both (workers still start from the same A).

What a round does on a worker:
    1. take the averaged adapter from the server
    2. if the round is in EVAL_AT: score it on the held-out test, before any local training
    3. train on the next part of the shard
The last round only does 1 and 2: that is the score of the final averaged model.

Public API: make_fl_adapter(...) -> fl_train_model
"""
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from block_stream import GiB, check_machine, load_base

_CACHE = {}                                                # the client process lives across rounds

TARGETS = {
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"),
    "all": ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
            "gate_proj", "up_proj", "down_proj"),
}


# ── data ─────────────────────────────────────────────────────────────────────

def encode_example(tokenizer, messages, max_length):
    """Prompt tokens are masked: the model learns, and is scored on, the last assistant message only."""
    history = [{"role": m["role"], "content": m["content"]} for m in messages[:-1]]
    prompt = tokenizer.apply_chat_template(history, tokenize=True, add_generation_prompt=True, enable_thinking=False)
    if not isinstance(prompt, list):                       # some versions return a BatchEncoding
        prompt = prompt["input_ids"]
    answer = tokenizer(messages[-1]["content"], add_special_tokens=False).input_ids + [tokenizer.eos_token_id]
    if len(prompt) + len(answer) > max_length:
        return None                                        # a cut example teaches to stop mid-answer: skip it
    return {"ids": prompt + answer, "n_prompt": len(prompt)}


def read_rows(path, tokenizer, max_length):
    with open(path, encoding="utf-8") as f:
        rows = [encode_example(tokenizer, json.loads(line)["messages"], max_length) for line in f if line.strip()]
    return [r for r in rows if r is not None], sum(r is None for r in rows)


def collate(rows, pad, device):
    width = max(len(r["ids"]) for r in rows)
    ids = torch.full((len(rows), width), pad)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    answer = torch.zeros((len(rows), width), dtype=torch.bool)
    for i, r in enumerate(rows):
        n = len(r["ids"])
        ids[i, :n] = torch.tensor(r["ids"])
        mask[i, :n] = 1
        answer[i, r["n_prompt"]:n] = True
    return ids.to(device), mask.to(device), answer.to(device)


# ── model ────────────────────────────────────────────────────────────────────

def shared_a(model, seed):
    """Give every lora_A the values peft would draw, but from a seed: equal on every worker and every GPU."""
    for i, (name, p) in enumerate(sorted((n, p) for n, p in model.named_parameters() if "lora_A" in n)):
        bound = 1 / math.sqrt(p.shape[1])
        gen = torch.Generator().manual_seed(seed + i)
        p.data.copy_((torch.rand(p.shape, generator=gen) * 2 - 1) * bound)


def build(cfg, device, say):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["base"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = load_base(cfg["base"], device, cfg["resident"], say=say)
    have = {n.rsplit(".", 1)[-1] for n, m in base.model.layers.named_modules() if isinstance(m, torch.nn.Linear)}
    names = [t for t in TARGETS[cfg["targets"]] if t in have]
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=cfg["rank"], lora_alpha=cfg["alpha"],
                                            lora_dropout=0.0, bias="none", target_modules=names))
    for n, p in model.named_parameters():
        if "lora_" in n:                                   # float32 on the GPU, also next to a parked block
            p.data = p.data.to(device, torch.float32)
            p.requires_grad_("lora_B" in n or cfg["train_a"])
    shared_a(model, cfg["seed"])
    base.stream.attach()
    model.train()
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    say(f"adapter: rank {cfg['rank']} on {names}; {count / 1e6:.1f}M trained numbers, "
        f"A is {'trained' if cfg['train_a'] else 'frozen'} and starts equal on every worker")
    return model, tokenizer


def answer_logits(model, ids, mask, answer):
    """(logits, targets) at the answer positions; the output head never sees the prompt."""
    base = model.get_base_model()
    hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    where = answer[:, 1:]
    return base.lm_head(hidden[:, :-1][where]).float(), ids[:, 1:][where]


def adapter_state(model):
    from peft import get_peft_model_state_dict
    return {k: v.detach().float().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}


# ── memory ───────────────────────────────────────────────────────────────────

def fill_gpu(model, rows, test, cfg, pad, device, margin, say):
    """Run the largest training batch and the largest test batch once, see what is really left on the
    card, and move parked blocks into it. Too large a setting fails here, not in the middle of a round."""
    stream = model.get_base_model().stream
    if device.type != "cuda":
        return

    def largest(from_rows, n):
        return collate(sorted(from_rows, key=lambda r: -len(r["ids"]))[:n], pad, device)

    torch.cuda.reset_peak_memory_stats(device)
    logits, target = answer_logits(model, *largest(rows, cfg["micro_batch"]))
    F.cross_entropy(logits, target).backward()
    del logits, target
    grads = 0
    for p in model.parameters():
        if p.grad is not None:
            grads += p.grad.numel() * 4
            p.grad = None
    with torch.no_grad():
        answer_logits(model, *largest(test, cfg["eval_batch"]))
    peak = torch.cuda.max_memory_allocated(device)
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(device)
    left = free + torch.cuda.memory_reserved(device) - peak - 2 * grads - margin      # 2 x: the optimizer's two averages
    moved = stream.promote(max(0, left))
    speed = stream.copy_speed()
    say(f"memory: largest batch peaked at {peak / GiB:.1f} GiB; moved {moved} more blocks to the GPU; "
        f"now {stream.describe()}")
    if speed:
        say(f"memory: RAM to GPU {speed / 1e9:.1f} GB/s, about "
            f"{2 * sum(b.bytes for b in stream.parked) / speed:.1f} s of copying per batch")


# ── measuring ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, rows, pad, batch, device):
    """Exact-match accuracy and loss on the held-out test.

    An answer counts when every token of it, the end mark included, is the model's first choice
    given the ones before. That is when greedy decoding would write exactly this answer, so nothing
    has to be generated.
    """
    model.eval()
    right, loss, tokens = [False] * len(rows), 0.0, 0
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]))
    for s in range(0, len(order), batch):
        part = order[s:s + batch]
        ids, mask, answer = collate([rows[i] for i in part], pad, device)
        logits, target = answer_logits(model, ids, mask, answer)
        loss += F.cross_entropy(logits, target, reduction="sum").item()
        tokens += target.numel()
        hit = (logits.argmax(-1) == target).cpu()
        for i, ok in zip(part, hit.split(answer[:, 1:].sum(1).tolist())):
            right[i] = bool(ok.all())
    model.train()
    return right, loss / max(1, tokens)


def bits(flags):
    """[True, False, ...] as hex, so that the log alone is enough to compare two runs question by question."""
    return f"{int('1' + ''.join('1' if f else '0' for f in flags), 2):x}"


# ── the round ────────────────────────────────────────────────────────────────

def train(model, opt, rows, cfg, pad, device, lr_scale, say, tag):
    micro, group = cfg["micro_batch"], cfg["batch"]
    params = [p for p in model.parameters() if p.requires_grad]
    t0, seen, tokens, losses, bad = time.time(), 0, 0, [], 0
    for s in range(0, len(rows), group):
        part = sorted(rows[s:s + group], key=lambda r: len(r["ids"]))
        n_answer = sum(len(r["ids"]) - r["n_prompt"] for r in part)
        total = 0.0
        for m in range(0, len(part), micro):
            logits, target = answer_logits(model, *collate(part[m:m + micro], pad, device))
            loss = F.cross_entropy(logits, target, reduction="sum") / n_answer
            loss.backward()
            total += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        if math.isfinite(total) and math.isfinite(norm):
            for g in opt.param_groups:
                g["lr"] = cfg["lr"] * lr_scale(_CACHE["steps"])
            opt.step()
            _CACHE["steps"] += 1
            losses.append(total)
        else:                                              # one broken step is dropped, a series means the run is broken
            bad += 1
            if bad >= 3:
                raise RuntimeError("the loss is not a number three times in a round: lower LR in model_def.py")
        opt.zero_grad(set_to_none=True)
        seen += len(part)
        tokens += sum(len(r["ids"]) for r in part)
        spent = time.time() - t0
        n = len(losses) + bad
        if n % cfg["log_every"] == 0 or seen == len(rows):
            say(f"{tag} step {n}: loss {total:.4f}, grad norm {norm:.2f}, {seen}/{len(rows)} examples, "
                f"{spent:.0f} s, {tokens / spent:.0f} tokens/s")
        if spent > cfg["max_minutes"] * 60 and seen < len(rows):
            say(f"{tag}: time limit of {cfg['max_minutes']} min reached, {len(rows) - seen} examples left out")
            break
    return dict(seen=seen, tokens=tokens, seconds=time.time() - t0, loss=sum(losses) / max(1, len(losses)), dropped=bad)


def make_fl_adapter(base, train_rounds, eval_at, rank=8, targets="all", train_a=False, lr=3e-4, batch=8,
                    micro_batch=2, eval_batch=8, max_length=1024, resident=0, margin_gib=1.0, max_minutes=30,
                    need_vram_gib=0, need_ram_gib=0, need_disk_gib=0, seed=1234, log_every=5, device=None):
    """Build fl_train_model for the shared executor. model_def.py explains the arguments."""
    cfg = dict(base=base, rank=rank, alpha=2 * rank, targets=targets, train_a=train_a, lr=lr, batch=batch,
               micro_batch=micro_batch, eval_batch=eval_batch, resident=resident, seed=seed, max_minutes=max_minutes, log_every=log_every)

    def fl_train_model(payload, out_dir, logger=None):
        from huggingface_hub.constants import HF_HUB_CACHE

        def say(msg):
            if logger:
                logger({"msg": msg})

        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        rnd = int(payload["env"].get("CURRENT_ROUND", 0))
        root = payload["dataset"]["data_root"]

        if "model" not in _CACHE:
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            cached = os.path.isdir(base) or os.path.isdir(
                os.path.join(HF_HUB_CACHE, "models--" + base.replace("/", "--"), "snapshots"))
            check_machine(dev, need_vram_gib * GiB, need_ram_gib * GiB, 0 if cached else need_disk_gib * GiB,
                          HF_HUB_CACHE, say)
            if dev.type == "cuda":                         # leave the desktop and the driver something
                torch.cuda.set_per_process_memory_fraction(0.97, dev)
            model, tok = build(cfg, dev, say)
            pad = tok.pad_token_id
            rows, skipped = read_rows(os.path.join(root, "data.jsonl"), tok, max_length)
            test, _ = read_rows(os.path.join(root, "eval.jsonl"), tok, max_length)
            if len(rows) < train_rounds * batch or not test:
                raise ValueError(f"the shard has {len(rows)} examples and {len(test)} test questions: too few")
            say(f"shard: {len(rows)} examples ({skipped} longer than {max_length} tokens skipped), "
                f"{sum(len(r['ids']) for r in rows)} tokens; test: {len(test)} questions")
            fill_gpu(model, rows, test, cfg, pad, dev, margin_gib * GiB, say)
            _CACHE.update(model=model, pad=pad, rows=rows, test=test, steps=0, history=[],
                          opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0))
        model, pad, rows, test = (_CACHE[k] for k in ("model", "pad", "rows", "test"))

        if payload.get("initial_weights"):
            from peft import set_peft_model_state_dict
            incoming = {k: torch.as_tensor(v) for k, v in payload["initial_weights"].items()}
            missing = set(adapter_state(model)) ^ set(incoming)
            if missing:
                raise ValueError(f"the server's adapter does not match this model: {sorted(missing)[:3]}")
            set_peft_model_state_dict(model, incoming)

        row = dict(round=rnd, examples=0, train_loss=None, train_seconds=0.0, tokens_per_s=None,
                   accuracy=None, test_loss=None, peak_gib=None)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        if rnd in eval_at:
            t0 = time.time()
            right, loss = evaluate(model, test, pad, eval_batch, dev)
            acc = sum(right) / len(right)
            row.update(accuracy=acc, test_loss=loss)
            what = "the base model" if rnd == 0 else f"the averaged model after {rnd} training rounds"
            say(f"TEST {what}: {sum(right)} of {len(right)} right, {100 * acc:.1f} % "
                f"(+-{100 * math.sqrt(acc * (1 - acc) / len(right)):.1f}), loss {loss:.4f}, {time.time() - t0:.0f} s")
            say(f"TESTBITS round={rnd} n={len(right)} {bits(right)}")

        if rnd < train_rounds:
            done = train(model, _CACHE["opt"], rows[rnd::train_rounds], cfg, pad, dev,
                         lambda step: min(1.0, (step + 1) / 5), say, f"round {rnd}")
            row.update(examples=done["seen"], train_loss=done["loss"], train_seconds=done["seconds"],
                       tokens_per_s=done["tokens"] / max(1e-9, done["seconds"]))
        if dev.type == "cuda":
            row["peak_gib"] = torch.cuda.max_memory_allocated(dev) / GiB
        _CACHE["history"].append(row)
        for r in _CACHE["history"]:
            say("ROUNDS " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}))
        with open(os.path.join(out_dir, "rounds.json"), "w") as f:
            json.dump(_CACHE["history"], f, indent=1)
        # The weight of this worker in the average. The last round trains nothing: equal weights, equal adapters.
        return {"weights": adapter_state(model), "samples": row["examples"] or 1}

    return fl_train_model
