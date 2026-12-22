"""Chat LoRA / QLoRA in one file, for the dashboard's "one model_def.py" flow.

Upload this file and the shard zips; the dashboard writes the executor, the
persistor and the three configs. Rounds, epochs, batch size and learning rate
come from the form. Every setting below can also be added in the form as an
extra hyperparameter with the same name in lower case (base_model, lora_rank,
lora_alpha, load_in_4bit, max_length, max_steps_per_round, grad_accum).

Same training as ../scripts/chat_lora_utils.py: the loss is on the assistant's
answer only, the base model stays in memory across rounds, only the adapter
travels.

Shard layout:
    shard_X.zip
        data.jsonl     # {"messages": [{"role": ..., "content": ...}, ...]}, last one from the assistant

Packages for the form's requirements field: ../requirements/requirements.txt
"""
import json
import os

import torch

BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LORA_RANK = 16
LORA_ALPHA = 32
LOAD_IN_4BIT = True            # QLoRA; False = bf16 LoRA (24 GB for a 7B)
MAX_LENGTH = 1024
MAX_STEPS_PER_ROUND = 100      # optimizer steps per round; -1 = full local epochs
GRAD_ACCUM = 8
# The form's defaults suit small vision models; a 7B on 16 GB needs these caps.
MAX_BATCH_SIZE = 2
MAX_LR = 2e-4
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# The worker process lives across rounds: load the base and the data once.
_CACHE = {}


class Model(torch.nn.Module):
    """Placeholder for the server, which builds this class but never trains.

    It holds no weights: the adapter's tensors come from the workers after the
    first round. The real model is built in fl_train_model.
    """

    def __init__(self, **kwargs):
        super().__init__()


def _setting(env, name, default):
    value = env.get(name, default)
    if isinstance(default, bool):
        return str(value).strip().lower() in ("1", "true", "yes")
    return type(default)(value)


def _encode(tokenizer, messages, max_length):
    """Tokenize one conversation; mask everything except the final assistant turn."""
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("the last message of every example must have role 'assistant'")
    prompt_ids = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
    if not isinstance(prompt_ids, list):          # some versions return a BatchEncoding
        prompt_ids = prompt_ids["input_ids"]
    answer_ids = tokenizer(messages[-1]["content"], add_special_tokens=False).input_ids
    answer_ids = answer_ids + [tokenizer.eos_token_id]
    if len(prompt_ids) >= max_length:
        return None                               # no room left for the answer
    return {
        "input_ids": (prompt_ids + answer_ids)[:max_length],
        "labels": ([-100] * len(prompt_ids) + answer_ids)[:max_length],
    }


def _load_model(model_id, rank, alpha, load_in_4bit):
    if "model" in _CACHE:
        return _CACHE["model"], _CACHE["tokenizer"]
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if load_in_4bit and cuda:
        from transformers import BitsAndBytesConfig
        base = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        ))
        base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    else:
        base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16 if cuda else torch.float32)
        if cuda:
            base = base.to("cuda")
        base.gradient_checkpointing_enable()
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=alpha, lora_dropout=0.05,
        bias="none", target_modules=TARGET_MODULES,
    ))
    _CACHE["model"], _CACHE["tokenizer"] = model, tokenizer
    return model, tokenizer


class _Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, rows):
        n = max(len(r["input_ids"]) for r in rows)
        ids = torch.full((len(rows), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(rows), n), -100, dtype=torch.long)
        mask = torch.zeros((len(rows), n), dtype=torch.long)
        for i, r in enumerate(rows):
            k = len(r["input_ids"])
            ids[i, :k] = torch.tensor(r["input_ids"])
            labels[i, :k] = torch.tensor(r["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def fl_train_model(payload, out_dir, logger=None):
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import Trainer, TrainingArguments

    env = payload["env"]
    data_root = payload["dataset"]["data_root"]
    max_length = _setting(env, "max_length", MAX_LENGTH)

    model, tokenizer = _load_model(
        _setting(env, "base_model", BASE_MODEL),
        _setting(env, "lora_rank", LORA_RANK),
        _setting(env, "lora_alpha", LORA_ALPHA),
        _setting(env, "load_in_4bit", LOAD_IN_4BIT),
    )
    if payload.get("initial_weights"):
        set_peft_model_state_dict(
            model, {k: torch.as_tensor(v) for k, v in payload["initial_weights"].items()}
        )

    if "rows" not in _CACHE:
        rows, skipped = [], 0
        with open(os.path.join(data_root, "data.jsonl")) as f:
            for line in f:
                ex = _encode(tokenizer, json.loads(line)["messages"], max_length)
                if ex is None:
                    skipped += 1
                else:
                    rows.append(ex)
        _CACHE["rows"] = rows
        if logger:
            logger({"msg": f"chat shard: {len(rows)} examples, {skipped} skipped (prompt longer than {max_length} tokens)"})
    rows = _CACHE["rows"]
    if not rows:
        raise ValueError("no usable examples in data.jsonl")

    cuda = torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=os.path.join(out_dir, "run"),
        num_train_epochs=int(env.get("local_epochs", 1)),
        max_steps=_setting(env, "max_steps_per_round", MAX_STEPS_PER_ROUND),
        per_device_train_batch_size=min(int(env.get("batch_size", MAX_BATCH_SIZE)), MAX_BATCH_SIZE),
        gradient_accumulation_steps=_setting(env, "grad_accum", GRAD_ACCUM),
        learning_rate=min(float(env.get("learning_rate", MAX_LR)), MAX_LR),
        lr_scheduler_type="constant",    # rounds are short; a per-round decay would saw-tooth
        max_grad_norm=1.0,
        # A new Trainer every round would reshuffle with the same seed, and a
        # step-capped round would then see the same examples each time.
        seed=42 + int(env.get("CURRENT_ROUND", 0)),
        bf16=cuda,
        use_cpu=not cuda,
        save_strategy="no",
        logging_steps=10,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    Trainer(
        model=model, args=args, train_dataset=rows, data_collator=_Collator(tokenizer.pad_token_id),
    ).train()

    weights = {k: v.detach().float().cpu() for k, v in get_peft_model_state_dict(model).items()}
    return {"weights": weights, "samples": len(rows)}
