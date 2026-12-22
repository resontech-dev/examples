"""Chat-format LoRA / QLoRA + NVFlare adapter for any Hugging Face chat model.

Plain transformers + peft: no Unsloth, no TRL. The loss is computed on the
assistant's answer only, the base model stays in memory across rounds, and
only the LoRA adapter travels between workers and the server.

Public API:
    encode_example(tokenizer, messages, max_length) -> {"input_ids", "labels"}
    make_fl_adapter(model_id, ...)                  -> fl_train_model

Shard layout:
    shard_X.zip
        data.jsonl     # {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}, ...]}
                       # the last message must be the assistant's answer
"""
import json
import os

import torch

# The client process lives across rounds: load the base once.
_CACHE = {}


def encode_example(tokenizer, messages: list, max_length: int):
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
    input_ids = (prompt_ids + answer_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
    return {"input_ids": input_ids, "labels": labels}


def _load_model(model_id: str, lora_rank: int, lora_alpha: int, target_modules, load_in_4bit: bool):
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
        task_type="CAUSAL_LM", r=lora_rank, lora_alpha=lora_alpha, lora_dropout=0.05,
        bias="none", target_modules=target_modules,
    ))
    _CACHE["model"], _CACHE["tokenizer"] = model, tokenizer
    return model, tokenizer


class _Collator:
    def __init__(self, pad_id: int):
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


def make_fl_adapter(
    model_id: str,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    load_in_4bit: bool = True,
    max_length: int = 1024,
    max_batch_size: int = 2,
    max_lr: float = 2e-4,
    grad_accum: int = 8,
    max_steps_per_round: int = -1,
):
    """Build fl_train_model for a chat-format LoRA FL job."""

    def fl_train_model(payload, out_dir, logger=None):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from transformers import Trainer, TrainingArguments

        env = payload["env"]
        data_root = payload["dataset"]["data_root"]

        model, tokenizer = _load_model(model_id, lora_rank, lora_alpha, list(target_modules), load_in_4bit)
        if payload.get("initial_weights"):
            set_peft_model_state_dict(
                model, {k: torch.as_tensor(v) for k, v in payload["initial_weights"].items()}
            )

        if "rows" not in _CACHE:
            rows, skipped = [], 0
            with open(os.path.join(data_root, "data.jsonl")) as f:
                for line in f:
                    ex = encode_example(tokenizer, json.loads(line)["messages"], max_length)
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
            num_train_epochs=int(env["local_epochs"]),
            max_steps=max_steps_per_round,
            per_device_train_batch_size=min(int(env["batch_size"]), max_batch_size),
            gradient_accumulation_steps=grad_accum,
            learning_rate=min(float(env.get("learning_rate", max_lr)), max_lr),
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

    return fl_train_model
