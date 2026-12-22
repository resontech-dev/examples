"""Orpheus-TTS + LoRA + NVFlare adapter: teach a text-to-speech model a new voice.

Orpheus is a Llama-3.2-3B that writes speech as SNAC codec tokens, so cloning a
voice is ordinary causal-LM fine-tuning on (text -> audio tokens) pairs. Only
the LoRA adapter travels between workers and the server; recordings stay in the
shard on the worker.

Public API:
    encode_audio(snac, wav, sr)            -> list of Orpheus audio token ids
    build_example(tokenizer, voice, text, audio_ids) -> input_ids
    make_fl_adapter(model_id, ...)         -> fl_train_model

Shard layout:
    shard_X.zip
        audio/<id>.wav     # 24 kHz mono (build_shards.py resamples)
        data.jsonl         # {"audio": "audio/<id>.wav", "text": "...", "voice": "anna"}
        consent.json       # written by build_shards.py; training refuses to start without it
"""
import json
import os

import torch

# Orpheus special-token layout (orpheus-3b-0.1). The serving job decodes with
# the same constants; change both together if you change the base model.
START_OF_HUMAN = 128259
END_OF_TEXT = 128009
END_OF_HUMAN = 128260
START_OF_AI = 128261
START_OF_AUDIO = 128257
END_OF_AUDIO = 128258
END_OF_AI = 128262
AUDIO_TOKEN_OFFSET = 128266
CODEBOOK = 4096
SAMPLE_RATE = 24000

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# The client process lives across rounds: keep the 3B base in memory instead of
# reloading it every round.
_CACHE = {}


def encode_audio(snac, wav: torch.Tensor, sr: int) -> list:
    """24 kHz mono waveform -> Orpheus audio tokens (7 per SNAC frame)."""
    if sr != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {sr}; build_shards.py resamples for you")
    if wav.dim() == 2:                       # (samples, channels) from soundfile
        wav = wav.mean(dim=1)
    device = next(snac.parameters()).device
    with torch.inference_mode():
        c0, c1, c2 = snac.encode(wav.float().view(1, 1, -1).to(device))
    c0, c1, c2 = c0[0].tolist(), c1[0].tolist(), c2[0].tolist()
    ids = []
    for i in range(len(c0)):
        frame = [c0[i], c1[2 * i], c2[4 * i], c2[4 * i + 1], c1[2 * i + 1], c2[4 * i + 2], c2[4 * i + 3]]
        ids.extend(AUDIO_TOKEN_OFFSET + slot * CODEBOOK + code for slot, code in enumerate(frame))
    return ids


def build_example(tokenizer, voice: str, text: str, audio_ids: list) -> list:
    """<SOH> "voice: text" <EOT> <EOH> <SOAI> <SOA> audio... <EOA> <EOAI>"""
    prompt = tokenizer(f"{voice}: {text}", add_special_tokens=True).input_ids
    return (
        [START_OF_HUMAN] + prompt + [END_OF_TEXT, END_OF_HUMAN]
        + [START_OF_AI, START_OF_AUDIO] + audio_ids + [END_OF_AUDIO, END_OF_AI]
    )


def _require_consent(data_root: str):
    path = os.path.join(data_root, "consent.json")
    if not os.path.exists(path):
        raise RuntimeError(
            "consent.json is missing from the shard. Build shards with build_shards.py and "
            "confirm that every speaker agreed to have their voice cloned."
        )


def _tokenize_shard(data_root: str, tokenizer, snac_id: str, max_audio_s: float, cache_path: str) -> list:
    """Encode every clip once per job; later rounds read the cache."""
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return [json.loads(line) for line in f]

    import soundfile as sf
    from snac import SNAC

    device = "cuda" if torch.cuda.is_available() else "cpu"
    snac = SNAC.from_pretrained(snac_id).eval().to(device)
    rows = []
    with open(os.path.join(data_root, "data.jsonl")) as f:
        for line in f:
            ex = json.loads(line)
            wav, sr = sf.read(os.path.join(data_root, ex["audio"]), dtype="float32")
            if len(wav) / sr > max_audio_s:
                continue                     # long clips blow the sequence length; split them upstream
            audio_ids = encode_audio(snac, torch.from_numpy(wav), sr)
            rows.append({"input_ids": build_example(tokenizer, ex["voice"], ex["text"], audio_ids)})
    del snac
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return rows


def _load_model(model_id: str, lora_rank: int, load_in_4bit: bool):
    if "model" in _CACHE:
        return _CACHE["model"], _CACHE["tokenizer"]
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cuda = torch.cuda.is_available()
    kwargs = {}
    if load_in_4bit and cuda:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kwargs["dtype"] = torch.bfloat16 if cuda else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if cuda and "quantization_config" not in kwargs:
        base = base.to("cuda")
    base.gradient_checkpointing_enable()
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        r=lora_rank, lora_alpha=lora_rank, lora_dropout=0.0, bias="none", target_modules=LORA_TARGETS,
    ))
    _CACHE["model"], _CACHE["tokenizer"] = model, tokenizer
    return model, tokenizer


class _Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, rows):
        n = max(len(r["input_ids"]) for r in rows)
        ids = torch.full((len(rows), n), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(rows), n), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, : len(r["input_ids"])] = torch.tensor(r["input_ids"])
            mask[i, : len(r["input_ids"])] = 1
        labels = ids.masked_fill(mask == 0, -100)
        return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def make_fl_adapter(
    model_id: str = "unsloth/orpheus-3b-0.1-ft",
    snac_id: str = "hubertsiuzdak/snac_24khz",
    lora_rank: int = 32,
    load_in_4bit: bool = False,
    max_audio_s: float = 20.0,
    max_batch_size: int = 2,
    max_lr: float = 2e-4,
    grad_accum: int = 4,
):
    """Build fl_train_model for a voice-cloning FL job."""

    def fl_train_model(payload, out_dir, logger=None):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from transformers import Trainer, TrainingArguments

        env = payload["env"]
        data_root = payload["dataset"]["data_root"]
        _require_consent(data_root)

        model, tokenizer = _load_model(model_id, lora_rank, load_in_4bit)
        if payload.get("initial_weights"):
            set_peft_model_state_dict(
                model, {k: torch.as_tensor(v) for k, v in payload["initial_weights"].items()}
            )

        cache = os.path.join(os.path.dirname(out_dir.rstrip("/")), f"voice_tokens_{env.get('JOB_ID', 'job')}.jsonl")
        rows = _tokenize_shard(data_root, tokenizer, snac_id, max_audio_s, cache)
        if not rows:
            raise ValueError("no usable clips in the shard (all longer than max_audio_s?)")
        if logger:
            logger({"msg": f"voice shard: {len(rows)} clips, longest {max(len(r['input_ids']) for r in rows)} tokens"})

        cuda = torch.cuda.is_available()
        args = TrainingArguments(
            output_dir=os.path.join(out_dir, "run"),
            num_train_epochs=int(env["local_epochs"]),
            per_device_train_batch_size=min(int(env["batch_size"]), max_batch_size),
            gradient_accumulation_steps=grad_accum,
            learning_rate=min(float(env.get("learning_rate", max_lr)), max_lr),
            lr_scheduler_type="constant",    # rounds are short; a per-round decay would saw-tooth
            max_grad_norm=1.0,
            bf16=cuda,
            use_cpu=not cuda,
            save_strategy="no",
            logging_steps=10,
            report_to="none",
            remove_unused_columns=False,
            dataloader_num_workers=0,
        )
        Trainer(
            model=model, args=args, train_dataset=rows,
            data_collator=_Collator(tokenizer.pad_token_id or END_OF_TEXT),
        ).train()

        weights = {k: v.detach().float().cpu() for k, v in get_peft_model_state_dict(model).items()}
        return {"weights": weights, "samples": len(rows)}

    return fl_train_model
