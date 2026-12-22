"""Qwen3-TTS + LoRA + NVFlare adapter: teach the model one voice.

Follows the prompt layout and the loss of the official single-speaker script
(QwenLM/Qwen3-TTS, finetuning/sft_12hz.py): loss of the first codebook plus 0.3
of the other fifteen. Two things are different. Only LoRA layers are trained, so
what travels between workers and the server is tens of MB. And the prompt names
the language, as `generate_voice_clone` does when you pass one.

Only the adapter and one speaker embedding per voice leave the worker; the
recordings stay in its shard.

Public API:
    build_example(processor, config, text, codes, language) -> ids, codes, labels
    embed_batch(model, batch)                               -> talker inputs
    make_fl_adapter(model_id, ...)                          -> fl_train_model

Shard layout:
    shard_X.zip
        audio/<id>.wav     # 24 kHz mono (build_shards.py resamples)
        data.jsonl         # {"audio", "text", "voice", "language": "English", "split": "train"}
        consent.json       # written by build_shards.py; training refuses to start without it
"""
import gc
import json
import math
import os
import random
import time

import torch

SAMPLE_RATE = 24000
FRAME_RATE = 12.5
CODEBOOKS = 16
SUB_TALKER_WEIGHT = 0.3
VOICE_KEY = "voice_embedding."  # adapter entries that hold a speaker embedding

LORA_TARGETS = (
    r"talker\.(code_predictor\.)?model\.layers\.\d+\."
    r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)

# The client process lives across rounds: keep the model, the encoded shard and
# the best adapter so far in memory.
_CACHE = {}


# ── building one training example ───────────────────────────────────────────
def build_example(tokenizer, config, text: str, codes: torch.Tensor, language: str = "auto") -> dict:
    """The sequence `generate_voice_clone(..., x_vector_only_mode=True, non_streaming_mode=True)` builds.

    Two channels are summed at every position, text and codec:

        text   <|im_start|>assistant\\n  pad ... pad bos   text...  eos   pad  pad ...
        codec  -                         lang tags spk pad pad...   pad   bos  c0 c1 ... eos
    """
    tc = config.talker_config
    prompt = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
    ids = tokenizer(prompt, add_special_tokens=False).input_ids
    role, words = ids[:3], ids[3:-5]
    language = (language or "auto").lower()
    if language == "auto":
        tags = [tc.codec_nothink_id, tc.codec_think_bos_id, tc.codec_think_eos_id]
    elif language in tc.codec_language_id:
        tags = [tc.codec_think_id, tc.codec_think_bos_id, tc.codec_language_id[language], tc.codec_think_eos_id]
    else:
        raise ValueError(f"language {language!r} is not supported; one of {sorted(tc.codec_language_id)}")

    pad, n = config.tts_pad_token_id, len(codes)
    text_ch = role + [pad] * (len(tags) + 1) + [config.tts_bos_token_id] + words + [config.tts_eos_token_id]
    speaker_at = len(role) + len(tags)
    codec_ch = [-1] * len(role) + tags + [-1] + [tc.codec_pad_id] * (1 + len(words) + 1)
    first = len(text_ch) + 1                       # position of the first audio frame
    c0 = codes[:, 0].tolist()
    text_ch += [pad] * (1 + n + 1)
    codec_ch += [tc.codec_bos_id] + c0 + [tc.codec_eos_token_id]
    labels = [-100] * first + c0 + [tc.codec_eos_token_id]
    return {
        "text": torch.tensor(text_ch), "codec": torch.tensor(codec_ch), "labels": torch.tensor(labels),
        "codes": codes.long(), "first": first, "speaker_at": speaker_at,
    }


def collate(examples: list, embeddings: list, pad_text: int) -> dict:
    seq = max(len(e["text"]) for e in examples)
    b = len(examples)
    batch = {
        "text": torch.full((b, seq), pad_text, dtype=torch.long),
        "codec": torch.full((b, seq), -1, dtype=torch.long),
        "labels": torch.full((b, seq), -100, dtype=torch.long),
        "codes": torch.zeros((b, seq, CODEBOOKS), dtype=torch.long),
        "is_audio": torch.zeros((b, seq), dtype=torch.bool),
        "attention_mask": torch.zeros((b, seq), dtype=torch.long),
        "speaker_at": torch.tensor([e["speaker_at"] for e in examples]),
        "speaker": torch.stack(embeddings),
    }
    for i, e in enumerate(examples):
        n, first, frames = len(e["text"]), e["first"], len(e["codes"])
        batch["text"][i, :n] = e["text"]
        batch["codec"][i, :n] = e["codec"]
        batch["labels"][i, :n] = e["labels"]
        batch["codes"][i, first: first + frames] = e["codes"]
        batch["is_audio"][i, first: first + frames] = True
        batch["attention_mask"][i, :n] = 1
    return batch


def embed_batch(model, batch: dict) -> torch.Tensor:
    """Sum of the text channel, the codec channel, the speaker and codebooks 1-15."""
    talker = model.talker
    x = talker.text_projection(talker.get_text_embeddings()(batch["text"]))
    codec = talker.get_input_embeddings()(batch["codec"].clamp(min=0))
    x = x + codec * (batch["codec"] >= 0).unsqueeze(-1)
    rows = torch.arange(len(x), device=x.device)
    speaker = torch.zeros_like(x)
    speaker[rows, batch["speaker_at"]] = batch["speaker"].to(x.dtype)
    x = x + speaker
    audio = batch["is_audio"].unsqueeze(-1)
    for i, table in enumerate(talker.code_predictor.get_input_embeddings(), 1):
        x = x + table(batch["codes"][:, :, i]) * audio
    return x


def tts_loss(model, batch: dict) -> torch.Tensor:
    talker = model.talker
    x = embed_batch(model, batch)
    out = talker(
        inputs_embeds=x[:, :-1], attention_mask=batch["attention_mask"][:, :-1],
        output_hidden_states=True, use_cache=False,
    )
    # Position t predicts the frame at t + 1. The model's own `labels=` argument
    # shifts once more inside, so the loss is taken here.
    first = torch.nn.functional.cross_entropy(
        out.logits.float().flatten(0, 1), batch["labels"][:, 1:].flatten(), ignore_index=-100,
    )
    hidden = out.hidden_states[0][-1][batch["is_audio"][:, 1:]]
    logits, _ = talker.forward_sub_talker_finetune(batch["codes"][batch["is_audio"]], hidden)
    rest = torch.nn.functional.cross_entropy(
        logits.float().flatten(0, 1), batch["codes"][batch["is_audio"]][:, 1:].flatten(),
    )
    return first + SUB_TALKER_WEIGHT * rest


# ── data ────────────────────────────────────────────────────────────────────
def _require_consent(data_root: str):
    if not os.path.exists(os.path.join(data_root, "consent.json")):
        raise RuntimeError(
            "consent.json is missing from the shard. Build shards with build_shards.py and "
            "confirm that every speaker agreed to have their voice cloned."
        )


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode_shard(data_root: str, model, max_audio_s: float, cache_path: str) -> list:
    """Clips -> codec codes and speaker embeddings, once per job."""
    if os.path.exists(cache_path):
        return torch.load(cache_path, weights_only=True)
    import soundfile as sf

    rows = []
    with open(os.path.join(data_root, "data.jsonl"), encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]
    for ex in examples:
        wav, sr = sf.read(os.path.join(data_root, ex["audio"]), dtype="float32")
        if sr != SAMPLE_RATE or wav.ndim != 1:
            raise ValueError(f"{ex['audio']}: expected {SAMPLE_RATE} Hz mono; build_shards.py resamples for you")
        if len(wav) / sr > max_audio_s:
            continue
        codes = model.speech_tokenizer.encode([wav], sr=sr).audio_codes[0]
        rows.append({
            "codes": codes.to(torch.int16).cpu(),
            "embedding": model.extract_speaker_embedding(wav, sr).float().cpu().clone(),
            "text": ex["text"], "voice": ex["voice"],
            "language": ex.get("language", "auto"), "split": ex.get("split", "train"),
        })
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save(rows, cache_path)
    return rows


def voice_embeddings(rows: list) -> dict:
    """One embedding per voice: the mean over its training clips."""
    by_voice = {}
    for r in rows:
        if r["split"] == "train":
            by_voice.setdefault(r["voice"], []).append(r["embedding"])
    return {v: torch.stack(e).mean(0) for v, e in by_voice.items()}


def split_adapter(weights: dict):
    """The exchanged dict -> (LoRA tensors, {voice name: speaker embedding})."""
    lora = {k: torch.as_tensor(v) for k, v in weights.items() if not k.startswith(VOICE_KEY)}
    voices = {k[len(VOICE_KEY):]: torch.as_tensor(v) for k, v in weights.items() if k.startswith(VOICE_KEY)}
    return lora, voices


# ── model ───────────────────────────────────────────────────────────────────
def _load_model(model_id: str, revision, lora_rank: int):
    if "model" in _CACHE:
        return _CACHE["model"], _CACHE["tokenizer"]
    from peft import LoraConfig, get_peft_model
    from qwen_tts import Qwen3TTSModel

    cuda = torch.cuda.is_available()
    tts = Qwen3TTSModel.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16 if cuda else torch.float32,
        device_map=_device(), attn_implementation="sdpa",
    )
    model = get_peft_model(tts.model, LoraConfig(
        r=lora_rank, lora_alpha=lora_rank, lora_dropout=0.0, bias="none", target_modules=LORA_TARGETS,
    ))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()          # small updates are lost in bf16
    _CACHE["model"], _CACHE["tokenizer"] = model, tts.processor.tokenizer
    return model, _CACHE["tokenizer"]


def _loss(model, batch: dict) -> torch.Tensor:
    device = _device()
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        return tts_loss(model.get_base_model(), batch)


@torch.no_grad()
def held_out_loss(model, examples: list, embeddings: list, pad_text: int, batch_size: int):
    if not examples:
        return None
    model.eval()
    total, frames = 0.0, 0
    for i in range(0, len(examples), batch_size):
        chunk = examples[i: i + batch_size]
        n = sum(len(e["codes"]) for e in chunk)
        total += float(_loss(model, collate(chunk, embeddings[i: i + batch_size], pad_text))) * n
        frames += n
    return total / frames


def make_fl_adapter(
    model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    revision=None,
    lora_rank: int = 32,
    max_audio_s: float = 15.0,
    max_batch_size: int = 4,
    max_lr: float = 1e-4,
    keep_best: bool = True,
):
    """Build fl_train_model for a Qwen3-TTS voice job."""

    def fl_train_model(payload, out_dir, logger=None):
        from peft import get_peft_model_state_dict, set_peft_model_state_dict

        log = (lambda m: logger({"msg": m})) if logger else (lambda m: None)
        env = payload["env"]
        data_root = payload["dataset"]["data_root"]
        _require_consent(data_root)

        model, tokenizer = _load_model(model_id, revision, lora_rank)
        config = model.get_base_model().config
        if payload.get("initial_weights"):
            lora, _ = split_adapter(payload["initial_weights"])
            set_peft_model_state_dict(model, lora)

        cache_path = os.path.join(
            os.path.dirname(out_dir.rstrip("/")), f"qwen3tts_codes_{env.get('JOB_ID', 'job')}.pt")
        rows = encode_shard(data_root, model.get_base_model(), max_audio_s, cache_path)
        train = [r for r in rows if r["split"] == "train"]
        if not train:
            raise ValueError("no usable training clips in the shard (all longer than max_audio_s?)")
        voices = voice_embeddings(rows)
        held = [r for r in rows if r["split"] != "train" and r["voice"] in voices]

        def build(rs):
            return ([build_example(tokenizer, config, r["text"], r["codes"], r["language"]) for r in rs],
                    [voices[r["voice"]] for r in rs])

        examples, speakers = build(train)
        held_examples, held_speakers = build(held)
        seed = int(env.get("CURRENT_ROUND", 0) or 0)
        torch.manual_seed(seed)
        rng = random.Random(seed)
        pad_text = config.tts_pad_token_id
        batch_size = max(1, min(int(env["batch_size"]), max_batch_size))

        before = held_out_loss(model, held_examples, held_speakers, pad_text, batch_size)
        minutes = sum(len(r["codes"]) for r in train) / FRAME_RATE / 60
        log(f"round {seed}: {len(train)} clips ({minutes:.1f} min), {len(held)} held out, "
            f"voices {sorted(voices)}, held-out loss before {before if before is None else round(before, 4)}")

        def adapter() -> dict:
            return {k: v.detach().float().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}

        if before is not None and "best" not in _CACHE:
            _CACHE["best"] = (before, adapter())       # the first round has to beat the starting point too

        params = [p for p in model.parameters() if p.requires_grad]
        # Every rejected round halves the learning rate for the ones after it.
        lr = min(float(env.get("learning_rate", max_lr)), max_lr) * _CACHE.get("lr_scale", 1.0)
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01, betas=(0.9, 0.99))
        steps_per_epoch = math.ceil(len(train) / batch_size)
        warmup = min(20, steps_per_epoch) if seed == 0 else 1
        step, t0, running = 0, time.time(), []
        for epoch in range(int(env["local_epochs"])):
            model.train()
            # Neighbours in length share a batch (less padding), batches are shuffled.
            order = sorted(range(len(examples)), key=lambda i: len(examples[i]["text"]) + rng.random() * 40)
            batches = [order[i: i + batch_size] for i in range(0, len(order), batch_size)]
            rng.shuffle(batches)
            for ids in batches:
                for group in optimizer.param_groups:
                    group["lr"] = lr * min(1.0, (step + 1) / warmup)
                loss = _loss(model, collate([examples[i] for i in ids], [speakers[i] for i in ids], pad_text))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                running.append(float(loss.detach()))
                step += 1
                if step % 25 == 0:
                    log(f"round {seed} step {step}: loss {sum(running[-25:]) / 25:.4f}, "
                        f"{(time.time() - t0) / step:.2f} s/step")
        del optimizer

        after = held_out_loss(model, held_examples, held_speakers, pad_text, batch_size)
        weights = adapter()
        best = _CACHE.get("best")
        if after is None:
            log(f"round {seed}: done, train loss {sum(running) / len(running):.4f}")
        elif keep_best and best is not None and after >= best[0]:
            weights = best[1]
            _CACHE["lr_scale"] = _CACHE.get("lr_scale", 1.0) / 2
            log(f"round {seed}: held-out loss {after:.4f} is not better than {best[0]:.4f}, "
                f"keeping the best adapter; next learning rate {lr / 2:.1e}")
        else:
            _CACHE["best"] = (after, weights)
            log(f"round {seed}: held-out loss {before:.4f} -> {after:.4f}")

        out = dict(weights)
        out.update({VOICE_KEY + name: e.clone() for name, e in voices.items()})
        _free()
        return {"weights": out, "samples": len(train)}

    return fl_train_model
