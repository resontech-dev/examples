"""ZONOS3-Mini + LoRA + NVFlare adapter: teach a multilingual TTS model one voice.

ZONOS3-Mini writes speech as ZAC-1 codec frames: 15 frames per second, ten codes
per frame, each codebook delayed by one frame. It already clones a voice from a
short sample; the LoRA adapter trained here makes it hold that voice, accent and
rhythm more closely than a single sample can.

Only the adapter and one 192-number speaker embedding per voice travel between
workers and the server. The recordings stay in the shard on the worker.

Public API:
    delayed_target(codes, silence_frame, eos_id, bos_id) -> (rows, labels)
    build_example(tokenizer, text, codes, config, ...)   -> one training example
    split_adapter(weights)                               -> (lora, voice embeddings)
    make_fl_adapter(model_id, ...)                       -> fl_train_model

Shard layout:
    shard_X.zip
        audio/<id>.wav     # 44.1 kHz mono (build_shards.py resamples)
        data.jsonl         # {"audio": "audio/<id>.wav", "text": "...", "voice": "myvoice", "split": "train"}
        consent.json       # written by build_shards.py; training refuses to start without it
"""
import gc
import json
import math
import os
import random
import time

import torch

SAMPLE_RATE = 44100
FRAME_RATE = 15                 # codec frames per second
SILENCE_FRAMES = 3              # generation starts speech after three silent frames
VOICE_KEY = "voice_embedding."  # adapter entries that hold a speaker embedding

# Linear layers of the 11 decoder blocks. The regex keeps the speaker encoder,
# which has layers with similar names, out of the adapter.
LORA_TARGETS = (
    r"model\.layers\.\d+\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
    r"|self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(fc1_latent_proj|fc2_latent_proj|gate_proj|up_proj|down_proj))"
)

# The client process lives across rounds: keep the model, the encoded shard and
# the best adapter so far in memory.
_CACHE = {}


# ── building one training example ───────────────────────────────────────────
def _delay(codes: torch.Tensor, bos_id: int) -> torch.Tensor:
    """(frames, 10) codes -> (frames + 9, 10): codebook k is shifted down by k."""
    n, books = codes.shape
    rows = torch.full((n + books - 1, books), bos_id, dtype=torch.long)
    for k in range(books):
        rows[k: k + n, k] = codes[:, k]
    return rows


def delayed_target(codes: torch.Tensor, silence_frame: list, eos_id: int, bos_id: int):
    """Speech codes -> the frames the model reads and the labels it is scored on.

    Matches what `generate` produces: three silent frames (given, not scored),
    the speech, then one end-of-audio code per codebook.
    """
    silence = torch.tensor(silence_frame, dtype=torch.long).repeat(SILENCE_FRAMES, 1)
    eos = torch.full((1, codes.shape[1]), eos_id, dtype=torch.long)
    rows = _delay(torch.cat([silence, codes.long(), eos]), bos_id)
    labels = rows.masked_fill(rows == bos_id, -100)
    labels[:SILENCE_FRAMES] = -100
    return rows, labels


def build_example(tokenizer, text: str, codes: torch.Tensor, config, ref_codes=None, embedding=None) -> dict:
    """voice sample (codes or embedding) + text -> speech, in the prompt format of the model."""
    audio_id, speaker_id = config.audio_token_id, config.speaker_token_id
    prompt = (
        "<|loudness_unknown|><|fmax_unknown|><|speaking_rate_unknown|>"
        f"{tokenizer.bos_token}{text}{tokenizer.eos_token}"
    )
    text_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    rows, row_labels = delayed_target(
        codes, config.silence_frame, config.audio_stream_eos_id, config.audio_stream_bos_id
    )
    frames = [rows]
    if ref_codes is not None:
        ref_rows = _delay(ref_codes.long(), config.audio_stream_bos_id)
        voice_ids = [audio_id] * len(ref_rows)
        frames.insert(0, ref_rows)
    elif embedding is not None:
        voice_ids = [speaker_id]
    else:
        voice_ids = []
    prefix = voice_ids + text_ids
    no_labels = torch.full((len(prefix), rows.shape[1]), -100, dtype=torch.long)
    return {
        "input_ids": torch.tensor(prefix + [audio_id] * len(rows)),
        "audio_input_ids": torch.cat(frames),
        "labels": torch.cat([no_labels, row_labels]),
        "embedding": embedding if ref_codes is None else None,
    }


def collate(examples: list, pad_id: int, bos_id: int) -> dict:
    """Right-pad a batch. The model is causal, so padding after the speech is inert."""
    seq = max(len(e["input_ids"]) for e in examples)
    aud = max(len(e["audio_input_ids"]) for e in examples)
    books = examples[0]["labels"].shape[1]
    batch = {
        "input_ids": torch.full((len(examples), seq), pad_id, dtype=torch.long),
        "attention_mask": torch.zeros((len(examples), seq), dtype=torch.long),
        "audio_input_ids": torch.full((len(examples), aud, books), bos_id, dtype=torch.long),
        "audio_input_ids_mask": torch.zeros((len(examples), aud), dtype=torch.bool),
        "labels": torch.full((len(examples), seq, books), -100, dtype=torch.long),
    }
    embeddings = []
    for i, e in enumerate(examples):
        n, a = len(e["input_ids"]), len(e["audio_input_ids"])
        batch["input_ids"][i, :n] = e["input_ids"]
        batch["attention_mask"][i, :n] = 1
        batch["audio_input_ids"][i, :a] = e["audio_input_ids"]
        batch["audio_input_ids_mask"][i, :a] = True
        batch["labels"][i, :n] = e["labels"]
        if e["embedding"] is not None:
            embeddings.append(e["embedding"])
    if embeddings:
        batch["speaker_embeddings"] = torch.stack(embeddings)
    return batch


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


def encode_shard(data_root: str, model, model_id: str, revision, max_audio_s: float, cache_path: str) -> list:
    """Clips -> codec codes and speaker embeddings, once per job. Loads and frees the codec."""
    if os.path.exists(cache_path):
        return torch.load(cache_path, weights_only=True)
    import soundfile as sf
    from transformers import AutoProcessor

    device = _device()
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, device_map=device)
    rows = []
    with open(os.path.join(data_root, "data.jsonl"), encoding="utf-8") as f:
        examples = [json.loads(line) for line in f if line.strip()]
    for ex in examples:
        wav, sr = sf.read(os.path.join(data_root, ex["audio"]), dtype="float32")
        if sr != SAMPLE_RATE or wav.ndim != 1:
            raise ValueError(f"{ex['audio']}: expected {SAMPLE_RATE} Hz mono; build_shards.py resamples for you")
        if len(wav) / sr > max_audio_s:
            continue
        codes = processor._process_audio([wav], sampling_rate=SAMPLE_RATE)[0]
        features = processor.feature_extractor(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(device)
        with torch.no_grad():
            embedding = model.get_speaker_embeddings(
                features.input_features, features.input_features_mask
            ).speaker_embeddings[0]
        rows.append({
            "codes": codes.to(torch.int16).cpu(), "embedding": embedding.float().cpu(),
            "text": ex["text"], "voice": ex["voice"], "split": ex.get("split", "train"),
        })
    del processor
    _free()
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


def _examples(rows, all_rows, voices, tokenizer, config, max_ref_frames, rng, ref_share):
    """Condition each clip on its voice: another clip as a sample, or the voice's embedding."""
    pool = {}
    for r in all_rows:
        if r["split"] == "train":
            pool.setdefault(r["voice"], []).append(r)
    out = []
    for r in rows:
        others = [o for o in pool.get(r["voice"], []) if o is not r]
        ref = None
        if others and rng.random() < ref_share:
            ref = rng.choice(others)["codes"][:max_ref_frames]
        out.append(build_example(
            tokenizer, r["text"], r["codes"], config, ref_codes=ref, embedding=voices[r["voice"]],
        ))
    return out


# ── model ───────────────────────────────────────────────────────────────────
def _load_model(model_id: str, revision, lora_rank: int):
    if "model" in _CACHE:
        return _CACHE["model"], _CACHE["tokenizer"]
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Zonos3MiniForConditionalGeneration

    cuda = torch.cuda.is_available()
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    base = Zonos3MiniForConditionalGeneration.from_pretrained(
        model_id, revision=revision, dtype=torch.bfloat16 if cuda else torch.float32,
    ).to(_device())
    base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(
        r=lora_rank, lora_alpha=lora_rank, lora_dropout=0.0, bias="none", target_modules=LORA_TARGETS,
    ))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()          # small updates are lost in bf16
    # Checkpointing needs a gradient path from the (frozen) embeddings.
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    _CACHE["model"], _CACHE["tokenizer"] = model, tokenizer
    return model, tokenizer


def _loss(model, batch: dict) -> torch.Tensor:
    device = _device()
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        return model(**batch, use_cache=False).loss


@torch.no_grad()
def held_out_loss(model, examples: list, pad_id: int, bos_id: int, batch_size: int):
    if not examples:
        return None
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(examples), batch_size):
        chunk = examples[i: i + batch_size]
        batch = collate(chunk, pad_id, bos_id)
        scored = int((batch["labels"] != -100).sum())
        total += float(_loss(model, batch)) * scored
        n += scored
    return total / n


def make_fl_adapter(
    model_id: str = "Zyphra/ZONOS3-Mini",
    revision=None,
    lora_rank: int = 32,
    max_audio_s: float = 15.0,
    max_ref_s: float = 10.0,
    max_batch_size: int = 8,
    max_lr: float = 1e-4,
    ref_share: float = 0.5,
    keep_best: bool = True,
):
    """Build fl_train_model for a ZONOS3-Mini voice job."""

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
            os.path.dirname(out_dir.rstrip("/")), f"zonos3_codes_{env.get('JOB_ID', 'job')}.pt")
        rows = encode_shard(data_root, model, model_id, revision, max_audio_s, cache_path)
        train = [r for r in rows if r["split"] == "train"]
        held = [r for r in rows if r["split"] != "train"]
        if not train:
            raise ValueError("no usable training clips in the shard (all longer than max_audio_s?)")
        voices = voice_embeddings(rows)
        held = [r for r in held if r["voice"] in voices]

        seed = int(env.get("CURRENT_ROUND", 0) or 0)
        torch.manual_seed(seed)
        rng = random.Random(seed)
        max_ref = int(max_ref_s * FRAME_RATE)
        pad_id, bos_id = config.pad_token_id, config.audio_stream_bos_id
        batch_size = max(1, min(int(env["batch_size"]), max_batch_size))
        # Held-out clips keep the same conditioning every round, so losses compare.
        held_examples = _examples(held, rows, voices, tokenizer, config, max_ref, random.Random(0), ref_share)

        before = held_out_loss(model, held_examples, pad_id, bos_id, batch_size)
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
            # New voice samples every epoch: the model must follow the voice, not one clip.
            examples = _examples(train, rows, voices, tokenizer, config, max_ref, rng, ref_share)
            # Neighbours in length share a batch (less padding), batches are shuffled.
            order = sorted(range(len(examples)), key=lambda i: len(examples[i]["input_ids"]) + rng.random() * 40)
            batches = [order[i: i + batch_size] for i in range(0, len(order), batch_size)]
            rng.shuffle(batches)
            for ids in batches:
                for group in optimizer.param_groups:
                    group["lr"] = lr * min(1.0, (step + 1) / warmup)
                loss = _loss(model, collate([examples[i] for i in ids], pad_id, bos_id))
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

        after = held_out_loss(model, held_examples, pad_id, bos_id, batch_size)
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
