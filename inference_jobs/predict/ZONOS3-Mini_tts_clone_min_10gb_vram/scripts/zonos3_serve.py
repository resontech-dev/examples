"""ZONOS3-Mini: text in, 44.1 kHz speech out, in a stock voice or a cloned one.

Request (JSON via ``client.predict_json``), only ``text`` is required:

    {"text": "Привіт! Як справи?",
     "language": "uk",                     # 43 languages; default from init_args
     "voice": "myvoice",                      # a trained voice or a stock one; see health()
     "reference_audio_b64": "<WAV/FLAC/OGG/MP3>",   # clone this clip instead of `voice`
     "reference_consent": true,            # required with a clip: the speaker agreed
     "guidance_scale": 1.5,                # how strongly to hold the voice; 1 = off, twice as fast
     "speaking_rate": 26,                  # UTF-8 bytes per second; Cyrillic letters are 2 bytes
     "temperature": 0.75, "seed": 7}

A bare text body is treated as {"text": <body>}.

Response:

    {"audio_b64": "<base64 WAV>", "sample_rate": 44100, "duration_s": 3.2,
     "voice": "myvoice", "language": "uk", "seed": 7, "elapsed_ms": 1900.0}
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import random
import re
import threading
import time
from typing import Any

import numpy as np
import torch

VOICE_KEY = "voice_embedding."        # adapter entries written by ZONOS3-Mini_voice_lora


class Zonos3TTS:
    def __init__(
        self,
        model_id: str = "Zyphra/ZONOS3-Mini",
        revision: str | None = None,
        default_language: str = "uk",
        default_voice: str | None = None,
        guidance_scale: float = 1.5,
        max_chars: int = 4000,
        max_chars_per_chunk: int = 280,
        max_reference_s: float = 60.0,
        pause_s: float = 0.15,
        lora_alpha: int | None = None,
    ) -> None:
        from huggingface_hub import hf_hub_download
        from transformers import AutoProcessor, Zonos3MiniForConditionalGeneration

        self.model_id, self.revision = model_id, revision
        self.default_language = default_language
        self.default_voice = default_voice
        self.guidance_scale = float(guidance_scale)
        self.max_chars = int(max_chars)
        self.max_chars_per_chunk = int(max_chars_per_chunk)
        self.max_reference_s = float(max_reference_s)
        self.pause_s = float(pause_s)
        self.lora_alpha = lora_alpha
        self._lock = threading.Lock()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        # The processor brings the ZAC-1 codec with it (5.3 GB, separate repo).
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision, device_map=self.device)
        self.model = Zonos3MiniForConditionalGeneration.from_pretrained(
            model_id, revision=revision, dtype=dtype,
        ).to(self.device).eval()
        self.sample_rate = self.processor.codec_feature_extractor.sampling_rate

        # Stock voices: codec codes of short clips, a few KB each, fetched on first use.
        with open(hf_hub_download(model_id, "voices/voices.json", revision=revision), encoding="utf-8") as f:
            self.stock_voices = sorted(json.load(f))
        self.trained_voices: dict[str, torch.Tensor] = {}
        self._stock_codes: dict[str, torch.Tensor] = {}

    # ── fine-tuned voice ────────────────────────────────────────────────────
    def load_weights(self, local_path: str) -> None:
        """Merge an adapter trained by `training/nvflare/ZONOS3-Mini_voice_lora`.

        GLOBAL_MODEL.pt also carries one speaker embedding per trained voice, so
        the new voices can be requested by name with no reference clip.
        """
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

        state = torch.load(local_path, map_location="cpu", weights_only=True)
        state = {k: torch.as_tensor(v) for k, v in state.get("model", state).items()}
        voices = {k[len(VOICE_KEY):]: v.float() for k, v in state.items() if k.startswith(VOICE_KEY)}
        lora = {k: v for k, v in state.items() if not k.startswith(VOICE_KEY)}
        lora_a = {k: v for k, v in lora.items() if "lora_A" in k}
        if not lora_a:
            raise ValueError(f"{local_path} holds no LoRA weights")
        prefix = "base_model.model."
        targets = sorted({k.split(".lora_A")[0].removeprefix(prefix) for k in lora_a})
        rank = next(iter(lora_a.values())).shape[0]
        model = get_peft_model(self.model, LoraConfig(
            r=rank, lora_alpha=self.lora_alpha or rank, target_modules=targets,
        ))
        result = set_peft_model_state_dict(model, lora)
        if getattr(result, "unexpected_keys", None):
            raise ValueError(f"adapter does not match {self.model_id}: {result.unexpected_keys[:3]}")
        self.model = model.merge_and_unload().eval()
        self.trained_voices = voices
        if self.default_voice is None and voices:
            self.default_voice = sorted(voices)[0]

    # ── requests ────────────────────────────────────────────────────────────
    def predict(self, data: bytes) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = _parse_request(data)
        text = " ".join(str(req.get("text") or "").split())
        if not text:
            raise ValueError("missing 'text' field")
        if len(text) > self.max_chars:
            raise ValueError(f"text is {len(text)} characters, the limit is {self.max_chars}; send it in parts")
        language = str(req.get("language") or self.default_language)
        guidance = float(req.get("guidance_scale") or self.guidance_scale)
        seed = int(req["seed"]) if req.get("seed") is not None else random.randrange(2**31)
        conditions = {k: float(req[k]) for k in ("speaking_rate", "loudness", "fmax") if req.get(k) is not None}

        with self._lock, torch.inference_mode():
            voice, voice_kwargs = self._voice(req)
            torch.manual_seed(seed)
            parts = [
                self._speak(chunk, language, voice_kwargs, guidance, conditions, req)
                for chunk in split_text(spell_out(text, language), self.max_chars_per_chunk)
            ]
        gap = np.zeros(int(self.pause_s * self.sample_rate), dtype="float32")
        audio = np.concatenate([x for p in parts for x in (p, gap)][:-1])
        if not len(audio):
            raise RuntimeError("the model produced no speech; try another seed or rephrase the text")
        return {
            "audio_b64": _wav_b64(audio, self.sample_rate),
            "sample_rate": self.sample_rate,
            "duration_s": round(len(audio) / self.sample_rate, 2),
            "voice": voice, "language": language, "seed": seed,
            "model_id": self.model_id,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _voice(self, req: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
        """Which voice to use -> (name, processor arguments that carry it)."""
        if req.get("reference_audio_b64"):
            if req.get("reference_consent") is not True:
                raise ValueError(
                    "set \"reference_consent\": true to confirm that the speaker in the clip "
                    "agreed to have their voice cloned"
                )
            wav = _decode_audio(req["reference_audio_b64"], self.sample_rate, self.max_reference_s)
            codes = self.processor._process_audio([wav], sampling_rate=self.sample_rate)
            return "reference", {"speaker_audio_codes": codes}
        voice = req.get("voice") or self.default_voice
        if voice is None:
            return None, {}                       # the model picks a voice itself
        if voice in self.trained_voices:
            return voice, {"speaker_embeddings": self.trained_voices[voice][None]}
        if voice in self.stock_voices:
            if voice not in self._stock_codes:
                from huggingface_hub import hf_hub_download
                from safetensors.torch import load_file

                path = hf_hub_download(self.model_id, f"voices/{voice}.safetensors", revision=self.revision)
                self._stock_codes[voice] = load_file(path)["codes"]
            return voice, {"speaker_audio_codes": [self._stock_codes[voice]]}
        known = sorted(self.trained_voices) + self.stock_voices
        raise ValueError(f"unknown voice {voice!r}; one of {known}, or send reference_audio_b64")

    def _speak(self, text, language, voice_kwargs, guidance, conditions, req) -> np.ndarray:
        content = [{"type": "text", "text": text}]
        if voice_kwargs:
            content.insert(0, {"type": "audio"})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, return_dict=True,
            processor_kwargs={
                "text_normalization": False,      # spell_out() has done it
                "condition_values": conditions or None,
                **voice_kwargs,
            },
        ).to(self.device)
        options: dict[str, Any] = {}
        if voice_kwargs and guidance != 1:
            options["guidance_scale"] = guidance
        if req.get("temperature") is not None:
            options["temperature"] = float(req["temperature"])
        # 15 frames per second; slow speech is about 8 characters per second.
        options["max_new_tokens"] = min(2000, 60 + int(len(text) / 8 * 15))
        out = self.model.generate(**inputs, return_dict_in_generate=True, **options)
        audio = self.processor.decode(out.audio_sequences, out.sequences)
        return audio[0].float().cpu().numpy()

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok", "model_id": self.model_id, "device": self.device,
            "trained_voices": sorted(self.trained_voices), "stock_voices": self.stock_voices,
            "default_voice": self.default_voice, "default_language": self.default_language,
        }


def spell_out(text: str, language: str) -> str:
    """Numbers, dates and units as words: the model reads text exactly as written.

    zyphra_textnorm covers en, zh, ja, ko, de, es, fr, it, pt. For the other
    languages num2words writes plain numbers out in the nominative case; write
    dates, prices and inflected numerals in words yourself.
    """
    import zyphra_textnorm

    if zyphra_textnorm.supported(language):
        return zyphra_textnorm.normalize(text, language)
    if not re.search(r"\d", text):
        return text
    from num2words import num2words

    def words(m: re.Match) -> str:
        number = m.group().replace(",", ".")
        try:
            return num2words(float(number) if "." in number else int(number), lang=language)
        except NotImplementedError:
            return m.group()

    text = re.sub(r"(?<=\d)[ \u00a0\u202f](?=\d{3}\b)", "", text)      # 12 500 -> 12500
    return re.sub(r"\d+(?:[.,]\d+)?", words, text)


def split_text(text: str, limit: int) -> list[str]:
    """Sentences packed into chunks of up to `limit` characters."""
    pieces = []
    for sentence in re.split(r"(?<=[.!?…。！？])\s+", text):
        while len(sentence) > limit:
            cut = max(sentence.rfind(s, 0, limit) for s in (", ", "; ", " — ", ": "))
            if cut < limit // 3:
                cut = sentence.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit - 1
            pieces.append(sentence[: cut + 1].strip())
            sentence = sentence[cut + 1:].strip()
        if sentence:
            pieces.append(sentence)
    chunks: list[str] = []
    for p in pieces:
        if chunks and len(chunks[-1]) + 1 + len(p) <= limit:
            chunks[-1] += " " + p
        else:
            chunks.append(p)
    return chunks


def _parse_request(data: bytes) -> dict[str, Any]:
    try:
        req = json.loads(data.decode("utf-8"))
        if isinstance(req, dict):
            return req
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass
    return {"text": data.decode("utf-8", errors="replace")}


def _decode_audio(blob_b64: str, sample_rate: int, max_s: float) -> np.ndarray:
    import soundfile as sf
    from math import gcd
    from scipy.signal import resample_poly

    if blob_b64.startswith("data:"):
        blob_b64 = blob_b64.split(",", 1)[-1]
    try:
        wav, sr = sf.read(io.BytesIO(base64.b64decode(blob_b64)), dtype="float32", always_2d=True)
    except (binascii.Error, ValueError, sf.LibsndfileError) as exc:
        raise ValueError("reference_audio_b64 is not a base64 WAV, FLAC, OGG or MP3 file") from exc
    wav = wav.mean(axis=1)[: int(max_s * sr)]
    if len(wav) < 2 * sr:
        raise ValueError("the reference clip is shorter than 2 s; 10-30 s of clean speech works best")
    if sr != sample_rate:
        g = gcd(sample_rate, sr)
        wav = resample_poly(wav, sample_rate // g, sr // g).astype("float32")
    return wav


def _wav_b64(audio: np.ndarray, sample_rate: int) -> str:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")
