"""Qwen3-TTS Base: text in, 24 kHz speech out, in a trained voice or a cloned one.

Request (JSON via ``client.predict_json``), only ``text`` is required once a
voice is loaded:

    {"text": "Good morning, this is a test.",
     "language": "en",                     # name or code; "auto" lets the model decide
     "voice": "myvoice",                      # a voice trained with Qwen3-TTS-0.6B_voice_lora
     "reference_audio_b64": "<WAV/FLAC/OGG/MP3>",   # clone this clip instead of `voice`
     "reference_text": "What the clip says.",       # optional, makes the clone closer
     "reference_consent": true,            # required with a clip: the speaker agreed
     "temperature": 0.9, "seed": 7}

A bare text body is treated as {"text": <body>}. The Base model has no stock
voices: without a trained adapter every request needs a reference clip.

Response:

    {"audio_b64": "<base64 WAV>", "sample_rate": 24000, "duration_s": 3.2,
     "voice": "myvoice", "language": "English", "seed": 7, "elapsed_ms": 1900.0}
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

VOICE_KEY = "voice_embedding."        # adapter entries written by Qwen3-TTS-0.6B_voice_lora
FRAME_RATE = 12.5
LANGUAGES = {
    "zh": "Chinese", "en": "English", "ja": "Japanese", "ko": "Korean", "de": "German",
    "fr": "French", "ru": "Russian", "pt": "Portuguese", "es": "Spanish", "it": "Italian",
}


class Qwen3TTS:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        revision: str | None = None,
        default_language: str = "auto",
        default_voice: str | None = None,
        max_chars: int = 4000,
        max_chars_per_chunk: int = 300,
        max_reference_s: float = 30.0,
        pause_s: float = 0.15,
        lora_alpha: int | None = None,
    ) -> None:
        from qwen_tts import Qwen3TTSModel

        self.model_id = model_id
        self.default_language = default_language
        self.default_voice = default_voice
        self.max_chars = int(max_chars)
        self.max_chars_per_chunk = int(max_chars_per_chunk)
        self.max_reference_s = float(max_reference_s)
        self.pause_s = float(pause_s)
        self.lora_alpha = lora_alpha
        self.trained_voices: dict[str, torch.Tensor] = {}
        self._lock = threading.Lock()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tts = Qwen3TTSModel.from_pretrained(
            model_id, revision=revision, device_map=self.device, attn_implementation="sdpa",
            dtype=torch.bfloat16 if self.device == "cuda" else torch.float32,
        )
        self.tts.model.eval()

    # ── fine-tuned voice ────────────────────────────────────────────────────
    def load_weights(self, local_path: str) -> None:
        """Merge an adapter trained by `training/nvflare/Qwen3-TTS-0.6B_voice_lora`.

        GLOBAL_MODEL.pt also carries one speaker embedding per trained voice, so
        the new voices can be requested by name with no reference clip.
        """
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

        state = torch.load(local_path, map_location="cpu", weights_only=True)
        state = {k: torch.as_tensor(v) for k, v in state.get("model", state).items()}
        voices = {k[len(VOICE_KEY):]: v.float() for k, v in state.items() if k.startswith(VOICE_KEY)}
        lora = {k: v for k, v in state.items() if not k.startswith(VOICE_KEY)}
        lora_a = {k: v for k, v in lora.items() if "lora_A" in k}
        if not lora_a or not voices:
            raise ValueError(f"{local_path} is not an adapter from Qwen3-TTS-0.6B_voice_lora")
        prefix = "base_model.model."
        targets = sorted({k.split(".lora_A")[0].removeprefix(prefix) for k in lora_a})
        rank = next(iter(lora_a.values())).shape[0]
        hidden = self.tts.model.config.talker_config.hidden_size
        if any(v.numel() != hidden for v in voices.values()):
            raise ValueError(f"the adapter was trained on a model of another size than {self.model_id}")
        model = get_peft_model(self.tts.model, LoraConfig(
            r=rank, lora_alpha=self.lora_alpha or rank, target_modules=targets,
        ))
        result = set_peft_model_state_dict(model, lora)
        if getattr(result, "unexpected_keys", None):
            raise ValueError(f"adapter does not match {self.model_id}: {result.unexpected_keys[:3]}")
        self.tts.model = model.merge_and_unload().eval()
        self.trained_voices = voices
        if self.default_voice is None:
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
        language = self._language(str(req.get("language") or self.default_language))
        seed = int(req["seed"]) if req.get("seed") is not None else random.randrange(2**31)
        options = {k: float(req[k]) for k in ("temperature", "top_p", "repetition_penalty") if req.get(k) is not None}

        with self._lock, torch.inference_mode():
            voice, prompt = self._voice(req)
            torch.manual_seed(seed)
            parts = [self._speak(chunk, language, prompt, options) for chunk in split_text(text, self.max_chars_per_chunk)]
        rate = parts[0][1]
        gap = np.zeros(int(self.pause_s * rate), dtype="float32")
        audio = np.concatenate([x for wav, _ in parts for x in (np.asarray(wav, dtype="float32"), gap)][:-1])
        if not len(audio):
            raise RuntimeError("the model produced no speech; try another seed or rephrase the text")
        return {
            "audio_b64": _wav_b64(audio, rate),
            "sample_rate": rate,
            "duration_s": round(len(audio) / rate, 2),
            "voice": voice, "language": language, "seed": seed,
            "model_id": self.model_id,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def _language(self, value: str) -> str:
        name = LANGUAGES.get(value.lower(), value.capitalize())
        if name != "Auto" and name not in LANGUAGES.values():
            raise ValueError(f"language {value!r} is not supported; one of auto, {', '.join(LANGUAGES)}")
        return name

    def _voice(self, req: dict[str, Any]) -> tuple[str, Any]:
        """Which voice to use -> (name, prompt item that carries it)."""
        from qwen_tts import VoiceClonePromptItem

        if req.get("reference_audio_b64"):
            if req.get("reference_consent") is not True:
                raise ValueError(
                    "set \"reference_consent\": true to confirm that the speaker in the clip "
                    "agreed to have their voice cloned"
                )
            wav = _decode_audio(req["reference_audio_b64"], 24000, self.max_reference_s)
            words = str(req.get("reference_text") or "").strip()
            return "reference", self.tts.create_voice_clone_prompt(
                ref_audio=(wav, 24000), ref_text=words or None, x_vector_only_mode=not words,
            )[0]
        voice = req.get("voice") or self.default_voice
        if voice in self.trained_voices:
            return voice, VoiceClonePromptItem(
                ref_code=None, ref_spk_embedding=self.trained_voices[voice].to(self.device, self.tts.model.dtype),
                x_vector_only_mode=True, icl_mode=False,
            )
        raise ValueError(
            f"unknown voice {voice!r}; trained voices: {sorted(self.trained_voices) or 'none'}. "
            "Send reference_audio_b64 to clone a clip."
        )

    def _speak(self, text: str, language: str, prompt, options: dict[str, float]):
        # About 8 characters a second for slow speech, 3 for Chinese, Japanese and Korean.
        slow = 3 if re.search(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]", text) else 8
        wavs, rate = self.tts.generate_voice_clone(
            text=text, language=language, voice_clone_prompt=[prompt], non_streaming_mode=True,
            max_new_tokens=min(4000, 50 + int(len(text) / slow * FRAME_RATE)), **options,
        )
        return wavs[0], rate

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok", "model_id": self.model_id, "device": self.device,
            "trained_voices": sorted(self.trained_voices), "default_voice": self.default_voice,
            "languages": list(LANGUAGES),
        }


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
