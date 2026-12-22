"""HolosTTS: Ukrainian text in, 24 kHz speech out, in a voice cloned from one clip.

Request (JSON via ``client.predict_json``):

    {"text": "Привіт! Як справи?",
     "reference_audio_b64": "<WAV/FLAC/OGG/MP3>",   # the voice to speak with
     "reference_consent": true,            # required with a clip: the speaker agreed
     "voice": "...",                       # a preset instead of a clip; off by default
     "speed": 1.0}                         # above 1 is faster

Mark a stress yourself with U+0301 after the vowel ("за\u0301мок") where the
automatic choice is wrong. The model speaks Ukrainian only: Latin letters are
refused, write names and abbreviations in Cyrillic.

Response:

    {"audio_b64": "<base64 WAV>", "sample_rate": 24000, "duration_s": 3.2,
     "voice": "reference", "phonemes": "...", "elapsed_ms": 90.0}
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import re
import tempfile
import threading
import time
from typing import Any

import numpy as np
import torch

SAMPLE_RATE = 24000
ACUTE = "\u0301"


class HolosUkrainianTTS:
    def __init__(
        self,
        model_id: str = "patriotyk/HolosTTS",
        revision: str | None = None,
        allow_preset_voices: bool = False,
        default_voice: str | None = None,
        max_chars: int = 5000,
        max_chars_per_chunk: int = 250,
        max_reference_s: float = 30.0,
        pause_s: float = 0.2,
    ) -> None:
        from holos.models import HolosTTS, VoiceEncoder
        from huggingface_hub import hf_hub_download
        from ukrainian_word_stress import Stressifier

        self.model_id = model_id
        self.max_chars = int(max_chars)
        self.max_chars_per_chunk = int(max_chars_per_chunk)
        self.max_reference_s = float(max_reference_s)
        self.pause_s = float(pause_s)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._lock = threading.Lock()

        # Local paths on purpose: given a repo name, the package ignores a failed
        # download of voice_encoder.pt and goes on with random weights.
        def file(name: str) -> str:
            return hf_hub_download(model_id, name, revision=revision)

        self.model = HolosTTS(file("holos.pt"), device=self.device, voices_path=file("voices.pt"))
        self.encoder = VoiceEncoder(file("voice_encoder.pt"), device=self.device)
        self.stressify = Stressifier()
        self.voices = self.model.list_voices() if allow_preset_voices else []
        self.default_voice = default_voice

    def predict(self, data: bytes) -> dict[str, Any]:
        t0 = time.perf_counter()
        req = _parse_request(data)
        text = " ".join(str(req.get("text") or "").split())
        if not text:
            raise ValueError("missing 'text' field")
        if len(text) > self.max_chars:
            raise ValueError(f"text is {len(text)} characters, the limit is {self.max_chars}; send it in parts")
        latin = re.findall(r"[A-Za-z]+", text)
        if latin:
            raise ValueError(f"HolosTTS speaks Ukrainian only; write these in Cyrillic: {', '.join(latin[:5])}")
        speed = float(req.get("speed") or 1.0)
        if not 0.5 <= speed <= 2.0:
            raise ValueError("speed must be between 0.5 and 2.0")

        with self._lock, torch.inference_mode():
            name, voice = self._voice(req)
            phonemes = [self.phonemes(chunk) for chunk in split_text(spell_out(text), self.max_chars_per_chunk)]
            parts = [self.model.generate(p, voice=voice, speed=speed).flatten().float().cpu().numpy() for p in phonemes]
        gap = np.zeros(int(self.pause_s * SAMPLE_RATE), dtype="float32")
        audio = np.concatenate([x for p in parts for x in (p, gap)][:-1])
        return {
            "audio_b64": _wav_b64(audio, SAMPLE_RATE),
            "sample_rate": SAMPLE_RATE,
            "duration_s": round(len(audio) / SAMPLE_RATE, 2),
            "voice": name, "phonemes": " ".join(phonemes), "model_id": self.model_id,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    def phonemes(self, text: str) -> str:
        """Stress marks, then IPA: what the model was trained on. Your own marks win."""
        from ipa_uk import ipa

        words = text.split(" ")
        marked = {i for i, w in enumerate(words) if ACUTE in w}
        stressed = self.stressify(text.replace(ACUTE, "")).split(" ")
        if marked and len(stressed) == len(words):
            stressed = [words[i] if i in marked else w for i, w in enumerate(stressed)]
        return ipa(" ".join(stressed))

    def _voice(self, req: dict[str, Any]):
        if req.get("reference_audio_b64"):
            if req.get("reference_consent") is not True:
                raise ValueError(
                    "set \"reference_consent\": true to confirm that the speaker in the clip "
                    "agreed to have their voice cloned"
                )
            wav = _decode_audio(req["reference_audio_b64"], SAMPLE_RATE, self.max_reference_s)
            with tempfile.NamedTemporaryFile(suffix=".wav") as f:      # the encoder reads files
                f.write(base64.b64decode(_wav_b64(wav, SAMPLE_RATE)))
                f.flush()
                return "reference", self.encoder(f.name)
        name = req.get("voice") or self.default_voice
        if name in self.voices:
            return name, name
        raise ValueError(
            "send reference_audio_b64 with a clip of the voice"
            + (f", or a voice from {self.voices}" if self.voices else "")
        )

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "model_id": self.model_id, "device": self.device, "voices": self.voices}


def spell_out(text: str) -> str:
    """Plain numbers as words in the nominative case; write dates and prices in words yourself."""
    if not re.search(r"\d", text):
        return text
    from num2words import num2words

    def words(m: re.Match) -> str:
        number = m.group().replace(",", ".")
        return num2words(float(number) if "." in number else int(number), lang="uk")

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
