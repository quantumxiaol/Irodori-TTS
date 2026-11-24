"""Adapt the local Irodori runtime to text and reference-audio requests."""

import hashlib
import logging
import tempfile
import threading
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest


@dataclass
class ServiceSettings:
    storage_root: Path
    llama_checkpoint_path: Path
    decoder_checkpoint_path: Path
    device: str
    dtype: str
    compile: bool = False
    compile_backend: str = "inductor"
    max_seq_len: int = 4096
    openai_model_id: str = "v4-large"
    openai_api_key: str | None = field(default=None, repr=False)
    voices_dir: Path | None = None
    compact_context: bool = False
    watermark: bool = False


class InvalidInputError(ValueError):
    """A request cannot be synthesized using this checkpoint."""


@dataclass
class Generation:
    text: str
    reference: bytes | Path | None = None
    caption: str | None = None
    seed: int | None = None
    chunk_length: int = 300
    iterative_prompt: bool = True
    use_memory_cache: str = "off"


def split_text(text: str, limit: int):
    """Prefer punctuation/word boundaries while respecting the UTF-8 byte limit."""
    start = 0
    boundary = 0
    used = 0
    i = 0
    while i < len(text):
        char = text[i]
        size = len(char.encode("utf-8"))
        if used + size > limit and i > start:
            end = boundary if boundary > start else i
            if chunk := text[start:end].strip():
                yield chunk
            start = i = end
            used = 0
            continue
        used += size
        i += 1
        if char.isspace() or char in "。！？、，,.!?；;":
            boundary = i
    if chunk := text[start:].strip():
        yield chunk


def fit_token_limit(text, tokenizer, limit, *, split):
    if tokenizer.encode(text).numel() <= limit:
        yield text
    elif split and len(text) > 1:
        # A Fish byte budget can exceed this checkpoint's tokenizer budget.
        # Reduce it recursively, keeping punctuation boundaries where possible.
        byte_limit = max(1, len(text.encode("utf-8")) // 2)
        for part in split_text(text, byte_limit):
            yield from fit_token_limit(part, tokenizer, limit, split=True)
    else:
        raise InvalidInputError(f"Input exceeds the {limit}-token limit per segment.")


class ModelManager:
    def __init__(self, settings: ServiceSettings):
        self.settings = settings
        self.device = settings.device
        self.dtype = settings.dtype
        self.runtime = None
        self.lock = threading.Lock()

    @property
    def loaded(self):
        return self.runtime is not None

    def _load(self):
        if self.runtime is None:
            checkpoint = self.settings.llama_checkpoint_path
            if checkpoint.is_dir():
                checkpoint = checkpoint / "model.safetensors"
            self.runtime = InferenceRuntime.from_key(
                RuntimeKey(
                    checkpoint=str(checkpoint),
                    codec_repo=str(self.settings.decoder_checkpoint_path),
                    model_device=self.device,
                    model_precision={"float16": "fp16", "float32": "fp32"}[self.dtype],
                    compile_model=self.settings.compile,
                    compile_backend=self.settings.compile_backend,
                    compact_context=self.settings.compact_context,
                    watermark=self.settings.watermark,
                )
            )
        return self.runtime

    def iter_audio(self, request: Generation):
        text = request.text.replace("<|speaker:0|>", "").strip()
        if not text:
            raise InvalidInputError("Speech input cannot be blank.")
        with self.lock, ExitStack() as stack:
            runtime = self._load()
            path = request.reference
            cache_key = None
            if path is not None and request.use_memory_cache == "on":
                raw = path.read_bytes() if isinstance(path, Path) else path
                cache_key = hashlib.sha256(raw).hexdigest()
            if isinstance(path, bytes):
                tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="irodori-ref-"))
                ref_path = Path(tmp) / "reference.audio"
                ref_path.write_bytes(path)
                path = ref_path
            limit = min(self.settings.max_seq_len, runtime.default_text_max_len)
            chunks = split_text(text, request.chunk_length) if request.iterative_prompt else (text,)
            segments = (
                segment
                for chunk in chunks
                for segment in fit_token_limit(
                    chunk, runtime.tokenizer, limit, split=request.iterative_prompt
                )
            )
            for i, chunk in enumerate(segments):
                result = runtime.synthesize(
                    SamplingRequest(
                        text=chunk,
                        caption=request.caption,
                        ref_wav=str(path) if path else None,
                        no_ref=path is None,
                        seed=None if request.seed is None else request.seed + i,
                        max_text_len=limit,
                        cache_reference=request.use_memory_cache == "on",
                        reference_content_hash=cache_key,
                    ),
                    log_fn=logging.getLogger("uvicorn.error").info,
                )
                audio = result.audio.detach().float().cpu().numpy().reshape(-1)
                if not audio.size or not np.isfinite(audio).all():
                    raise RuntimeError("Irodori generated invalid audio.")
                yield result.sample_rate, audio

    def infer(self, request: Generation):
        segments = list(self.iter_audio(request))
        if not segments:
            raise InvalidInputError("Speech input cannot be blank.")
        return segments[0][0], np.concatenate([audio for _, audio in segments])
