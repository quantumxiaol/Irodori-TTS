"""Adapt the local Irodori runtime to text and reference-audio requests."""

import hashlib
import logging
import math
import tempfile
import threading
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

import numpy as np

from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

from .batching import SynthesisBatcher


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
    cache_time_conditioning: bool = False
    default_num_steps: int | None = None
    max_batch_size: int = 1
    batch_wait_ms: float = 20.0
    codec_device: str = "cpu"
    codec_precision: str = "fp32"

    def __post_init__(self):
        if self.default_num_steps is not None and self.default_num_steps < 1:
            raise ValueError("The default number of sampling steps must be positive.")
        if self.max_batch_size < 1:
            raise ValueError("The maximum batch size must be positive.")
        if not math.isfinite(self.batch_wait_ms) or self.batch_wait_ms < 0:
            raise ValueError("The batch wait in milliseconds must be finite and nonnegative.")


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
    num_steps: int | None = None
    cancel_event: threading.Event | None = field(default=None, repr=False, compare=False)
    reference_content_hash: str | None = None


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
        self.load_lock = threading.Lock()
        self.batcher = (
            SynthesisBatcher(settings.max_batch_size, settings.batch_wait_ms, self._synthesize)
            if settings.max_batch_size > 1
            else None
        )

    def close(self):
        if self.batcher is not None:
            self.batcher.close()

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
                    codec_device=self.settings.codec_device,
                    codec_precision=self.settings.codec_precision,
                    compile_model=self.settings.compile,
                    compile_backend=self.settings.compile_backend,
                    compact_context=self.settings.compact_context,
                    watermark=self.settings.watermark,
                    cache_time_conditioning=self.settings.cache_time_conditioning,
                )
            )
        return self.runtime

    def _synthesize(self, requests):
        if len(requests) > 1:
            logging.getLogger("uvicorn.error").info("[runtime] batch_size=%d", len(requests))
        return self.runtime.synthesize_batch(
            requests, log_fn=logging.getLogger("uvicorn.error").info
        )

    def iter_audio(self, request: Generation, *, batch_segments: bool = False):
        text = request.text.replace("<|speaker:0|>", "").strip()
        if not text:
            raise InvalidInputError("Speech input cannot be blank.")
        with self.load_lock:
            runtime = self._load()
        with ExitStack() as stack:
            path = request.reference
            cache_key = request.reference_content_hash
            if path is not None and request.use_memory_cache == "on" and cache_key is None:
                raw = path.read_bytes() if isinstance(path, Path) else path
                cache_key = hashlib.sha256(raw).hexdigest()
            if isinstance(path, bytes):
                tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="irodori-ref-"))
                ref_path = Path(tmp) / "reference.audio"
                ref_path.write_bytes(path)
                path = ref_path
            limit = min(self.settings.max_seq_len, runtime.default_text_max_len)
            chunks = split_text(text, request.chunk_length) if request.iterative_prompt else (text,)
            steps = (
                request.num_steps
                if request.num_steps is not None
                else self.settings.default_num_steps
            )
            if steps is None:
                # Explicit and implicit checkpoint defaults can share the same batch.
                steps = runtime.default_num_steps

            def segments():
                for chunk in chunks:
                    # Fast tokenizers change padding/truncation state between single and batch calls.
                    with runtime.tokenizer_lock:
                        parts = list(
                            fit_token_limit(
                                chunk, runtime.tokenizer, limit, split=request.iterative_prompt
                            )
                        )
                    yield from parts

            requests = (
                SamplingRequest(
                    text=chunk,
                    caption=request.caption,
                    ref_wav=str(path) if path else None,
                    no_ref=path is None,
                    seed=None if request.seed is None else request.seed + i,
                    max_text_len=limit,
                    cache_reference=request.use_memory_cache == "on",
                    reference_content_hash=cache_key,
                    num_steps=steps,
                )
                for i, chunk in enumerate(segments())
            )
            window = self.settings.max_batch_size if batch_segments else 1
            while group := list(islice(requests, window)):
                if request.cancel_event is not None and request.cancel_event.is_set():
                    return
                results = (
                    self.batcher.run(group, cancel_event=request.cancel_event)
                    if self.batcher
                    else self._synthesize(group)
                )
                for result in results:
                    audio = result.audio.detach().float().cpu().numpy().reshape(-1)
                    if not audio.size or not np.isfinite(audio).all():
                        raise RuntimeError("Irodori generated invalid audio.")
                    yield result.sample_rate, audio

    def infer(self, request: Generation):
        segments = list(self.iter_audio(request, batch_segments=True))
        if not segments:
            raise InvalidInputError("Speech input cannot be blank.")
        if len(segments) == 1:
            return segments[0]
        return segments[0][0], np.concatenate([audio for _, audio in segments])
