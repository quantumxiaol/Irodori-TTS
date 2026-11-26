"""Native Fish-compatible HTTP routes, storage and graceful shutdown."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import logging
import threading
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import soundfile as sf
import torch
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .auth import FishSpeechAPIKeyMiddleware
from .engine import Generation, ModelManager, ServiceSettings
from .openai_api import create_router

logger = logging.getLogger("uvicorn.error")
API_PREFIX = "/fishspeech"
ADMIN_SHUTDOWN_HEADER = "X-Fish-Speech-Admin"
ADMIN_SHUTDOWN_VALUE = "shutdown"
SUPPORTED_FORMATS = {"wav", "flac", "mp3", "opus", "pcm"}


def _safe_stem(value: str, fallback: str) -> str:
    stem = Path(value or "").stem
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in stem).strip("._")
    return cleaned or fallback


def _safe_audio_filename(
    value: str | None, fallback_prefix: str = "audio", audio_format: str = "wav"
) -> str:
    ext = audio_format.lower()
    if value:
        return f"{_safe_stem(Path(value).name, fallback_prefix)}.{ext}"
    return f"{fallback_prefix}_{uuid.uuid4().hex}.{ext}"


def _validate_audio_format(audio_format: str) -> str:
    normalized = audio_format.strip().lower()
    if normalized not in SUPPORTED_FORMATS:
        allowed = ", ".join(sorted(SUPPORTED_FORMATS))
        raise HTTPException(
            status_code=422, detail=f"Unsupported format: {audio_format}. Allowed: {allowed}"
        )
    return normalized


def _is_loopback_request(request: Request) -> bool:
    if request.client is None:
        return False
    try:
        address = ipaddress.ip_address(request.client.host)
    except ValueError:
        return False
    if address.is_loopback:
        return True
    mapped = getattr(address, "ipv4_mapped", None)
    return mapped is not None and mapped.is_loopback


def _write_audio(path: Path, audio: np.ndarray, sample_rate: int, audio_format: str) -> None:
    audio_format = _validate_audio_format(audio_format)
    path.parent.mkdir(parents=True, exist_ok=True)

    if audio_format == "pcm":
        pcm = np.clip(audio, -1.0, 1.0)
        path.write_bytes((pcm * 32767.0).astype(np.int16).tobytes())
        return

    sf_format = {
        "wav": "WAV",
        "flac": "FLAC",
        "mp3": "MP3",
        "opus": "OGG",
    }[audio_format]
    kwargs = {"format": sf_format}
    if audio_format == "opus":
        kwargs["subtype"] = "OPUS"
    sf.write(path, audio, sample_rate, **kwargs)


def _content_type(audio_format: str) -> str:
    return {
        "wav": "audio/wav",
        "flac": "audio/flac",
        "mp3": "audio/mpeg",
        "opus": "audio/ogg",
        "pcm": "application/octet-stream",
    }.get(audio_format, "application/octet-stream")


class StoredFile(BaseModel):
    filename: str
    path: str
    url: str


class VoiceCloneResponse(BaseModel):
    status: str
    request_id: str
    audio: StoredFile
    prompt_audio: StoredFile
    prompt_text: StoredFile
    synthesis_text: StoredFile
    sample_rate: int
    format: str


class VoiceCloneBatchResponse(BaseModel):
    status: str
    request_id: str
    audio_paths: list[StoredFile]
    prompt_audio: StoredFile
    prompt_text: StoredFile
    text_file: StoredFile
    sample_rate: int
    format: str


class HealthResponse(BaseModel):
    status: str
    storage_root: str
    loaded: bool
    device: str
    dtype: str
    compile: bool
    compile_backend: str | None
    compact_context: bool
    watermark_requested: bool
    cache_time_conditioning_requested: bool
    codec_device: str
    codec_precision: str
    default_num_steps: int | None
    max_batch_size: int
    batch_wait_ms: float
    max_seq_len: int | None
    llama_checkpoint_path: str
    decoder_checkpoint_path: str
    shutdown_pending: bool
    mps_profile: bool
    perf_detail: bool
    perf_sample_frames: int
    mps_tensor_gib: float | None
    mps_driver_gib: float | None
    mps_recommended_gib: float | None
    mps_driver_percent: float | None
    cuda_allocated_gib: float | None
    cuda_reserved_gib: float | None
    cuda_peak_allocated_gib: float | None
    cuda_peak_reserved_gib: float | None
    cuda_free_gib: float | None
    cuda_total_gib: float | None


class ShutdownResponse(BaseModel):
    status: str
    reason: str


class FileStore:
    def __init__(self, root: Path):
        self.root = root
        self.upload_root = root / "uploads"
        self.output_root = root / "outputs"
        self.upload_root.mkdir(parents=True, exist_ok=True)
        self.output_root.mkdir(parents=True, exist_ok=True)

    def request_upload_dir(self, request_id: str) -> Path:
        path = self.upload_root / request_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def request_output_dir(self, request_id: str) -> Path:
        path = self.output_root / request_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    async def save_upload(
        self,
        upload: UploadFile,
        request_id: str,
        fallback_prefix: str,
        *,
        on_chunk: Callable[[bytes], None] | None = None,
    ) -> Path:
        suffix = Path(upload.filename or "").suffix.lower() or ".bin"
        filename = (
            f"{_safe_stem(upload.filename or fallback_prefix, fallback_prefix)}_"
            f"{uuid.uuid4().hex[:8]}{suffix}"
        )
        target = self.request_upload_dir(request_id) / filename
        with target.open("wb") as handle:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                if on_chunk is not None:
                    on_chunk(chunk)
        await upload.close()
        return target.resolve()

    async def save_reference(
        self, upload: UploadFile, request_id: str, cache: str
    ) -> tuple[Path, str | None]:
        digest = hashlib.sha256() if cache == "on" else None
        path = await self.save_upload(
            upload,
            request_id,
            "prompt_audio",
            on_chunk=digest.update if digest is not None else None,
        )
        return path, digest.hexdigest() if digest is not None else None

    def save_text(self, text: str, request_id: str, filename: str) -> Path:
        target = self.request_upload_dir(request_id) / filename
        target.write_text(text, encoding="utf-8")
        return target.resolve()

    def build_output_path(
        self, request_id: str, output_name: str | None, prefix: str, audio_format: str
    ) -> Path:
        filename = _safe_audio_filename(output_name, prefix, audio_format)
        return (self.request_output_dir(request_id) / filename).resolve()

    def resolve_public_file(self, category: str, request_id: str, filename: str) -> Path:
        if category == "uploads":
            root = self.upload_root
        elif category == "outputs":
            root = self.output_root
        else:
            raise HTTPException(status_code=404, detail=f"Unknown file category: {category}")

        candidate = (root / request_id / filename).resolve()
        try:
            candidate.relative_to(root.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Invalid file path.") from exc
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="File not found.")
        return candidate


class ServerShutdownController:
    """Coordinate graceful shutdown without touching model code."""

    def __init__(
        self,
        shutdown_callback: Callable[[], None] | None = None,
    ) -> None:
        self._shutdown_callback = shutdown_callback
        self._lock = threading.Lock()
        self._active_tts_requests = 0
        self._shutdown_pending = False
        self._shutdown_callback_called = False
        self._shutdown_reason: str | None = None

    @property
    def configured(self) -> bool:
        with self._lock:
            return self._shutdown_callback is not None

    @property
    def shutdown_pending(self) -> bool:
        with self._lock:
            return self._shutdown_pending

    @property
    def shutdown_reason(self) -> str | None:
        with self._lock:
            return self._shutdown_reason

    def set_shutdown_callback(self, callback: Callable[[], None]) -> None:
        with self._lock:
            if self._shutdown_pending:
                raise RuntimeError("Cannot replace shutdown callback after shutdown is pending.")
            self._shutdown_callback = callback

    def begin_tts_request(self) -> bool:
        with self._lock:
            if self._shutdown_pending:
                return False
            self._active_tts_requests += 1
            return True

    def end_tts_request(self) -> None:
        with self._lock:
            if self._active_tts_requests <= 0:
                raise RuntimeError("TTS request activity counter is unbalanced.")
            self._active_tts_requests -= 1
            should_execute = self._active_tts_requests == 0 and self._shutdown_pending

        if should_execute:
            self.execute_shutdown()

    def request_shutdown(self, reason: str) -> bool:
        with self._lock:
            if self._shutdown_pending:
                return False
            self._shutdown_pending = True
            self._shutdown_reason = reason
            return True

    def execute_shutdown(self) -> bool:
        with self._lock:
            if (
                not self._shutdown_pending
                or self._active_tts_requests > 0
                or self._shutdown_callback_called
            ):
                return False
            callback = self._shutdown_callback
            if callback is None:
                logger.error("Shutdown requested, but no server shutdown callback is configured.")
                return False
            self._shutdown_callback_called = True
            reason = self._shutdown_reason

        logger.warning("Graceful server shutdown requested: reason=%s", reason)
        callback()
        return True


def _stored_file_from_path(request: Request, store: FileStore, path: Path) -> StoredFile:
    relative = path.resolve().relative_to(store.root.resolve())
    parts = relative.parts
    if len(parts) < 3:
        raise ValueError(f"Unexpected stored path layout: {path}")
    url = str(
        request.url_for(
            "download_file",
            category=parts[0],
            request_id=parts[1],
            filename="/".join(parts[2:]),
        )
    )
    return StoredFile(filename=path.name, path=str(path.resolve()), url=url)


async def _resolve_required_text(
    store: FileStore,
    request_id: str,
    text: str | None,
    text_file: UploadFile | None,
    default_filename: str,
) -> tuple[str, Path]:
    if text_file is not None:
        saved_path = await store.save_upload(
            text_file, request_id, fallback_prefix=Path(default_filename).stem
        )
        try:
            normalized = saved_path.read_text(encoding="utf-8").strip()
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=422, detail="Text files must be UTF-8.") from exc
        if not normalized:
            raise HTTPException(status_code=422, detail=f"{default_filename} is empty.")
        return normalized, saved_path

    if text is not None and text.strip():
        normalized = text.strip()
        return normalized, store.save_text(normalized, request_id, default_filename)

    raise HTTPException(status_code=422, detail="Either text or text_file must be provided.")


async def _resolve_required_text_lines(
    store: FileStore,
    request_id: str,
    text_file: UploadFile | None,
    text: list[str] | None,
    default_filename: str,
) -> tuple[Path, list[tuple[int, str]]]:
    if text_file is not None and text:
        raise HTTPException(status_code=422, detail="Provide either text_file or text, not both.")

    if text_file is not None:
        saved_path = await store.save_upload(
            text_file, request_id, fallback_prefix=Path(default_filename).stem
        )
        try:
            raw_lines = saved_path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=422, detail="Text files must be UTF-8.") from exc
    else:
        raw_lines = text or []
    lines = [(i, line.strip()) for i, line in enumerate(raw_lines, 1) if line.strip()]
    if not lines:
        raise HTTPException(status_code=422, detail="Provide at least one non-empty line.")
    if text_file is not None:
        return saved_path, lines
    content = "\n".join(raw_lines)
    if not content.endswith("\n"):
        content += "\n"
    return store.save_text(content, request_id, default_filename), lines


def create_app(
    settings: ServiceSettings,
    model_manager: ModelManager | None = None,
    shutdown_callback: Callable[[], None] | None = None,
) -> FastAPI:
    manager = model_manager or ModelManager(settings)
    store = FileStore(settings.storage_root)
    shutdown_controller = ServerShutdownController(
        shutdown_callback=shutdown_callback,
    )

    @asynccontextmanager
    async def lifespan(_app):
        try:
            yield
        finally:
            if model_manager is None:
                await run_in_threadpool(manager.close)

    app = FastAPI(title="Irodori TTS", lifespan=lifespan)
    app.add_middleware(FishSpeechAPIKeyMiddleware, api_key=settings.openai_api_key)
    app.state.settings = settings
    app.state.model_manager = manager
    app.state.file_store = store
    app.state.shutdown_controller = shutdown_controller

    def tts_request_activity():
        if not shutdown_controller.begin_tts_request():
            raise HTTPException(
                status_code=503,
                detail="Server shutdown is pending; new TTS requests are not accepted.",
            )
        try:
            yield
        finally:
            shutdown_controller.end_tts_request()

    @app.get(f"{API_PREFIX}/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        gib = 1024**3
        mps = manager.device == "mps" and torch.backends.mps.is_available()
        driver = torch.mps.driver_allocated_memory() if mps else None
        recommended = torch.mps.recommended_max_memory() if mps else None
        cuda = torch.device(manager.device).type == "cuda" and torch.cuda.is_available()
        cuda_free, cuda_total = torch.cuda.mem_get_info(manager.device) if cuda else (None, None)
        return HealthResponse(
            status="ok",
            storage_root=str(store.root),
            loaded=manager.loaded,
            device=manager.device,
            dtype=str(manager.dtype).replace("torch.", ""),
            compile=settings.compile,
            compact_context=settings.compact_context,
            watermark_requested=settings.watermark,
            cache_time_conditioning_requested=settings.cache_time_conditioning,
            codec_device=settings.codec_device,
            codec_precision=settings.codec_precision,
            default_num_steps=settings.default_num_steps,
            max_batch_size=settings.max_batch_size,
            batch_wait_ms=settings.batch_wait_ms,
            compile_backend=settings.compile_backend if settings.compile else None,
            max_seq_len=settings.max_seq_len,
            llama_checkpoint_path=str(settings.llama_checkpoint_path),
            decoder_checkpoint_path=str(settings.decoder_checkpoint_path),
            shutdown_pending=shutdown_controller.shutdown_pending,
            mps_profile=False,
            perf_detail=False,
            perf_sample_frames=16,
            mps_tensor_gib=torch.mps.current_allocated_memory() / gib if mps else None,
            mps_driver_gib=driver / gib if mps else None,
            mps_recommended_gib=recommended / gib if mps else None,
            mps_driver_percent=100 * driver / recommended if recommended else None,
            cuda_allocated_gib=torch.cuda.memory_allocated(manager.device) / gib if cuda else None,
            cuda_reserved_gib=torch.cuda.memory_reserved(manager.device) / gib if cuda else None,
            cuda_peak_allocated_gib=torch.cuda.max_memory_allocated(manager.device) / gib
            if cuda
            else None,
            cuda_peak_reserved_gib=torch.cuda.max_memory_reserved(manager.device) / gib
            if cuda
            else None,
            cuda_free_gib=cuda_free / gib if cuda else None,
            cuda_total_gib=cuda_total / gib if cuda else None,
        )

    @app.post(
        f"{API_PREFIX}/admin/shutdown",
        response_model=ShutdownResponse,
        status_code=202,
    )
    def shutdown(request: Request, background_tasks: BackgroundTasks) -> ShutdownResponse:
        if not _is_loopback_request(request):
            raise HTTPException(
                status_code=403, detail="Server shutdown is restricted to loopback clients."
            )
        if request.headers.get(ADMIN_SHUTDOWN_HEADER) != ADMIN_SHUTDOWN_VALUE:
            raise HTTPException(
                status_code=403,
                detail=f"Missing or invalid {ADMIN_SHUTDOWN_HEADER} confirmation header.",
            )
        if not shutdown_controller.configured:
            raise HTTPException(
                status_code=503,
                detail="Server shutdown callback is not configured.",
            )

        accepted = shutdown_controller.request_shutdown("admin_request")
        if accepted:
            background_tasks.add_task(shutdown_controller.execute_shutdown)
        return ShutdownResponse(
            status="accepted" if accepted else "already_pending",
            reason=shutdown_controller.shutdown_reason or "admin_request",
        )

    @app.get(
        f"{API_PREFIX}/files/{{category}}/{{request_id}}/{{filename:path}}", name="download_file"
    )
    def download_file(category: str, request_id: str, filename: str) -> FileResponse:
        target = store.resolve_public_file(category, request_id, filename)
        return FileResponse(target, media_type=_content_type(target.suffix.lstrip(".").lower()))

    @app.post(f"{API_PREFIX}/tts/voice_clone", response_model=VoiceCloneResponse)
    async def tts_voice_clone(
        request: Request,
        ref_audio: Annotated[UploadFile, File(...)],
        _activity: None = Depends(tts_request_activity),
        text: Annotated[str | None, Form()] = None,
        text_file: Annotated[UploadFile | None, File()] = None,
        ref_text: Annotated[str | None, Form()] = None,
        ref_text_file: Annotated[UploadFile | None, File()] = None,
        output_name: Annotated[str | None, Form()] = None,
        format: Annotated[str, Form()] = "wav",
        max_new_tokens: Annotated[int, Form()] = 1024,
        chunk_length: Annotated[int, Form(ge=100, le=1000)] = 300,
        iterative_prompt: Annotated[bool, Form()] = True,
        top_p: Annotated[float, Form()] = 0.8,
        repetition_penalty: Annotated[float, Form()] = 1.1,
        temperature: Annotated[float, Form()] = 0.8,
        seed: Annotated[int | None, Form()] = None,
        use_memory_cache: Annotated[Literal["on", "off"], Form()] = "off",
        num_steps: Annotated[int | None, Form(ge=1)] = None,
    ) -> VoiceCloneResponse:
        audio_format = _validate_audio_format(format)
        request_id = uuid.uuid4().hex
        synthesis_text, synthesis_text_path = await _resolve_required_text(
            store, request_id, text, text_file, "synthesis_text.txt"
        )
        _, reference_text_path = await _resolve_required_text(
            store, request_id, ref_text, ref_text_file, "reference_text.txt"
        )
        prompt_audio_path, reference_hash = await store.save_reference(
            ref_audio, request_id, use_memory_cache
        )
        output_path = store.build_output_path(request_id, output_name, "voice_clone", audio_format)

        tts_request = Generation(
            text=synthesis_text,
            reference=prompt_audio_path,
            reference_content_hash=reference_hash,
            seed=seed,
            chunk_length=chunk_length,
            iterative_prompt=iterative_prompt,
            use_memory_cache=use_memory_cache,
            num_steps=num_steps,
        )

        try:
            sample_rate, audio = await run_in_threadpool(manager.infer, tts_request)
            _write_audio(output_path, audio, sample_rate, audio_format)
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            logger.exception("voice_clone request_id=%s failed", request_id)
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return VoiceCloneResponse(
            status="success",
            request_id=request_id,
            audio=_stored_file_from_path(request, store, output_path),
            prompt_audio=_stored_file_from_path(request, store, prompt_audio_path),
            prompt_text=_stored_file_from_path(request, store, reference_text_path),
            synthesis_text=_stored_file_from_path(request, store, synthesis_text_path),
            sample_rate=sample_rate,
            format=audio_format,
        )

    @app.post(f"{API_PREFIX}/tts/voice_clone_batch_file", response_model=VoiceCloneBatchResponse)
    async def tts_voice_clone_batch_file(
        request: Request,
        ref_audio: Annotated[UploadFile, File(...)],
        _activity: None = Depends(tts_request_activity),
        text_file: Annotated[UploadFile | None, File()] = None,
        text: Annotated[list[str] | None, Form()] = None,
        ref_text: Annotated[str | None, Form()] = None,
        ref_text_file: Annotated[UploadFile | None, File()] = None,
        output_prefix: Annotated[str | None, Form()] = None,
        format: Annotated[str, Form()] = "wav",
        max_new_tokens: Annotated[int, Form()] = 1024,
        chunk_length: Annotated[int, Form(ge=100, le=1000)] = 300,
        iterative_prompt: Annotated[bool, Form()] = True,
        top_p: Annotated[float, Form()] = 0.8,
        repetition_penalty: Annotated[float, Form()] = 1.1,
        temperature: Annotated[float, Form()] = 0.8,
        seed: Annotated[int | None, Form()] = None,
        use_memory_cache: Annotated[Literal["on", "off"], Form()] = "on",
        num_steps: Annotated[int | None, Form(ge=1)] = None,
    ) -> VoiceCloneBatchResponse:
        audio_format = _validate_audio_format(format)
        request_id = uuid.uuid4().hex
        synthesis_text_path, lines = await _resolve_required_text_lines(
            store, request_id, text_file, text, "synthesis_text.txt"
        )
        _, reference_text_path = await _resolve_required_text(
            store, request_id, ref_text, ref_text_file, "reference_text.txt"
        )
        prompt_audio_path, reference_hash = await store.save_reference(
            ref_audio, request_id, use_memory_cache
        )
        output_base = _safe_stem(
            output_prefix or synthesis_text_path.name,
            "voice_clone",
        )

        audio_paths: list[Path] = []
        sample_rate = 0

        def line_request(line_text):
            return Generation(
                text=line_text,
                reference=prompt_audio_path,
                reference_content_hash=reference_hash,
                seed=seed,
                chunk_length=chunk_length,
                iterative_prompt=iterative_prompt,
                use_memory_cache=use_memory_cache,
                num_steps=num_steps,
            )

        for offset in range(0, len(lines), settings.max_batch_size):
            window = lines[offset : offset + settings.max_batch_size]
            results = await asyncio.gather(
                *(run_in_threadpool(manager.infer, line_request(text)) for _, text in window),
                return_exceptions=True,
            )
            for (line_no, _), result in zip(window, results, strict=True):
                output_path = store.build_output_path(
                    request_id, f"{output_base}_{line_no}", "voice_clone", audio_format
                )
                try:
                    if isinstance(result, BaseException):
                        raise result
                    sample_rate, audio = result
                    await run_in_threadpool(
                        _write_audio, output_path, audio, sample_rate, audio_format
                    )
                except (ValueError, RuntimeError, FileNotFoundError) as exc:
                    logger.exception(
                        "voice_clone_batch request_id=%s line_no=%s failed", request_id, line_no
                    )
                    raise HTTPException(status_code=422, detail=f"Line {line_no}: {exc}") from exc
                audio_paths.append(output_path)

        return VoiceCloneBatchResponse(
            status="success",
            request_id=request_id,
            audio_paths=[_stored_file_from_path(request, store, path) for path in audio_paths],
            prompt_audio=_stored_file_from_path(request, store, prompt_audio_path),
            prompt_text=_stored_file_from_path(request, store, reference_text_path),
            text_file=_stored_file_from_path(request, store, synthesis_text_path),
            sample_rate=sample_rate,
            format=audio_format,
        )

    app.include_router(create_router(manager, settings, shutdown_controller))
    return app
