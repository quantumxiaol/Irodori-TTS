"""Launch the local Irodori TTS HTTP service."""

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    source_root = Path(__file__).resolve().parents[1]
    root = source_root if (source_root / "pyproject.toml").is_file() else Path.cwd()
    load_dotenv(root / ".env")

    def local_path(value):
        return (root / Path(value).expanduser()).resolve()

    weights = local_path(os.environ.get("HF_HOME", "modelsweights"))
    os.environ["HF_HOME"] = str(weights)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8003)
    parser.add_argument("--model-id", default="v4-large")
    parser.add_argument(
        "--llama-checkpoint-path", type=local_path, default=weights / "Irodori-TTS-v4-Large"
    )
    parser.add_argument(
        "--decoder-checkpoint-path",
        type=local_path,
        default=weights / "Semantic-DACVAE-Japanese-32dim/weights.pth",
    )
    parser.add_argument(
        "--storage-root",
        type=local_path,
        default=os.getenv("IRODORI_STORAGE_ROOT", "storage/irodori_service"),
    )
    parser.add_argument(
        "--voices-dir",
        type=local_path,
        default=os.getenv("IRODORI_VOICES_DIR") or os.getenv("FISH_TTS_VOICES_DIR"),
    )
    parser.add_argument("--device", default=os.getenv("IRODORI_MODEL_DEVICE"))
    parser.add_argument(
        "--dtype", choices=("float16", "float32"), default=os.getenv("IRODORI_DTYPE", "float16")
    )
    parser.add_argument(
        "--watermark",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("IRODORI_WATERMARK", "0") == "1",
        help="Apply SilentCipher to generated audio (IRODORI_WATERMARK=1).",
    )
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument(
        "--compact-context",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("IRODORI_COMPACT_CONTEXT", "0") == "1",
        help="Trim masked text and caption KV padding during RF sampling.",
    )
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--compile-backend", choices=("inductor", "aot_eager", "eager"), default="inductor"
    )
    args = parser.parse_args()
    if args.max_seq_len < 1:
        parser.error("--max-seq-len must be positive.")

    import uvicorn

    from irodori_tts.inference_runtime import default_runtime_device, resolve_runtime_device

    from .engine import ServiceSettings
    from .service import create_app

    device = str(resolve_runtime_device(args.device or default_runtime_device()))
    settings = ServiceSettings(
        storage_root=args.storage_root,
        llama_checkpoint_path=args.llama_checkpoint_path,
        decoder_checkpoint_path=args.decoder_checkpoint_path,
        device=device,
        dtype=args.dtype,
        max_seq_len=args.max_seq_len,
        compile=args.compile,
        compile_backend=args.compile_backend,
        compact_context=args.compact_context,
        watermark=args.watermark,
        openai_model_id=args.model_id,
        openai_api_key=os.getenv("FISH_TTS_API_KEY") or None,
        voices_dir=args.voices_dir,
    )
    app = create_app(settings)
    server = uvicorn.Server(
        uvicorn.Config(app, host=args.host, port=args.port, proxy_headers=False)
    )

    def stop():
        server.should_exit = True

    app.state.shutdown_controller.set_shutdown_callback(stop)
    server.run()


if __name__ == "__main__":
    main()
