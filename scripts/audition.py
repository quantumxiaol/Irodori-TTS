"""Render three Japanese listening samples with one v4-Large model load."""

import argparse
import os
from pathlib import Path

from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest, save_wav

SAMPLES = (
    ("01-walk", "今日はいい天気ですね。お兄さまと一緒に散歩できて、とても嬉しいです。これからもゆっくりお話ししましょう。"),
    ("02-question", "えっ、もう着いたの？　あと五分くらいかかると思ってた。"),
    ("03-announcement", "午後三時十五分発の電車は、二番ホームから発車します。"),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-wav", type=Path, help="Use the same reference for all three lines")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/v4-large"))
    args = parser.parse_args()
    if args.ref_wav and not args.ref_wav.is_file():
        parser.error(f"Reference audio not found: {args.ref_wav}")

    root = Path(os.environ.get("HF_HOME", "./modelsweights")).expanduser()
    checkpoint = root / "Irodori-TTS-v4-Large/model.safetensors"
    codec = root / "Semantic-DACVAE-Japanese-32dim/weights.pth"
    if not checkpoint.is_file() or not codec.is_file():
        parser.error("Download the weights with scripts/download_models.py first.")
    runtime = InferenceRuntime.from_key(
        RuntimeKey(
            checkpoint=str(checkpoint),
            model_device=os.environ.get("IRODORI_MODEL_DEVICE", "mps"),
            codec_repo=str(codec),
            watermark=os.getenv("IRODORI_WATERMARK", "0") == "1",
        )
    )
    for name, text in SAMPLES:
        print(f"{name}  {text}", flush=True)
        result = runtime.synthesize(
            SamplingRequest(
                text=text,
                ref_wav=str(args.ref_wav) if args.ref_wav else None,
                no_ref=args.ref_wav is None,
                seed=42,
            ),
            log_fn=print,
        )
        path = save_wav(args.output_dir / f"{name}.wav", result.audio, result.sample_rate)
        print(path.resolve(), flush=True)


if __name__ == "__main__":
    main()
