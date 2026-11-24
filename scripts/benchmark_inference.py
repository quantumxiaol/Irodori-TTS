"""Compare warm v4-Large synthesis, including the codec and watermark, on Apple MPS."""

import argparse
import json
import os
import random
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

CASES = {
    "short": "えっ、もう着いたの？",
    "walk": "今日はいい天気ですね。お兄さまと一緒に散歩できて、とても嬉しいです。これからもゆっくりお話ししましょう。",
}


def sample_driver_memory(stop, samples):
    while not stop.is_set():
        samples.append(torch.mps.driver_allocated_memory())
        stop.wait(0.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-wav", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--repeat", type=int, default=3, help="Measured requests per phrase after warmup"
    )
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compact-context", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1 or not args.ref_wav.is_file():
        parser.error("Provide an existing reference audio file and at least one measured repeat.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ.get("HF_HOME", "./modelsweights"))
    key = RuntimeKey(
        checkpoint=str(root / "Irodori-TTS-v4-Large/model.safetensors"),
        codec_repo=str(root / "Semantic-DACVAE-Japanese-32dim/weights.pth"),
        model_device="mps",
        model_precision="fp16",
        compile_model=args.compile,
    )
    # The same harness can benchmark a checkout that predates compact_context.
    if args.compact_context:
        key = replace(key, compact_context=True)
    runtime = InferenceRuntime.from_key(key)
    rows = []
    for name in args.case or CASES:
        request = SamplingRequest(
            text=CASES[name], ref_wav=str(args.ref_wav), num_steps=40, seed=42
        )
        for run in range(args.repeat + 1):
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            samples = []
            stop = threading.Event()

            sampler = threading.Thread(target=sample_driver_memory, args=(stop, samples))
            sampler.start()
            try:
                start = time.perf_counter()
                result = runtime.synthesize(request)
                elapsed = time.perf_counter() - start
            finally:
                stop.set()
                sampler.join()
            audio = result.audio.detach().float().cpu().reshape(-1).numpy()
            if not audio.size or not np.isfinite(audio).all():
                raise RuntimeError(f"Invalid audio for {name}")
            row = {
                "case": name,
                "run": run,
                "warmup": run == 0,
                "elapsed_s": elapsed,
                "audio_s": audio.size / result.sample_rate,
                "stages": dict(result.stage_timings),
                "sampled_driver_gib": max(samples) / 2**30,
                "compile": args.compile,
                "compact_context": args.compact_context,
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            (args.output_dir / "timings.json").write_text(json.dumps(rows, indent=2) + "\n")
            if run == 1:
                sf.write(
                    args.output_dir / f"{name}.wav", audio, result.sample_rate, subtype="FLOAT"
                )


if __name__ == "__main__":
    main()
