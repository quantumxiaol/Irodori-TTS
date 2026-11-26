"""Time full TTS requests or batches, including reference preparation and audio decoding."""

import argparse
import hashlib
import json
import os
import random
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    default_runtime_device,
)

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
    phrases = parser.add_mutually_exclusive_group()
    phrases.add_argument("--case", choices=CASES, action="append")
    phrases.add_argument(
        "--text", action="append", help="Repeat to measure multiple custom phrases."
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default=None)
    parser.add_argument("--codec-device", default="cpu")
    parser.add_argument("--num-steps", type=int)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--cache-time-conditioning", action="store_true")
    parser.add_argument("--watermark", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compact-context", action="store_true")
    args = parser.parse_args()
    if args.repeat < 1 or not args.ref_wav.is_file():
        parser.error("Provide an existing reference audio file and at least one measured repeat.")
    if args.batch_size < 1 or (args.num_steps is not None and args.num_steps < 1):
        parser.error("Batch size and sampling steps must be positive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ.get("HF_HOME", "./modelsweights"))
    device = torch.device(args.device or default_runtime_device())
    checkpoint = args.checkpoint or root / "Irodori-TTS-v4-Large/model.safetensors"
    # Leave new options absent for baseline runs against older checkouts.
    options = {}
    if args.compact_context:
        options["compact_context"] = True
    if args.cache_time_conditioning:
        options["cache_time_conditioning"] = True
    if not args.watermark:
        options["watermark"] = False
    key = RuntimeKey(
        checkpoint=str(checkpoint / "model.safetensors" if checkpoint.is_dir() else checkpoint),
        codec_repo=str(root / "Semantic-DACVAE-Japanese-32dim/weights.pth"),
        model_device=str(device),
        model_precision="fp32" if device.type == "cpu" else "fp16",
        codec_device=args.codec_device,
        compile_model=args.compile,
        **options,
    )
    runtime = InferenceRuntime.from_key(key)
    steps = args.num_steps or (4 if runtime.model_cfg.flow_parameterization == "meanflow" else 40)
    rows = []
    cases = (
        [(f"text{i}", t) for i, t in enumerate(args.text, 1)]
        if args.text
        else [(name, CASES[name]) for name in args.case or CASES]
    )
    for start_idx in range(0, len(cases), args.batch_size):
        group = cases[start_idx : start_idx + args.batch_size]
        requests = [
            SamplingRequest(text=t, ref_wav=str(args.ref_wav), num_steps=steps, seed=42)
            for _, t in group
        ]
        for run in range(args.repeat + 1):
            random.seed(42)
            np.random.seed(42)
            torch.manual_seed(42)
            samples = [torch.mps.driver_allocated_memory()] if device.type == "mps" else []
            stop = threading.Event()
            sampler = None
            if device.type == "mps":
                sampler = threading.Thread(target=sample_driver_memory, args=(stop, samples))
                sampler.start()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            try:
                start = time.perf_counter()
                results = (
                    [runtime.synthesize(requests[0])]
                    if len(requests) == 1
                    else runtime.synthesize_batch(requests)
                )
                elapsed = time.perf_counter() - start
            finally:
                stop.set()
                if sampler is not None:
                    sampler.join()
            shared = {
                "batch_cases": [name for name, _ in group],
                "run": run,
                "warmup": run == 0,
                "elapsed_s": elapsed,
                "sampled_driver_gib": max(samples) / 2**30 if samples else None,
                "device": str(device),
                "codec_device": args.codec_device,
                "num_steps": requests[0].num_steps,
                "watermark": args.watermark,
                "cache_time_conditioning": args.cache_time_conditioning,
                "compile": args.compile,
                "compact_context": args.compact_context,
            }
            if device.type == "cuda":
                shared["cuda_peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                shared["cuda_peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
            linux_status = Path("/proc/self/status")
            if linux_status.is_file():
                rss_fields = {"VmRSS": "rss_after_gib", "VmHWM": "rss_lifetime_peak_gib"}
                for line in linux_status.read_text().splitlines():
                    field, _, value = line.partition(":")
                    if field in rss_fields:
                        shared[rss_fields[field]] = int(value.split()[0]) / 2**20
            for (name, _), result in zip(group, results, strict=True):
                audio = result.audio.detach().float().cpu().reshape(-1).numpy()
                if not audio.size or not np.isfinite(audio).all():
                    raise RuntimeError(f"Invalid audio for {name}")
                row = dict(
                    shared,
                    case=name,
                    audio_s=audio.size / result.sample_rate,
                    float32_sha256=hashlib.sha256(audio.tobytes()).hexdigest(),
                    stages=dict(result.stage_timings),
                )
                rows.append(row)
                print(json.dumps(row), flush=True)
                if run == 1:
                    sf.write(
                        args.output_dir / f"{name}.wav", audio, result.sample_rate, subtype="FLOAT"
                    )
            (args.output_dir / "timings.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
