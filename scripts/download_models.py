"""Download the v4-Large audition assets. Run from the repository root."""

import os
from pathlib import Path


def main() -> None:
    root = Path(os.environ.setdefault("HF_HOME", "./modelsweights")).expanduser()
    from huggingface_hub import hf_hub_download, snapshot_download

    model_dir = root / "Irodori-TTS-v4-Large"
    snapshot_download(
        "Aratako/Irodori-TTS-v4-Large",
        allow_patterns=["model.safetensors", "tokenizer/*", "NOTICE", "GEMMA*.md"],
        local_dir=model_dir,
    )
    hf_hub_download(
        "Aratako/Semantic-DACVAE-Japanese-32dim",
        "weights.pth",
        local_dir=root / "Semantic-DACVAE-Japanese-32dim",
    )
    # SilentCipher looks up its checkpoint via the Hub cache inside HF_HOME.
    snapshot_download("sony/silentcipher", allow_patterns=["44_1_khz/*"])
    required_files = ("model.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json")
    for filename in required_files:
        if not (model_dir / filename).is_file():
            raise FileNotFoundError(model_dir / filename)
    print(f"v4-Large assets ready in {root.resolve()}")


if __name__ == "__main__":
    main()
