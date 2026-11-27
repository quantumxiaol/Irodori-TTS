# Irodori-TTS

[![Model](https://img.shields.io/badge/Model-HuggingFace-yellow)](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small)
[![Demo](https://img.shields.io/badge/Demo-HuggingFace%20Space-blue)](https://huggingface.co/spaces/Aratako/Irodori-TTS-v4.1-Small-Demo)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

Training and inference code for **Irodori-TTS**, a Flow Matching-based Text-to-Speech model. The architecture and training design largely follow [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/), using [DACVAE](https://github.com/facebookresearch/dacvae) continuous latents as the generation target.

For an OpenAI-compatible inference API server, see [Irodori-TTS-Server](https://github.com/Aratako/Irodori-TTS-Server).

> [!IMPORTANT]
> `main` tracks the **v4/v4.1** codebase, including MeanFlow and the forthcoming v4-Large model.
> The current code remains backward-compatible with the released v2/v3 base and VoiceDesign checkpoints.
> Previous codebase states are available through the `v3`, `v2`, and `v1` tags.
> v1 checkpoints / preprocessing are not compatible with v2/v3/v4.

For model weights and audio samples, please refer to the [Irodori-TTS-v4.1-Small model card](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small).

## Features

- **Flow Matching TTS**: Rectified Flow Diffusion Transformer (RF-DiT) over continuous DACVAE latents
- **Voice Cloning**: Zero-shot voice cloning from reference audio
- **Multi-modal Voice Design**: v4-Small combines text, reference speech, and caption text for voice identity plus style/emotion control
- **Long Reference Audio**: One or more reference clips can be concatenated up to the checkpoint's 120-second limit
- **Emoji-based Style Control**: Emoji annotations in input text can influence delivery and non-verbal vocal expressions in supported checkpoints
- **Automatic Duration Prediction**: v4-Small estimates output length without manual `--seconds`
- **Optional audio watermarking** with [SilentCipher](https://github.com/sony/silentcipher)
- **Multi-GPU Training**: Distributed training via `uv run --no-sync torchrun` with gradient accumulation, mixed precision (bf16), and W&B logging
- **PEFT LoRA Fine-Tuning**: Parameter-efficient adaptation with PEFT/LoRA for released checkpoints
- **Speaker Inversion**: Learn reusable speaker embedding tokens for a target voice while freezing the base model
- **Flexible Inference**: CLI, Gradio Web UI, and HuggingFace Hub checkpoint support

## Architecture

**Irodori-TTS-v4.1-Small** unifies the previous base and
VoiceDesign families in one checkpoint. It supports 3-branch conditioning from text,
reference speech, and caption text. Released v2/v3 checkpoints remain supported for inference.

The v4-Small architecture consists of:

1. **Shared Text/Caption Encoder**: A fine-tuned ModernBERT backbone processes both reading text and caption text
2. **Reference Latent Encoder**: Encodes patched reference audio latents for speaker identity conditioning, with up to 120 seconds of combined reference audio in v4-Small
3. **Condition Projectors**: Separate text and caption projectors map the shared encoder states into their conditioning spaces
4. **Diffusion Transformer**: Joint-attention DiT blocks with Low-Rank AdaLN (timestep-conditioned adaptive layer normalization), half-RoPE, and SwiGLU MLPs
5. **Duration Predictor**: Integrated predictor for automatic output length estimation

Audio is represented as continuous latent sequences via the codec configured by the checkpoint. The released v2/v3/v4 checkpoints use the 32-dim [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) codec for 48kHz waveform reconstruction.

## Installation

```bash
git clone https://github.com/Aratako/Irodori-TTS.git
cd Irodori-TTS
uv sync --extra cu128  # NVIDIA CUDA 12.8 (Linux/Windows)
```

If you want to explicitly select a PyTorch backend, use one of the backend
extras below:

```bash
# NVIDIA CUDA 12.8 on Linux/Windows
uv sync --extra cu128

# NVIDIA CUDA 12.6 on Linux/Windows
uv sync --extra cu126

# AMD ROCm on Linux/WSL
uv sync --extra rocm

# Intel XPU on Linux/Windows
uv sync --extra xpu

# CPU-only, or macOS CPU/MPS via PyPI
uv sync --extra cpu
```

The PyTorch backend extras are mutually exclusive. The `cu126` and `cu128` extras use
the matching PyTorch CUDA indexes, the `rocm` extra uses the PyTorch ROCm index on
Linux, and the `xpu` extra uses the PyTorch XPU index on Linux/Windows.
The `cpu` extra uses the CPU PyTorch index on Linux/Windows and falls
back to the standard PyPI PyTorch wheels on macOS.

After syncing with a backend extra, use `uv run --no-sync ...` for the commands
below to avoid re-syncing the environment without the selected PyTorch backend
extra.

### 在 Apple Silicon 上试听 v4-Large

在项目根目录执行。仓库的锁文件包含多个平台，`--frozen` 会直接用其中的 macOS ARM64 wheel。
这里的 `cpu` extra 在 Mac 上支持 MPS。v4-Large 的主权重约 13.2 GB。

```bash
uv sync --frozen --extra cpu
cp -n .env.example .env
uv run --no-sync --env-file .env python -m scripts.download_models
HF_HUB_OFFLINE=1 uv run --no-sync --env-file .env python -m scripts.audition \
  --ref-wav ../fish-speech/inputs/reference.mp3
afplay outputs/v4-large/01-walk.wav
```

`.env` 的 `HF_HOME` 默认是 `./modelsweights`，用于保存主模型、tokenizer、DACVAE 和水印模型缓存。
试听使用 `IRODORI_MODEL_DEVICE=mps` 跑主模型，DACVAE 在 CPU 上解码。下载完成后可用
`HF_HUB_OFFLINE=1` 离线试听。省略 `--ref-wav` 可听无参考音频的效果。
三个 WAV 位于 `outputs/v4-large/`，依次是 S2-Pro 测试用过的散步台词、口语问句和车站播报。

如果需要走清华 PyPI 镜像，可以把上面的 `uv sync` 一步换成以下命令。
先从锁文件导出固定版本，再按本机平台安装，可以跳过其他后端的解析。

```bash
uv venv --allow-existing
uv export --frozen --extra cpu --no-dev --no-emit-project -o /tmp/irodori-locked.txt --quiet
uv pip install --no-deps -r /tmp/irodori-locked.txt --default-index https://pypi.tuna.tsinghua.edu.cn/simple
uv pip install --no-deps --no-build-isolation -e .
```

The `rocm` extra includes `pytorch-triton-rocm` because `triton-rocm` alone does
not provide `triton.language` for the `transformers` to `torch._dynamo` import
path. This was validated with AMD GPU inference.

### v4-large 本地 API 服务

完成上面的依赖安装和权重下载后，在项目根目录启动。服务默认监听
`127.0.0.1:8003`，第一次合成时加载权重，之后的请求共用模型。

```bash
.venv/bin/irodori-tts-server \
  --host 127.0.0.1 --port 8003 \
  --llama-checkpoint-path ./modelsweights/Irodori-TTS-v4-Large \
  --decoder-checkpoint-path ./modelsweights/Semantic-DACVAE-Japanese-32dim/weights.pth \
  --storage-root ./storage/irodori_service \
  --device mps --dtype float16 --max-seq-len 4096
```

以上参数都是本项目配置的默认值。启动 Inductor 编译模式可直接运行
`.venv/bin/irodori-tts-server --compile --compile-backend inductor`。首次遇到新的输入形状需要编译。
`--dtype float16` 使用 FP16 扩散主干，T5Gemma2 文本编码器保留 FP32 以避免溢出，DACVAE 在 CPU 上用 FP32 编解码。
要复现最初的计算精度，使用 `--dtype float32`。

macOS 服务启动时默认启用 `MallocSpaceEfficient=1`，减少 CPU 上的 DACVAE 处理不同长度语音后留下的空闲堆内存。
在本机 M4 Pro 上，两组各运行 24 次合成，均在后段清理一次 MPS 缓存。启用后进程物理占用峰值从 14.68 GiB 降至 13.15 GiB，最后一次采样从
13.15 GiB 降至 11.36 GiB。可在项目 `.env` 中设置 `MallocSpaceEfficient=0` 并重启服务进行对照，终端环境变量优先。
[Apple libmalloc 中的开关定义](https://github.com/apple-oss-distributions/libmalloc/blob/main/src/malloc.c#L1613-L1635)

**OpenAI 兼容客户端**使用 `base_url="http://127.0.0.1:8003/v1"` 和 `model="v4-large"`。
如果已有按模型分发的网关，将 `v4-large` 路由到此地址后，调用方只需换模型名。
支持 `GET /v1/models`、`POST /v1/audio/speech` 和 `POST /v1/chat/completions`。
Speech 的 `instructions` 会传给模型作为语气描述；Chat 的 `stream=true` 按合成段输出 24 kHz 单声道 PCM16 SSE。

```bash
curl -f http://127.0.0.1:8003/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"v4-large","voice":"default","input":"えっ、もう着いたの？","response_format":"wav"}' \
  -o sample.wav
```

**Fish 客户端**继续使用 `/fishspeech` 下的健康检查、单条和批量克隆、文件下载与优雅停服接口。
复用已注册的 voice ID 时，用 `--voices-dir` 指向原有声音目录（每个 ID 对应一份 WAV/MP3 和同名
`.lab`）。在本项目 `.env` 配置与客户端一致的 `FISH_TTS_API_KEY` 即可启用 Bearer 或 `api-key` 认证。

```bash
../fish-speech/.venv/bin/fish-tts-client --server-url http://127.0.0.1:8003 voice-clone \
  --ref-audio ../fish-speech/inputs/reference.mp3 \
  --ref-text-file ../fish-speech/inputs/reference_jp.txt \
  --text '今日はいい天気ですね。' --download-to outputs/api-clone.wav

../fish-speech/.venv/bin/fish-tts-client --server-url http://127.0.0.1:8003 shutdown
```

克隆请求兼容原有参考转写字段，Irodori 本身使用参考音频。固定 `seed`、参考缓存、
`iterative_prompt` 和按 UTF-8 字节的 `chunk_length` 对合成生效。每段文本还受 checkpoint 的
token 上限和 `--max-seq-len` 共同约束。为兼容原调用方，接口接收 Fish 专用的
`max_new_tokens`、`top_p`、`temperature`、`repetition_penalty`；Irodori 使用 checkpoint 的流匹配采样设置。

#### Ubuntu 双卡部署（Quadro GV100）

示例使用第二张 32 GiB GV100，端口 8003。以下命令在 Irodori 仓库根目录、专用终端中执行。
`cu126` 将 PyTorch 和 TorchAudio 2.10.0 的 CUDA 12.6 wheel 安装到本项目的 `.venv`。
Linux x86_64 / Python 3.12 的 wheel 要求 glibc 2.28 或以上，可用 `getconf GNU_LIBC_VERSION`
查看 Ubuntu 的版本。PyTorch 的这个构建包含 Volta 的 `sm_70`。[官方 wheel 索引](https://download.pytorch.org/whl/cu126/torch/)
Linux 驱动 525.105.17 高于 NVIDIA 列出的 CUDA 12.x 次版本兼容下限 525.60.13。
旧驱动的 PTX JIT 有限制，首轮使用 eager FP16。Triton 3.6 官方支持的 NVIDIA 架构从算力 8.0 起。
[PyTorch 2.10 构建脚本](https://github.com/pytorch/pytorch/blob/v2.10.0/.ci/manywheel/build_cuda.sh#L96-L115) ·
[NVIDIA 驱动版本表](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-toolkit-release-notes/index.html#cuda-driver) ·
[CUDA 次版本兼容限制](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) ·
[Triton 3.6 支持范围](https://github.com/triton-lang/triton/blob/v3.6.0/README.md#compatibility)

```bash
uv sync --locked --extra cu126 --python 3.12
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)"

# 检查这一张卡上的 FP16 矩阵乘和服务实际使用的带掩码注意力。
.venv/bin/python - <<'PY'
import torch
from irodori_tts.attention import masked_sdpa

print("torch", torch.__version__, "CUDA", torch.version.cuda, flush=True)
assert torch.cuda.is_available(), "PyTorch could not initialize CUDA"
cc, archs = torch.cuda.get_device_capability(0), torch.cuda.get_arch_list()
print(torch.cuda.get_device_name(0), cc, archs, flush=True)
assert torch.cuda.device_count() == 1 and cc == (7, 0), "Expected one visible GV100"
assert "sm_70" in archs, "This PyTorch wheel lacks Volta kernels"
x = torch.eye(64, device="cuda:0", dtype=torch.float16)
q = (x @ x).reshape(1, 64, 1, 64)
mask = torch.ones(1, 1, 1, 64, device=x.device, dtype=torch.bool)
mask[..., -1] = False
y = masked_sdpa(q, q, q, mask)
assert torch.equal(q.reshape_as(x), x) and torch.isfinite(y).all().item()
print("FP16 GEMM and masked SDPA OK")
PY
```

进程只看得见该 UUID 对应的卡，因此服务内使用 `cuda:0`。
首次部署可用下面的下载命令准备权重，已有相同文件时直接启动。

```bash
HF_HOME=./modelsweights .venv/bin/python -m scripts.download_models
.venv/bin/irodori-tts-server \
  --host 127.0.0.1 --port 8003 --model-id v4-large \
  --llama-checkpoint-path ./modelsweights/Irodori-TTS-v4-Large \
  --decoder-checkpoint-path ./modelsweights/Semantic-DACVAE-Japanese-32dim/weights.pth \
  --storage-root ./storage/irodori_service \
  --device cuda:0 --dtype float16 --codec-device cpu --codec-precision fp32 \
  --max-seq-len 4096 --max-batch-size 1 --no-compile --cache-time-conditioning
```

服务在第一次合成时加载模型。在另一个终端发一次真实请求，再读取健康接口中的
`loaded`、`cuda_peak_allocated_gib` 和 `cuda_peak_reserved_gib`。如要测热请求耗时，可再次提交同一句话。
启用鉴权时，在该终端导出相同的 `FISH_TTS_API_KEY`。

```bash
curl -fsS http://127.0.0.1:8003/v1/audio/speech \
  -H "Authorization: Bearer ${FISH_TTS_API_KEY:-}" -H 'Content-Type: application/json' \
  -d '{"model":"v4-large","voice":"default","input":"今日はいい天気ですね。","response_format":"wav"}' \
  -o /tmp/irodori-gv100.wav
file /tmp/irodori-gv100.wav
curl -fsS -H "Authorization: Bearer ${FISH_TTS_API_KEY:-}" http://127.0.0.1:8003/fishspeech/health
```

#### Mac 上的推理路径与性能

服务逐段分词，用 DACVAE 编码参考音频，再用文本、说话人和语气条件预测时长。
v4-Large 随后执行 40 步 RF 扩散，每步走 24 层 DiT。最后由 CPU 上的 DACVAE 解码、
裁掉尾部静音后返回音频。HTTP 服务和本地试听脚本默认关闭 SilentCipher。要在解码后写入水印，
可在项目根目录的 `.env` 设置 `IRODORI_WATERMARK=1` 后重启服务，或启动时加 `--watermark`。
`--no-watermark` 可以覆盖环境配置。长句原版热合成用时 18.04 秒，其中 16.08 秒在扩散采样。
Fish 客户端的 `--use-memory-cache on` 可以跨请求复用相同参考音频的 latent。

自动时长请求在 RF 扩散采样时复用刚算好的条件编码。合批时各条的编码按掩码补齐后一起采样。
采样器按请求一次读回采样时间表，
并在设备上批量判断尾部裁剪位置。可选的 `--compact-context` 进一步缩短各层注意力使用的文本
和语气 K/V，按批内最后一个有效位置向上取到 2 的幂。测试短句和长句分别有 9 和 25 个文本
token，注意力只需保留 16 和 32 个位置，空语气保留 1 个屏蔽位置。默认两路各补齐到 256。
说话人条件及每一步更新的音频 latent 仍完整参与采样。

本机 M4 Pro，MPS 混合 FP16，固定同一参考音频和 seed 42。每组先预热一次，表中为随后三次
合成耗时的中位数。这组测量开启了 SilentCipher，计时从准备合成输入到 CPU 解码和写入水印。内存列为长句热请求中
每 50 ms 采样到的最大 Metal 驱动分配量，包含分配器缓存。

| 配置 | 1.92 秒问句 | 8.88 秒散步台词 | 长句 Metal 分配 |
| --- | ---: | ---: | ---: |
| 修改前，eager | 6.30 s | 18.04 s | 10.48 GiB |
| 复用条件编码，eager | 5.76 s | 17.01 s | 10.48 GiB |
| `--compact-context` | 4.77 s | 14.46 s | 9.21 GiB |
| `--compact-context --compile --compile-backend inductor` | 3.71 s | 12.41 s | 9.17 GiB |

在相同水印设置下，仅复用编码并减少设备同步时，两句最终的 48 kHz 波形都与修改前逐点一致。开启紧凑 K/V 后，FP16 计算形状改变，
两句波形与原版的相关系数分别为 0.999998 和 0.999839。可把 `IRODORI_COMPACT_CONTEXT=1`
写进 `.env` 来启用，或在启动命令末尾加 `--compact-context`。在两个单独的进程中，
紧凑 K/V 加 Inductor 的首次合成分别耗时 58.23 和 66.10 秒，第二次分别为 8.19 和 16.98 秒。
不同文本、语气及音频长度可能触发新的编译。

用下面的命令复测。输出目录包含分阶段计时、每轮内存采样峰值和两句可试听的浮点 WAV。
测试默认配置时去掉 `--compact-context`，每个配置使用单独的输出目录。

```bash
HF_HUB_OFFLINE=1 uv run --no-sync --env-file .env python -m scripts.benchmark_inference \
  --ref-wav ../fish-speech/inputs/reference.mp3 \
  --output-dir outputs/benchmark-compact --compact-context
```

#### 重复合成与批量台词

在默认的 40 步下加速角色台词，可在原启动命令末尾加 `--cache-time-conditioning`，或在
`.env` 设置 `IRODORI_CACHE_TIME_CONDITIONING=1`。同一 RF 时间点、精度和有效批量大小下，
每层 AdaLN 的偏移、缩放和门值与台词、音色无关。首次计算后复用这些张量，既有的文本、语气和
说话人 K/V 缓存继续生效。时间条件缓存默认关闭，每个运行时最多保存 64 MiB 的张量。
超过预算的采样日程、MeanFlow、编译模式以及加载动态 LoRA 后的请求走原有计算路径。

批量脚本可以设置 `IRODORI_MAX_BATCH_SIZE=2`，或在启动时加 `--max-batch-size 2`。
服务在最早一条请求到达后最多等 `IRODORI_BATCH_WAIT_MS` 毫秒，默认 20 ms。
兼容的并发请求、非流式长文本的分段、Fish 批量文件中的多行都能共享一次 RF 采样。
批量文件保留原始行号，每行从传入的 seed 开始，各分段依次加一。SSE 每次只提交当前段。
合批失败时各条分别重试。默认批量为 1，交互调用直接开始合成。调度方式参考
[上游 Server 的合批实现](https://github.com/Aratako/Irodori-TTS-Server/pull/16)。

OpenAI Speech 和 Chat 都接受可选请求字段 `"irodori": {"num_steps": 32}`。原 Fish 两个克隆接口
也接受可选表单字段 `num_steps`。保留旧客户端时，可在服务端设置
`IRODORI_DEFAULT_NUM_STEPS` 或 `--num-steps`。优先级依次为请求、服务配置、模型默认值
（RF 40 步，MeanFlow 4 步）。DACVAE 设备和精度可以用 `--codec-device` 和
`--codec-precision` 独立设置，服务默认使用 CPU 和 FP32。

下表在 48 GB 的 M4 Pro 上使用同一份 v4-Large、麦昆 rank1 参考、seed 42 和紧凑 K/V。
两句成品分别长 4.16 秒、3.72 秒。每种配置预热一轮，随后在同一进程中交错测量三轮，列出
每轮完成两句的耗时中位数。计时从运行时收到请求到 CPU 解码结束，关闭水印，排除模型加载、
HTTP 和写文件耗时。

| 配置 | 两句总用时 | 比逐句 40 步少用时 |
| --- | ---: | ---: |
| 逐句 40 步 | 16.95 s | 基准 |
| 逐句 40 步，复用时间条件 | 14.99 s | 11.6% |
| 两句合批，40 步 | 15.70 s | 7.4% |
| 逐句 32 步 | 14.08 s | 16.9% |
| 逐句 24 步 | 11.54 s | 31.9% |

逐句 40 步基准中，两句的 RF 采样合计中位数为 13.78 秒，CPU DACVAE 解码为 2.45 秒。
两句的 40 步时间条件缓存共用了 45 MiB 张量，浮点波形与关闭缓存时逐采样点相等。
用原 Fish 客户端核对了单句、带空行的批量文件、下载和停服。帝王的 `tdl004`、`tdl007`
和麦昆的 `msw003`、`msw020` 在 40 步单句缓存模式下转为 PCM16 后，均与先前保存的角色音频逐点一致。
合批改变了 FP16 矩阵形状，这两句和逐句基准的波形相关系数分别为 0.999982 和 0.999996。
减少步数会改变生成结果，可用相同参考和 seed 试听。整个 20 轮配置测量（共 40 句）中，
进程物理占用峰值为 12.06 GiB，结束时为 11.17 GiB，采样到的 Metal 驱动分配峰值为 9.38 GiB。
这些数值对应本次台词长度和 macOS 统一内存。

用 `scripts.benchmark_inference` 复测时，可重复传 `--text` 指定台词，使用
`--num-steps`、`--cache-time-conditioning`、`--batch-size` 和 `--no-watermark` 切换配置。
每个输出目录包含 WAV、各阶段计时和浮点波形 SHA-256。同批各条记录共享一次 `elapsed_s`。
Linux 可指定 `--device cuda --checkpoint <本地-Small-目录> --codec-device cpu`。
记录中的 `rss_after_gib` 是进程的请求后常驻内存，`cuda_peak_allocated_gib` 和
`cuda_peak_reserved_gib` 分别是该次合成期间的 CUDA 张量分配峰值和分配器保留峰值。

## Quick Start

### Simple Inference

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/sample.wav
```

### Gradio Web UI

For reference-audio cloning and Speaker Inversion:

```bash
uv run --no-sync python gradio_app.py --server-name 0.0.0.0 --server-port 7860
```

Open `http://localhost:7860`.

For VoiceDesign with caption and reference-audio conditioning:

```bash
uv run --no-sync python gradio_app_voicedesign.py --server-name 0.0.0.0 --server-port 7861
```

Open `http://localhost:7861`. Both UIs default to `Aratako/Irodori-TTS-v4.1-Small`.
The hosted [v4.1-Small demo](https://huggingface.co/spaces/Aratako/Irodori-TTS-v4.1-Small-Demo)
also supports caption and reference-audio conditioning.

## Inference

### Local Checkpoints

Local checkpoints (`.pt` or `.safetensors`) are also supported:

```bash
uv run --no-sync python infer.py \
  --checkpoint outputs/checkpoint_final.safetensors \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/sample.wav
```

### Inference without Reference Audio

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --no-ref \
  --output-wav outputs/sample.wav
```

### VoiceDesign

v4-Small supports caption conditioning. It can run with
caption only by passing `--no-ref`, or with both reference speech and caption by passing
`--ref-wav`, `--ref-wavs`, `--ref-latent`, `--ref-latents`, or `--ref-embed`.

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --caption "落ち着いた、近い距離感の女性話者" \
  --no-ref \
  --output-wav outputs/sample_voice_design.wav
```

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --text "あははっ🤭、それ本当に言ってるの？…😮‍💨まぁ、君らしいけどね。" \
  --caption "余裕のある大人の男性。親しい相手に対して、くだけた雰囲気で呆れながらも楽しそうに話している。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/sample_voice_design_ref_caption.wav
```

The older `Aratako/Irodori-TTS-500M-v2-VoiceDesign` checkpoint is still supported, but it is caption-only and intentionally ignores speaker/reference conditioning.

### Multiple Reference Clips

Long-reference checkpoints can concatenate multiple reference clips in the specified order:

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --text "複数の参照音声を使って合成します。" \
  --caption "落ち着いた自然な声" \
  --ref-wavs ref_01.wav ref_02.wav ref_03.wav \
  --output-wav outputs/sample_long_reference.wav
```

Each waveform is encoded independently before its latent is concatenated. The combined
reference is trimmed to the checkpoint's maximum reference duration. Use `--ref-latents`
in the same way for precomputed latent files.

For v4-Small, prefer multiple clean, shorter clips from the same speaker when using a long
reference. The model was trained with randomly concatenated short utterances, and the measured
speaker-similarity benefit used the same construction. A combined duration of approximately
30 seconds already captured most of the measured gain. A single uninterrupted long recording
is accepted by inference, but that input format has not been evaluated and may behave differently.

In Gradio, upload reference clips in the desired order; they can be reordered before generation.

### LoRA Adapters

LoRA adapter directories can be loaded dynamically at inference time without
exporting a merged checkpoint:

```bash
uv run --no-sync python infer.py \
  --checkpoint path/to/base_model.safetensors \
  --lora-adapter outputs/irodori_tts_lora/checkpoint_final \
  --text "こんにちは、私はAIです。これはLoRA推論のテストです。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/sample_lora.wav
```

### Speaker Inversion

Speaker Inversion embedding checkpoints can be used with the same base model that
was used for inversion training. Pass the embedding with `--ref-embed`;
it is mutually exclusive with `--ref-wav`, `--ref-latent`, and `--no-ref`.

```bash
uv run --no-sync python infer.py \
  --checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors \
  --ref-embed outputs/speaker_inversion/name/checkpoint_final.speaker.safetensors \
  --text "こんにちは、私はAIです。これはSpeaker Inversion推論のテストです。" \
  --output-wav outputs/sample_speaker_inversion.wav
```

### Output Duration

v4-Small integrates duration prediction into inference.
When `--seconds` is omitted, the runtime estimates the output length from the input
text and enabled conditions, then generates audio for that estimated duration. Use
`--duration-scale` to multiply the predicted length (`>1` longer, `<1` shorter). For
exact control, pass `--seconds` manually.

Older v2 checkpoints were trained with fixed-length 30-second targets. They remain
supported by the current codebase and still accept manual `--seconds`, but forcing a
non-default duration can reduce audio quality; prefer v4-Small for automatic
or scaled duration control.

### Sway Sampling

For faster experimental inference, Sway Sampling can be combined with fewer Euler
steps:

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --ref-wav path/to/reference.wav \
  --num-steps 6 \
  --t-schedule-mode sway \
  --sway-coeff -1.0 \
  --output-wav outputs/sample_sway.wav
```

### Additional Inference Notes

For tuning guidance and detailed explanations of inference options, see the
[Parameter Guide](docs/parameters.md).

Standalone `infer.py` applies [SilentCipher](https://github.com/sony/silentcipher) when the dependency and weights are available. The local HTTP service and `scripts.audition` enable it with `IRODORI_WATERMARK=1`.

## Training

This section describes how to train **Irodori-TTS-v4.1-Small**. For training instructions
for previous models, refer to the documentation in the corresponding version tags.

### 1. Prepare the Training Manifest

Encodes audio from a Hugging Face dataset into DACVAE latents and produces a JSONL manifest for training.

```bash
uv run --no-sync python prepare_manifest.py \
  --dataset myorg/my_dataset \
  --split train \
  --audio-column audio \
  --text-column text \
  --caption-column caption \
  --speaker-column speaker \
  --output-manifest data/train_manifest.jsonl \
  --latent-dir data/latents \
  --device cuda
```

v4-Small learns from text, speaker/reference audio, and captions. Include `speaker_id` and
`caption` where available so all three conditioning paths can be trained. A Speaker
Inversion manifest does not require `speaker_id`, because the run learns one shared speaker
embedding from the target-speaker samples.

The manifest `caption` value may also be a list of strings; training randomly selects one
non-empty caption each time that row is loaded.

This produces a JSONL manifest with entries like:

```json
{"text": "こんにちは", "caption": "落ち着いた、近い距離感の女性話者", "latent_path": "data/latents/00001.pt", "speaker_id": "myorg/my_dataset:speaker_001", "num_frames": 750}
```

### 2. Full-Model Fine-Tuning

Fine-tune v4-Small from its inference checkpoint on a single GPU:

```bash
uv run --no-sync python train.py \
  --config configs/train_v4_small.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/irodori_tts \
  --init-checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors
```

The v4-Small config updates the RF body, duration predictor, and shared text/caption backbone
jointly. `--init-checkpoint` loads the model weights and starts a new optimizer and schedule.
See the [Parameter Guide](docs/parameters.md#duration-predictor) for duration predictor details.

Multi-GPU DDP training:

```bash
uv run --no-sync torchrun --nproc_per_node 4 train.py \
  --config configs/train_v4_small.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/irodori_tts \
  --init-checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors \
  --device cuda
```

Training supports YAML config files with `model` and `train` sections. CLI arguments take precedence over YAML values. See `uv run --no-sync python train.py --help` for all available options.
For a more detailed explanation of model and training config fields, see [Parameter Guide](docs/parameters.md).

### 3. LoRA Fine-Tuning

Start a new training run from released inference weights (`.safetensors`). This initializes only the model weights; optimizer / scheduler state starts fresh. The duration predictor is kept as part of the saved adapter by default.

```bash
uv run --no-sync python train.py \
  --config configs/train_v4_small_lora.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/irodori_tts_lora \
  --init-checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors
```

The v4-Small LoRA config targets diffusion attention by default and saves the duration
predictor with the adapter. To adapt the shared ModernBERT backbone, select the
`pretrained_backbone_attn` or `pretrained_backbone_attn_mlp` target preset.

LoRA target presets, adapter saving behavior, and resume details are covered in the
[Parameter Guide](docs/parameters.md).

### 4. Speaker Inversion

Speaker Inversion trains only a small set of speaker embedding tokens while keeping the
base Irodori-TTS model frozen. It is useful when you want a reusable speaker identity
checkpoint instead of providing reference audio at every inference call.

Prepare a manifest from the target speaker's audio, then initialize from v4-Small:

```bash
uv run --no-sync python train.py \
  --config configs/train_v4_small_speaker_inversion.yaml \
  --manifest data/target_speaker_manifest.jsonl \
  --init-checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors \
  --output-dir outputs/speaker_inversion/name
```

The saved checkpoints are embedding-only `.speaker.safetensors` files, for example
`outputs/speaker_inversion/name/checkpoint_final.speaker.safetensors`. Use that file
with the base model during inference:

```bash
uv run --no-sync python infer.py \
  --checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors \
  --ref-embed outputs/speaker_inversion/name/checkpoint_final.speaker.safetensors \
  --text "こんにちは、これは学習した話者埋め込みを使った推論です。" \
  --output-wav outputs/sample_speaker_inversion.wav
```

To continue from a saved embedding, set `speaker_inversion_init_embedding` in the
config or pass `--speaker-inversion-init-embedding path/to/checkpoint.speaker.safetensors`.
Full trainer `--resume` is intentionally not used for Speaker Inversion checkpoints.
Enable `gradient_checkpointing: true` or pass `--gradient-checkpointing` if GPU memory is tight.

### 5. Resume Interrupted Training

Resume an existing training run from a training checkpoint. Full-model runs use `.pt`; LoRA runs use checkpoint directories. Both restore optimizer, scheduler, and step state.

```bash
uv run --no-sync python train.py \
  --config configs/train_v4_small.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/irodori_tts \
  --resume outputs/irodori_tts/checkpoint_0010000.pt
```

LoRA resume example:

```bash
uv run --no-sync python train.py \
  --config configs/train_v4_small_lora.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/irodori_tts_lora \
  --resume outputs/irodori_tts_lora/checkpoint_0010000
```

If you move a LoRA checkpoint to another environment and the original base-checkpoint path is no longer valid, pass `--init-checkpoint path/to/base_model.safetensors` together with `--resume` to override the saved base-model path.

### 6. Convert a Training Checkpoint

Convert a training checkpoint to inference-only safetensors format:

```bash
uv run --no-sync python convert_checkpoint_to_safetensors.py outputs/checkpoint_final.pt
```

LoRA adapter checkpoints can also be converted directly:

```bash
uv run --no-sync python convert_checkpoint_to_safetensors.py outputs/irodori_tts_lora/checkpoint_final
```

LoRA adapter checkpoints are merged into the base model automatically during conversion, so the exported `.safetensors` file is directly usable for inference. If you do not want to merge the adapter, pass the adapter directory directly to `infer.py --lora-adapter` or the matching Gradio field.

For checkpoints with a pretrained text encoder, conversion also writes a `tokenizer/`
directory beside the safetensors file and embeds the encoder architecture config in the file.
Keep the safetensors file and `tokenizer/` directory together when publishing or moving the model.

## Irodori-TTS-v4.1-Small-MF

[Aratako/Irodori-TTS-v4.1-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF)
is a MeanFlow-distilled version of
[Aratako/Irodori-TTS-v4.1-Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small)
for few-step generation. MeanFlow inference defaults to four sampling steps.

The condition encoders and duration predictor are frozen during distillation, while the entire
student DiT, including the added interval-length embedding, is trained. MeanFlow checkpoints
are detected automatically by the CLI and UI.

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small-MF \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/sample_meanflow.wav
```

Distillation uses `configs/train_v4_small_meanflow.yaml`:

```bash
uv run --no-sync python train.py \
  --config configs/train_v4_small_meanflow.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/irodori_v4_1_meanflow
```

Set `train.teacher_checkpoint` in the config before starting. See the
[MeanFlow guide](docs/meanflow.md) for inference and distillation details.

## Quantization

Quantized variants of Irodori-TTS reduce the memory required by the TTS model during
inference. Pre-quantized v4-Small checkpoints are available from
[Aratako/Irodori-TTS-v4.1-Small-Quantized](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-Quantized).
Select a variant by appending its subdirectory name to the Hugging Face repository ID:

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small-Quantized/int8-weight-only \
  --model-precision bf16 \
  --text "こんにちは、私はAIです。" \
  --no-ref \
  --output-wav outputs/sample_int8.wav
```

Available schemes are `int8-weight-only` (W8A16), `int8-dynamic` (W8A8),
`int4-weight-only` (W4A16, group size 128 by default), `float8-weight-only` (FP8 weights
and BF16 activations), and `float8-dynamic` (FP8 weights and activations).
INT4 weight-only uses the CUDA tinygemm kernel and requires compute capability 8.0 or newer.
Only the selected model variant and its tokenizer assets are downloaded.

`--model-precision bf16` controls the unquantized layers and floating-point activations;
quantized weights retain their stored quantization format.

To quantize another compatible inference checkpoint locally, use
`quantize_checkpoint.py`. INT8 weight-only is the default:

```bash
uv run --no-sync python quantize_checkpoint.py path/to/model.safetensors \
  --quantization int8-weight-only \
  --output path/to/quantized/model.safetensors
```

The default `core` profile quantizes the attention and MLP weights in the text,
speaker, and diffusion Transformer blocks. Projectors, AdaLN, duration prediction,
and the codec remain unquantized. `--profile all-linear` is available for more aggressive
experimentation.

Dynamic `--lora-adapter` inference is supported with quantized base checkpoints.
Train the adapter against the matching full-precision base model.

## Project Structure

```text
Irodori-TTS/
├── train.py                    # Training entry point (DDP support)
├── infer.py                    # CLI inference
├── gradio_app.py               # Gradio web UI
├── gradio_app_voicedesign.py   # Gradio web UI for VoiceDesign checkpoints
├── prepare_manifest.py         # Dataset -> DACVAE latent preprocessing
├── convert_checkpoint_to_safetensors.py  # Checkpoint converter
├── quantize_checkpoint.py      # torchao checkpoint quantization
│
├── docs/
│   ├── meanflow.md           # MeanFlow inference and distillation guide
│   └── parameters.md         # Detailed parameter guide
│
├── irodori_tts/                # Core library
│   ├── attention.py            # Mask-aware SDPA and optional FlashAttention-3 dispatch
│   ├── model.py                # TextToLatentRFDiT architecture
│   ├── meanflow.py             # MeanFlow target construction and sampling
│   ├── rf.py                   # Rectified Flow utilities & Euler CFG sampling
│   ├── codec.py                # DACVAE codec wrapper
│   ├── dataset.py              # Dataset and collator
│   ├── tokenizer.py            # Pretrained LLM tokenizer wrapper
│   ├── config.py               # Model and training config dataclasses
│   ├── inference_runtime.py    # Cached, thread-safe inference runtime
│   ├── lora.py                 # PEFT LoRA integration helpers
│   ├── quantization.py         # torchao checkpoint serialization/load helpers
│   ├── speaker_inversion.py    # Speaker Inversion embedding save/load helpers
│   ├── text_normalization.py   # Japanese text normalization
│   ├── optim.py                # Muon + AdamW optimizer
│   └── progress.py             # Training progress tracker
│
└── configs/
    ├── train_v4_small.yaml                    # Irodori-TTS-v4-Small training config
    ├── train_v4_small_duration.yaml           # v4.1-Small duration-only update
    ├── train_v4_small_meanflow.yaml           # v4.1-Small MeanFlow distillation
    ├── train_v4_small_lora.yaml               # v4-Small LoRA fine-tuning config
    ├── train_v4_small_speaker_inversion.yaml  # v4-Small Speaker Inversion config
    ├── train_v4_large.yaml                    # v4-Large body training
    ├── train_v4_large_duration.yaml           # v4-Large duration predictor training
    ├── train_500m_v3_phase1_body.yaml        # 500M v3 body training config
    ├── train_500m_v3_phase2_duration.yaml    # 500M v3 duration-predictor training config
    ├── train_500m_v3_voice_design_phase1_body.yaml     # 600M v3 VoiceDesign body config
    ├── train_500m_v3_voice_design_phase2_duration.yaml # 600M v3 VoiceDesign duration config
    ├── train_500m_v3_voice_design_lora.yaml            # 600M v3 VoiceDesign RF+duration LoRA config
    ├── train_500m_v3_lora.yaml               # 500M v3 LoRA fine-tuning config
    ├── train_500m_v3_speaker_inversion.yaml  # 500M v3 Speaker Inversion config
    ├── train_500m_v2.yaml                    # 500M v2 backward-compatible model config
    ├── train_500m_v2_lora.yaml               # 500M v2 LoRA fine-tuning config
    ├── train_500m_v2_voice_design.yaml       # 500M v2 VoiceDesign full fine-tuning config
    ├── train_500m_v2_voice_design_lora.yaml  # 500M v2 VoiceDesign LoRA fine-tuning config
    ├── train_500m.yaml                       # 500M v1 model config
    └── train_2.5b.yaml                       # 2.5B parameter model config
```

## License

- **Code**: [MIT License](LICENSE)
- **Model Weights**: Please refer to the [Irodori-TTS-v4.1-Small model card](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) for licensing details

## Acknowledgments

This project builds upon the following works:

- [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/) — Architecture and training design reference
- [dots.tts](https://github.com/studio-dots-ai/dots.tts) — MeanFlow implementation reference
- [DACVAE](https://github.com/facebookresearch/dacvae) — Audio VAE
- [SilentCipher](https://github.com/sony/silentcipher) — Audio watermarking

## Citation

```bibtex
@misc{irodori-tts,
  author = {Chihiro Arata},
  title = {Irodori-TTS: A Flow Matching-based Text-to-Speech Model with Emoji-driven Style Control},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/Aratako/Irodori-TTS}}
}
```

## Sponsors

Thank you to our sponsors for supporting the development of Irodori-TTS!

- [オナカユル](https://github.com/onaka-yurusugi)
- [黒神](https://github.com/kokushin)
