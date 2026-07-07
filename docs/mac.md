# Bernini on macOS / Apple Silicon

This branch adds an experimental macOS path for local development and
renderer-only Bernini-R smoke testing.

## What works

- Importing the package without CUDA or FlashAttention.
- Installing the renderer stack on Apple Silicon with `requirements-mac.txt`.
- Reading videos through `imageio-ffmpeg` when `decord` has no macOS wheel for
  the active Python version.
- Running single-process entry points with `--device auto`, `--device mps`, or
  `--device cpu`.
- Launching the Gradio demo in single-process mode with `--device mps`.

## Current limits

- Official-quality video inference is still a CUDA workload. The upstream
  reference environment is H100/H800/H200 with CUDA and FlashAttention.
- Multi-process `torchrun` / Ulysses runs remain CUDA-only.
- Full Bernini includes the Qwen/VL planner and VeOmni path. This branch avoids
  blocking renderer-only imports, but full Bernini on MPS is not a validated
  production path.
- MPS is memory- and operator-limited. Start with Bernini-R 1.3B, image tasks,
  low resolution, and low step counts.

## Setup

```bash
cd /Users/xhm5/work/solo1/Bernini
python3.11 -m venv .venv-mac
source .venv-mac/bin/activate
pip install -U pip
pip install -r requirements-mac.txt
```

## Hugging Face mirror

Model weights are loaded through the Hugging Face Hub APIs used by
`from_pretrained`. In mainland China, set `HF_ENDPOINT` before the first run to
download from a mirror:

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/Users/xhm5/work/solo1/models/huggingface
```

Unset `HF_ENDPOINT` to switch back to the official Hugging Face endpoint:

```bash
unset HF_ENDPOINT
```

For unsupported MPS operators, PyTorch can fall back to CPU:

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

MPS defaults to fp16 in this branch. If an op fails because of dtype support,
force fp32:

```bash
export BERNINI_TORCH_DTYPE=float32
```

## Example

Renderer-only, single process:

```bash
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/Users/xhm5/work/solo1/models/huggingface

python infer_single_gpu.py \
  --device mps \
  --config ByteDance/Bernini-R-1.3B-Diffusers \
  --case assets/testcases/t2i/t2i.json \
  --num_frames 1 \
  --height 256 \
  --width 256 \
  --num_inference_steps 4
```

Gradio, single process:

```bash
python gradio_demo.py \
  --device mps \
  --config ByteDance/Bernini-R-1.3B-Diffusers \
  --port 7860
```

If this is too slow or fails on memory, use a CUDA Linux host for actual video
generation and keep the Mac as the control/development machine.
