# Copyright (c) 2026 Bytedance Ltd. and/or its affiliate
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Device helpers shared by CUDA, Apple MPS, and CPU entry points."""

import os
from contextlib import nullcontext

import torch


def resolve_device(device="auto") -> torch.device:
    """Resolve ``auto`` to CUDA, MPS, then CPU.

    Explicit CUDA/MPS requests fail early when the backend is unavailable so a
    run does not silently fall back to a much slower device.
    """
    if isinstance(device, torch.device):
        return device
    if device is None:
        device = "auto"
    requested = str(device).lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this Python environment.")
    if resolved.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available in this Python environment.")
    return resolved


def set_active_device(device) -> None:
    device = resolve_device(device)
    if device.type == "cuda":
        torch.cuda.set_device(device)


def _dtype_from_name(name):
    if isinstance(name, torch.dtype):
        return name
    if name is None:
        return None
    normalized = str(name).replace("torch.", "").lower()
    aliases = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if normalized not in aliases:
        raise ValueError(f"Unsupported torch dtype '{name}'. Use bfloat16, float16, or float32.")
    return aliases[normalized]


def get_torch_dtype(device="auto", dtype=None) -> torch.dtype:
    """Return the preferred model dtype for a device.

    ``BERNINI_TORCH_DTYPE`` can force ``bfloat16``, ``float16``, or ``float32``.
    CUDA keeps the upstream bf16 default. MPS defaults to fp16 because bf16 is
    still uneven across PyTorch/MPS releases; CPU defaults to fp32 for operator
    coverage.
    """
    env_dtype = _dtype_from_name(os.environ.get("BERNINI_TORCH_DTYPE"))
    if env_dtype is not None:
        return env_dtype
    explicit = _dtype_from_name(dtype)
    if explicit is not None:
        return explicit
    resolved = resolve_device(device)
    if resolved.type == "cuda":
        return torch.bfloat16
    if resolved.type == "mps":
        return torch.float16
    return torch.float32


def get_config_torch_dtype(config, device="auto") -> torch.dtype:
    return get_torch_dtype(device, getattr(config, "torch_dtype", None))


def autocast_for_device(device, dtype=None):
    resolved = resolve_device(device)
    if resolved.type == "cuda" and dtype is not torch.float32:
        return torch.amp.autocast("cuda", dtype=dtype or torch.bfloat16)
    return nullcontext()


def clear_device_cache(device=None) -> None:
    if device is None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available() and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        return

    resolved = resolve_device(device)
    if resolved.type == "cuda":
        torch.cuda.empty_cache()
    elif resolved.type == "mps" and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
