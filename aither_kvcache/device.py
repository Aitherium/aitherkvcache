"""Backend-agnostic accelerator detection for aither-kvcache (Action #046).

Replaces hardcoded ``device="cuda"`` assumptions so CUDA, AMD ROCm/HIP,
Apple Metal (MPS), and CPU hosts work transparently without PyTorch CUDA lock-in.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

BackendKind = Literal["cuda", "rocm", "mps", "cpu"]


@dataclass(frozen=True)
class DeviceInfo:
    backend: BackendKind
    torch_device: str
    device_name: str
    index: int = 0


def detect_device(preferred: str | None = None) -> DeviceInfo:
    """Detect the active compute device (auto -> cuda|rocm -> mps -> cpu)."""
    req = (preferred or os.environ.get("AITHER_KVCACHE_DEVICE") or "auto").strip().lower()
    if req == "cpu":
        return DeviceInfo(backend="cpu", torch_device="cpu", device_name="cpu")

    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return DeviceInfo(backend="cpu", torch_device="cpu", device_name="cpu")

    if req in ("auto", "cuda", "rocm", "hip"):
        if hasattr(torch, "cuda") and torch.cuda.is_available():
            is_hip = bool(getattr(getattr(torch, "version", None), "hip", None))
            backend: BackendKind = "rocm" if is_hip else "cuda"
            try:
                name = str(torch.cuda.get_device_name(0))
            except Exception:
                name = backend
            return DeviceInfo(backend=backend, torch_device="cuda:0", device_name=name, index=0)

    if req in ("auto", "mps", "metal"):
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return DeviceInfo(backend="mps", torch_device="mps", device_name="apple-mps", index=0)

    return DeviceInfo(backend="cpu", torch_device="cpu", device_name="cpu")


def resolve_torch_device(preferred: str | None = None) -> str:
    """Return a PyTorch device string without raising when CUDA is unavailable."""
    return detect_device(preferred).torch_device


def is_accelerator_available() -> bool:
    return detect_device("auto").backend != "cpu"
