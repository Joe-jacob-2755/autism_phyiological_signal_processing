"""Device / execution-provider detection. Portable across CUDA, DirectML, CPU.

Every helper degrades gracefully: absence of CUDA / torch-directml / sklearnex
is never an error, just falls through to the next option. The chain is:

  PyTorch  : CUDA -> DirectML -> CPU
  ONNX RT  : CUDAExecutionProvider -> DmlExecutionProvider -> CPUExecutionProvider
  XGBoost  : device="cuda" if torch.cuda is available else device="cpu"
  sklearn  : sklearnex.patch_sklearn() if installed (Intel oneAPI fast paths)

Override env vars:
  TORCH_DEVICE_OVERRIDE=cpu  -> force CPU (numerics check / debug)
  ORT_EP_OVERRIDE=cpu        -> force ONNX Runtime CPU EP only
  SKLEARN_INTELEX=0          -> disable the sklearn-intelex patch
"""
from __future__ import annotations

import os


def pick_torch_device():
    """Return the best available torch device. CUDA > DirectML > CPU."""
    if os.environ.get("TORCH_DEVICE_OVERRIDE", "").lower() == "cpu":
        import torch
        return torch.device("cpu")
    try:
        import torch
        if torch.cuda.is_available():
            return torch.device("cuda")
    except Exception:
        pass
    try:
        import torch_directml
        if torch_directml.is_available():
            return torch_directml.device()
    except Exception:
        pass
    import torch
    return torch.device("cpu")


def pick_ort_providers() -> list[str]:
    """Return ordered ONNX Runtime providers list. CUDA > DML > CPU."""
    if os.environ.get("ORT_EP_OVERRIDE", "").lower() == "cpu":
        return ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]
    want = ["CUDAExecutionProvider", "DmlExecutionProvider",
            "CPUExecutionProvider"]
    picked = [p for p in want if p in avail]
    return picked or ["CPUExecutionProvider"]


def xgb_kwargs_for_device() -> dict:
    """XGBoost device kwargs. Auto-picks CUDA when torch.cuda is available."""
    try:
        import torch
        if torch.cuda.is_available():
            return {"tree_method": "hist", "device": "cuda"}
    except Exception:
        pass
    return {"tree_method": "hist", "device": "cpu"}


def maybe_patch_sklearn_intel() -> bool:
    """Apply Intel oneAPI sklearn fast paths when available (Intel CPU / iGPU).

    No-op on non-Intel hardware. Set SKLEARN_INTELEX=0 to disable.
    Returns True if the patch was applied.
    """
    if os.environ.get("SKLEARN_INTELEX", "1") == "0":
        return False
    try:
        from sklearnex import patch_sklearn
        patch_sklearn()
        return True
    except ImportError:
        return False
