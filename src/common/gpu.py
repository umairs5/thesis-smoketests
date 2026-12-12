"""GPU detection and compute-dtype selection."""

from __future__ import annotations

BF16_GPUS = ("A100", "L4", "H100")
FP16_GPUS = ("T4",)


def dtype_for_gpu(gpu_name: str) -> tuple[str, str | None]:
    """Map a CUDA device name to (dtype_name, warning_or_None).

    L4/A100/H100 -> bfloat16. T4 -> float16 with a warning (no bf16 support; results
    may differ from bf16 runs). Any other device raises: decide explicitly, don't guess.
    """
    upper = gpu_name.upper()
    if any(tag in upper for tag in BF16_GPUS):
        return "bfloat16", None
    if any(tag in upper for tag in FP16_GPUS):
        return "float16", (
            f"WARNING: {gpu_name} has no bfloat16 support; running in float16. "
            "Numbers are not directly comparable to bf16 (L4/A100) runs."
        )
    raise RuntimeError(
        f"Unrecognised GPU '{gpu_name}'. Supported: {BF16_GPUS + FP16_GPUS}. "
        "Add it to src/common/gpu.py deliberately."
    )


def detect_gpu() -> dict[str, str | None]:
    """Return {'gpu_name', 'dtype', 'warning'} for cuda:0. Raises if no CUDA device."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU visible. In Colab: Runtime > Change runtime type > GPU."
        )
    name = torch.cuda.get_device_name(0)
    dtype, warning = dtype_for_gpu(name)
    return {"gpu_name": name, "dtype": dtype, "warning": warning}


def torch_dtype(dtype_name: str):  # -> torch.dtype
    import torch

    return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_name]
