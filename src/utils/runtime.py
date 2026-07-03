"""Runtime performance options for CPU/GPU training."""
from __future__ import annotations

from dataclasses import dataclass

import torch


def _amp_dtype_from_name(name: str) -> torch.dtype:
    normalized = name.lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if normalized in {"fp16", "float16", "half"}:
        return torch.float16
    raise ValueError(f"Unsupported amp dtype: {name}")


@dataclass(frozen=True)
class RuntimeOptions:
    """Resolved runtime options after accounting for the active device."""

    amp: bool = False
    amp_dtype: torch.dtype = torch.float16
    channels_last: bool = False
    tf32: bool = False
    cudnn_benchmark: bool = False
    non_blocking: bool = False
    deterministic: bool = True

    @classmethod
    def from_config(cls, config: dict, device: torch.device) -> "RuntimeOptions":
        runtime_cfg = config.get("runtime", {})
        is_cuda = device.type == "cuda"
        deterministic = bool(runtime_cfg.get("deterministic", True))
        return cls(
            amp=bool(runtime_cfg.get("amp", False)) and is_cuda,
            amp_dtype=_amp_dtype_from_name(runtime_cfg.get("amp_dtype", "float16")),
            channels_last=bool(runtime_cfg.get("channels_last", False)) and is_cuda,
            tf32=bool(runtime_cfg.get("tf32", False)) and is_cuda,
            cudnn_benchmark=bool(runtime_cfg.get("cudnn_benchmark", False)) and is_cuda,
            non_blocking=bool(runtime_cfg.get("non_blocking", False)) and is_cuda,
            deterministic=deterministic if is_cuda else True,
        )

    @property
    def use_grad_scaler(self) -> bool:
        return self.amp and self.amp_dtype == torch.float16


def configure_torch_runtime(options: RuntimeOptions) -> None:
    """Apply global torch backend options for the current process."""
    torch.backends.cuda.matmul.allow_tf32 = options.tf32
    torch.backends.cudnn.allow_tf32 = options.tf32
    torch.backends.cudnn.deterministic = options.deterministic
    torch.backends.cudnn.benchmark = options.cudnn_benchmark
    if options.tf32:
        torch.set_float32_matmul_precision("high")


def apply_model_memory_format(model: torch.nn.Module, options: RuntimeOptions) -> torch.nn.Module:
    """Use channels-last layout for convolution-heavy models when requested."""
    if options.channels_last:
        return model.to(memory_format=torch.channels_last)
    return model


def move_batch_tensor(tensor: torch.Tensor, device: torch.device, options: RuntimeOptions) -> torch.Tensor:
    """Move a batch tensor with optional non-blocking copy and channels-last layout."""
    tensor = tensor.to(device, non_blocking=options.non_blocking)
    if options.channels_last and tensor.ndim == 4 and tensor.is_floating_point():
        tensor = tensor.contiguous(memory_format=torch.channels_last)
    return tensor
