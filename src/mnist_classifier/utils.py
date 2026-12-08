"""汎用的な関数."""

import torch


def select_device(use_accelerator: bool) -> torch.device:
    """GPUなどのアクセラレータが使えればそれを、使えなければCPUを返す."""
    if use_accelerator and torch.accelerator.is_available():
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is not None:
            return accelerator
    return torch.device("cpu")
