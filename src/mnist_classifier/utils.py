"""汎用的な関数."""

import json
import random
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch


def select_device(use_accelerator: bool) -> torch.device:
    """GPUなどのアクセラレータが使えればそれを、使えなければCPUを返す."""
    if use_accelerator and torch.accelerator.is_available():
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is not None:
            return accelerator
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Python・NumPy・PyTorchの乱数のシードをまとめて固定する."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # GPUを使う場合も、同じ計算結果になるようにする
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_commit_hash() -> str | None:
    """現在のGitのコミットハッシュを返す. 取得できなければNoneを返す."""
    try:
        completed = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def save_json(data: dict[str, Any], output_path: Path) -> None:
    """辞書をJSONファイルとして保存する."""
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(data, output_file, ensure_ascii=False, indent=2)
