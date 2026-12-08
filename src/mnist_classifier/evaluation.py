"""モデルの性能評価."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class EvaluationResult:
    """評価結果をまとめたデータ."""

    average_loss: float
    num_correct: int
    num_samples: int

    @property
    def accuracy(self) -> float:
        """正解率 (0〜1)."""
        return self.num_correct / self.num_samples


def evaluate(model: nn.Module, data_loader: DataLoader, device: torch.device) -> EvaluationResult:
    """データセット全体でモデルを評価し、平均損失と正解数を返す."""
    model.eval()
    total_loss = 0.0
    num_correct = 0
    num_samples = 0
    with torch.no_grad():
        for images, targets in data_loader:
            images, targets = images.to(device), targets.to(device)
            log_probabilities = model(images)
            total_loss += nn.functional.nll_loss(log_probabilities, targets, reduction="sum").item()
            predicted_labels = log_probabilities.argmax(dim=1)
            num_correct += (predicted_labels == targets).sum().item()
            num_samples += targets.size(0)

    return EvaluationResult(
        average_loss=total_loss / num_samples,
        num_correct=int(num_correct),
        num_samples=num_samples,
    )
