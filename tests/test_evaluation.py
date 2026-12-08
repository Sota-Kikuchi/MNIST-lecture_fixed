"""evaluation.py のテスト."""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mnist_classifier.evaluation import EvaluationResult, evaluate


class AlwaysPredictZero(nn.Module):
    """どんな画像に対しても、クラス0の確率が最も高くなるテスト用のモデル."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(images.size(0), 10)
        logits[:, 0] = 10.0
        return torch.log_softmax(logits, dim=1)


def test_accuracy() -> None:
    result = EvaluationResult(average_loss=0.5, num_correct=3, num_samples=4)

    assert result.accuracy == 0.75


def test_evaluate_counts_correct_predictions() -> None:
    # Arrange: 正解ラベルが0の画像が3枚、1の画像が1枚
    images = torch.randn(4, 1, 28, 28)
    labels = torch.tensor([0, 0, 0, 1])
    data_loader = DataLoader(TensorDataset(images, labels), batch_size=2)

    # Act
    result = evaluate(AlwaysPredictZero(), data_loader, torch.device("cpu"))

    # Assert: 常に0と予測するので、4枚中3枚が正解になる
    assert result.num_correct == 3
    assert result.num_samples == 4
    assert result.accuracy == 0.75
