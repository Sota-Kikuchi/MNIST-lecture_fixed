"""mnist_classifier パッケージのテスト."""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from mnist_classifier.evaluation import evaluate
from mnist_classifier.model import MnistCnn
from mnist_classifier.utils import set_seed


def test_model_output_shape() -> None:
    # Arrange: MNISTと同じ形 (1チャネル, 28x28) のランダムな画像8枚
    model = MnistCnn()
    images = torch.randn(8, 1, 28, 28)

    # Act
    outputs = model(images)

    # Assert: 画像1枚ごとに10クラス分の出力がある
    assert outputs.shape == (8, 10)


class AlwaysPredictZero(nn.Module):
    """どんな画像に対しても「0」と予測するテスト用のモデル."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = torch.zeros(images.size(0), 10)
        logits[:, 0] = 10.0
        return torch.log_softmax(logits, dim=1)


def test_evaluate_counts_correct_predictions() -> None:
    # Arrange: 正解ラベルが0の画像が3枚、1の画像が1枚
    images = torch.randn(4, 1, 28, 28)
    labels = torch.tensor([0, 0, 0, 1])
    data_loader = DataLoader(TensorDataset(images, labels), batch_size=2)

    # Act
    result = evaluate(AlwaysPredictZero(), data_loader, torch.device("cpu"))

    # Assert: 常に0と予測するので、4枚中3枚が正解になる
    assert result.num_correct == 3
    assert result.accuracy == 0.75


def test_set_seed_makes_results_reproducible() -> None:
    # Arrange & Act: 同じシードで2回乱数を作る
    set_seed(42)
    first = torch.rand(5)
    set_seed(42)
    second = torch.rand(5)

    # Assert
    assert torch.equal(first, second)
    