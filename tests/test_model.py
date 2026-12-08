"""model.py のテスト."""

import pytest
import torch

from mnist_classifier.model import NUM_CLASSES, MnistCnn


@pytest.mark.parametrize("batch_size", [1, 8, 64])
def test_output_shape(batch_size: int) -> None:
    # Arrange
    model = MnistCnn()
    images = torch.randn(batch_size, 1, 28, 28)

    # Act
    log_probabilities = model(images)

    # Assert
    assert log_probabilities.shape == (batch_size, NUM_CLASSES)


def test_output_is_log_probability() -> None:
    # Arrange
    model = MnistCnn().eval()
    images = torch.randn(4, 1, 28, 28)

    # Act
    probabilities = model(images).exp()

    # Assert: 各画像について、10クラスの確率の合計が1になる
    assert torch.allclose(probabilities.sum(dim=1), torch.ones(4))
