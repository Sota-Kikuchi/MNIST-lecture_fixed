"""training.py のテスト."""

import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from mnist_classifier.model import MnistCnn
from mnist_classifier.training import train_one_epoch


@pytest.fixture
def small_train_loader() -> DataLoader:
    """MNISTと同じ形のランダムな画像32枚からなる、テスト用のDataLoader."""
    torch.manual_seed(0)
    images = torch.randn(32, 1, 28, 28)
    labels = torch.randint(0, 10, (32,))
    return DataLoader(TensorDataset(images, labels), batch_size=8)


def test_train_one_epoch_returns_finite_loss(small_train_loader: DataLoader) -> None:
    # Arrange
    model = MnistCnn()
    optimizer = torch.optim.Adadelta(model.parameters(), lr=1.0)

    # Act
    average_loss = train_one_epoch(model, small_train_loader, optimizer, torch.device("cpu"), epoch=1)

    # Assert
    assert math.isfinite(average_loss)
    assert average_loss > 0.0


def test_train_one_epoch_updates_parameters(small_train_loader: DataLoader) -> None:
    # Arrange
    model = MnistCnn()
    optimizer = torch.optim.Adadelta(model.parameters(), lr=1.0)
    weights_before = model.fc2.weight.detach().clone()

    # Act
    train_one_epoch(model, small_train_loader, optimizer, torch.device("cpu"), epoch=1)

    # Assert: 学習によってパラメータが変化している
    assert not torch.equal(weights_before, model.fc2.weight)
