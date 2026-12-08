"""utils.py のテスト."""

import json
from pathlib import Path

import torch

from mnist_classifier.utils import save_json, set_seed


def test_set_seed_makes_random_numbers_reproducible() -> None:
    # Arrange & Act: 同じシードで2回乱数を作る
    set_seed(42)
    first = torch.rand(5)
    set_seed(42)
    second = torch.rand(5)

    # Assert
    assert torch.equal(first, second)


def test_save_json(tmp_path: Path) -> None:
    # Arrange
    data = {"accuracy": 0.98, "message": "日本語も保存できる"}
    output_path = tmp_path / "results.json"

    # Act
    save_json(data, output_path)

    # Assert
    with output_path.open(encoding="utf-8") as saved_file:
        assert json.load(saved_file) == data
