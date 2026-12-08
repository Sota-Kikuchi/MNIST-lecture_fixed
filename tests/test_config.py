"""config.py のテスト."""

from pathlib import Path

import pytest

from mnist_classifier.config import TrainConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("config_name", ["default.toml", "debug.toml"])
def test_project_config_files_can_be_loaded(config_name: str) -> None:
    config = load_config(PROJECT_ROOT / "configs" / config_name)

    assert isinstance(config, TrainConfig)
    assert config.epochs > 0


def test_missing_item_raises_error(tmp_path: Path) -> None:
    # Arrange: epochs などが書かれていない、不完全な設定ファイル
    config_path = tmp_path / "broken.toml"
    config_path.write_text("seed = 1\n", encoding="utf-8")

    # Act & Assert
    with pytest.raises(TypeError):
        load_config(config_path)
