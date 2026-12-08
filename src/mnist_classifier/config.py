"""実験設定の読み込み."""

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    """学習に使うハイパーパラメータなどの設定."""

    seed: int
    epochs: int
    train_batch_size: int
    test_batch_size: int
    learning_rate: float
    lr_decay_gamma: float
    log_interval: int
    use_accelerator: bool
    save_model: bool


def load_config(config_path: Path) -> TrainConfig:
    """TOML形式の設定ファイルを読み込み、TrainConfigを返す.

    設定ファイルに足りない項目や余分な項目があるとエラーになる.
    """
    with config_path.open("rb") as config_file:
        config_values = tomllib.load(config_file)
    return TrainConfig(**config_values)
