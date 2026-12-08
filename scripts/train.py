"""MNISTの分類モデルを学習・評価し、結果を保存するスクリプト.

実行例:
    uv run scripts/train.py                              # configs/default.toml で学習
    uv run scripts/train.py --config configs/debug.toml  # 1エポックだけ動作確認
"""

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch
from torch.optim.lr_scheduler import StepLR

from mnist_classifier.config import load_config
from mnist_classifier.data import create_data_loaders
from mnist_classifier.evaluation import evaluate
from mnist_classifier.model import MnistCnn
from mnist_classifier.training import train_one_epoch
from mnist_classifier.utils import get_git_commit_hash, save_json, select_device, set_seed

# このファイル (scripts/train.py) の1つ上の階層がプロジェクトのルート
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.toml"


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を読み込む."""
    parser = argparse.ArgumentParser(description="MNISTの分類モデルを学習する")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="設定ファイルのパス")
    parser.add_argument("--dry-run", action="store_true", help="1バッチだけ学習して動作確認する")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    set_seed(config.seed)
    device = select_device(config.use_accelerator)

    # 実行ごとに日時の名前のフォルダを作り、結果をまとめて保存する
    run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = OUTPUTS_DIR / run_name
    run_dir.mkdir(parents=True)
    print(f"Results will be saved to: {run_dir}")

    train_loader, test_loader = create_data_loaders(
        data_dir=DATA_DIR,
        train_batch_size=config.train_batch_size,
        test_batch_size=config.test_batch_size,
        use_accelerator=device.type != "cpu",
    )

    model = MnistCnn().to(device)
    optimizer = torch.optim.Adadelta(model.parameters(), lr=config.learning_rate)
    scheduler = StepLR(optimizer, step_size=1, gamma=config.lr_decay_gamma)

    epoch_metrics = []
    for epoch in range(1, config.epochs + 1):
        learning_rate = scheduler.get_last_lr()[0]
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch=epoch,
            log_interval=config.log_interval,
            dry_run=args.dry_run,
        )
        result = evaluate(model, test_loader, device)
        print(
            f"\nTest set: Average loss: {result.average_loss:.4f}, "
            f"Accuracy: {result.num_correct}/{result.num_samples} ({100 * result.accuracy:.2f}%)\n"
        )
        epoch_metrics.append(
            {
                "epoch": epoch,
                "learning_rate": learning_rate,
                "train_loss": train_loss,
                "test_loss": result.average_loss,
                "test_accuracy": result.accuracy,
            }
        )
        scheduler.step()

    # どの設定・どのコードで実験したかと、エポックごとの結果を保存する
    save_json(
        {
            "run_name": run_name,
            "config_path": str(args.config),
            "config": asdict(config),
            "git_commit": get_git_commit_hash(),
            "torch_version": torch.__version__,
            "device": str(device),
            "dry_run": args.dry_run,
            "final_test_accuracy": epoch_metrics[-1]["test_accuracy"],
            "epochs": epoch_metrics,
        },
        run_dir / "results.json",
    )

    if config.save_model:
        MODELS_DIR.mkdir(exist_ok=True)
        model_path = MODELS_DIR / f"mnist_cnn_{run_name}.pt"
        torch.save(model.state_dict(), model_path)
        print(f"Model saved to: {model_path}")


if __name__ == "__main__":
    main()
