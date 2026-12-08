"""MNISTの分類モデルを学習・評価するスクリプト.

実行例: uv run scripts/train.py --epochs 1
"""

import argparse
from pathlib import Path

import torch
from torch.optim.lr_scheduler import StepLR

from mnist_classifier.data import create_data_loaders
from mnist_classifier.evaluation import evaluate
from mnist_classifier.model import MnistCnn
from mnist_classifier.training import train_one_epoch
from mnist_classifier.utils import select_device

# このファイル (scripts/train.py) の1つ上の階層がプロジェクトのルート
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"


def parse_args() -> argparse.Namespace:
    """コマンドライン引数を読み込む (引数とデフォルト値は元コードと同じ)."""
    parser = argparse.ArgumentParser(description="PyTorch MNIST Example")
    parser.add_argument("--batch-size", type=int, default=64, help="学習時のバッチサイズ")
    parser.add_argument("--test-batch-size", type=int, default=1000, help="評価時のバッチサイズ")
    parser.add_argument("--epochs", type=int, default=14, help="学習のエポック数")
    parser.add_argument("--lr", type=float, default=1.0, help="学習率")
    parser.add_argument("--gamma", type=float, default=0.7, help="1エポックごとに学習率に掛ける係数")
    parser.add_argument("--no-accel", action="store_true", help="GPUなどを使わずCPUで実行する")
    parser.add_argument("--dry-run", action="store_true", help="1バッチだけ学習して動作確認する")
    parser.add_argument("--seed", type=int, default=1, help="乱数のシード")
    parser.add_argument("--log-interval", type=int, default=10, help="何バッチごとに損失を表示するか")
    parser.add_argument("--save-model", action="store_true", help="学習済みモデルを保存する")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = select_device(use_accelerator=not args.no_accel)
    use_accelerator = device.type != "cpu"

    train_loader, test_loader = create_data_loaders(
        data_dir=DATA_DIR,
        train_batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        use_accelerator=use_accelerator,
    )

    model = MnistCnn().to(device)
    optimizer = torch.optim.Adadelta(model.parameters(), lr=args.lr)
    scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            epoch=epoch,
            log_interval=args.log_interval,
            dry_run=args.dry_run,
        )
        result = evaluate(model, test_loader, device)
        print(
            f"\nTest set: Average loss: {result.average_loss:.4f}, "
            f"Accuracy: {result.num_correct}/{result.num_samples} ({100 * result.accuracy:.0f}%)\n"
        )
        scheduler.step()

    if args.save_model:
        MODELS_DIR.mkdir(exist_ok=True)
        torch.save(model.state_dict(), MODELS_DIR / "mnist_cnn.pt")


if __name__ == "__main__":
    main()
