# MNISTデータセットの読み込みと前処理

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# MNISTの学習データ全体の画素値の平均と標準偏差
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


def build_transform() -> transforms.Compose:
    """画像をテンソルに変換し、平均0・標準偏差1に正規化する処理を返す"""
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ]
    )


def create_data_loaders(
    data_dir: Path,
    train_batch_size: int,
    test_batch_size: int,
    use_accelerator: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """学習用とテスト用のDataLoaderを作成する"""
    transform = build_transform()
    train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=transform)

    # GPU使う場合のみ、データ読み込みを高速化する設定
    num_workers = 1 if use_accelerator else 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_accelerator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_accelerator,
    )
    return train_loader, test_loader
