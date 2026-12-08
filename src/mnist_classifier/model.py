"""MNIST分類用のモデルの定義."""

import torch
from torch import nn

NUM_CLASSES = 10


class MnistCnn(nn.Module):
    """MNISTの画像を10クラスに分類する畳み込みニューラルネットワーク.

    構造は元コード (pytorch/examples の Net) と同じ.
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1)
        self.dropout_after_conv = nn.Dropout(p=0.25)
        self.dropout_after_fc = nn.Dropout(p=0.5)
        # 28x28 → conv1 → 26x26 → conv2 → 24x24 → max_pool → 12x12 (64チャネル)
        self.fc1 = nn.Linear(in_features=64 * 12 * 12, out_features=128)
        self.fc2 = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """画像のバッチ (N, 1, 28, 28) を受け取り、各クラスの対数確率 (N, 10) を返す."""
        x = torch.relu(self.conv1(images))
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, kernel_size=2)
        x = self.dropout_after_conv(x)
        x = torch.flatten(x, start_dim=1)
        x = torch.relu(self.fc1(x))
        x = self.dropout_after_fc(x)
        x = self.fc2(x)
        return torch.log_softmax(x, dim=1)
