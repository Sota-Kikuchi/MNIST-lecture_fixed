"""モデルの学習処理."""

import torch
from torch import nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    log_interval: int = 10,
    dry_run: bool = False,
) -> float:
    """モデルを1エポック分学習し、学習データでの平均損失を返す."""
    model.train()
    total_loss = 0.0
    num_samples = 0
    for batch_index, (images, targets) in enumerate(train_loader):
        images, targets = images.to(device), targets.to(device)

        optimizer.zero_grad()
        log_probabilities = model(images)
        loss = nn.functional.nll_loss(log_probabilities, targets)
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        num_samples += batch_size

        if batch_index % log_interval == 0:
            progress_percent = 100.0 * batch_index / len(train_loader)
            print(
                f"Train Epoch: {epoch} [{num_samples} samples ({progress_percent:.0f}%)]"
                f"\tLoss: {loss.item():.6f}"
            )
        if dry_run:
            break

    return total_loss / num_samples
