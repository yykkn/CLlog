from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from typing import Tuple

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from .models.cnn import build_cnn_for_dataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    dataset: str
    data_dir: str
    output_dir: str
    epochs: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    num_workers: int
    base_channels: int
    dropout_p: float
    device: str
    seed: int
    amp: bool


def get_dataloaders(cfg: TrainConfig, in_channels: int) -> Tuple[DataLoader, DataLoader]:
    name = cfg.dataset.lower()

    if name in {"mnist", "fashionmnist", "fmnist"}:
        mean, std = (0.1307,), (0.3081,)
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        dataset_train = datasets.MNIST(cfg.data_dir, train=True, download=True, transform=train_transform)
        dataset_val = datasets.MNIST(cfg.data_dir, train=False, download=True, transform=test_transform)
    elif name == "cifar10":
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        dataset_train = datasets.CIFAR10(cfg.data_dir, train=True, download=True, transform=train_transform)
        dataset_val = datasets.CIFAR10(cfg.data_dir, train=False, download=True, transform=test_transform)
    else:
        raise ValueError(f"Unsupported dataset: {cfg.dataset}")

    train_loader = DataLoader(dataset_train, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    val_loader = DataLoader(dataset_val, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    return train_loader, val_loader


def evaluate(model: nn.Module, data_loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total_correct += predicted.eq(targets).sum().item()
            total_samples += inputs.size(0)

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = total_correct / max(total_samples, 1)
    return avg_loss, accuracy


def train(cfg: TrainConfig) -> None:
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = torch.device(cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    set_seed(cfg.seed)

    model, in_channels = build_cnn_for_dataset(cfg.dataset, base_channels=cfg.base_channels, dropout_p=cfg.dropout_p)
    model.to(device)

    train_loader, val_loader = get_dataloaders(cfg, in_channels)

    optimizer = AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp and device.type == "cuda")

    best_val_acc = 0.0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        running_correct = 0
        running_samples = 0

        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)
        for inputs, targets in progress:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                outputs = model(inputs)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            _, predicted = outputs.max(1)
            running_loss += loss.item() * inputs.size(0)
            running_correct += predicted.eq(targets).sum().item()
            running_samples += inputs.size(0)

            avg_loss = running_loss / max(running_samples, 1)
            avg_acc = running_correct / max(running_samples, 1)
            progress.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{avg_acc:.3f}"})

        scheduler.step()

        val_loss, val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch}: train_loss={avg_loss:.4f} train_acc={avg_acc:.3f} val_loss={val_loss:.4f} val_acc={val_acc:.3f}")

        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "epoch": epoch,
                "val_accuracy": val_acc,
                "config": cfg.__dict__,
            }, os.path.join(cfg.output_dir, "best_model.pt"))

        torch.save({
            "model_state": model.state_dict(),
            "epoch": epoch,
            "val_accuracy": val_acc,
            "config": cfg.__dict__,
        }, os.path.join(cfg.output_dir, "last_model.pt"))


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a Simple CNN on MNIST or CIFAR-10")
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "cifar10"], help="Dataset to use")
    parser.add_argument("--data-dir", type=str, default="/workspace/data", help="Directory to store datasets")
    parser.add_argument("--output-dir", type=str, default="/workspace/outputs", help="Directory to store outputs")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--base-channels", type=int, default=32, help="Model width multiplier")
    parser.add_argument("--dropout-p", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="auto", help="'cuda', 'cpu', or 'auto'")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Enable automatic mixed precision on CUDA")

    args = parser.parse_args()
    return TrainConfig(
        dataset=args.dataset,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        base_channels=args.base_channels,
        dropout_p=args.dropout_p,
        device=args.device,
        seed=args.seed,
        amp=args.amp,
    )


def main() -> None:
    cfg = parse_args()
    train(cfg)


if __name__ == "__main__":
    main()
