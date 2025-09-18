# Simple CNN Project

This project provides a minimal PyTorch CNN and training script for MNIST/CIFAR-10.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Train

Basic examples:

```bash
# MNIST
python -m src.train --dataset mnist --epochs 5 --batch-size 128 --output-dir outputs/mnist

# CIFAR-10
python -m src.train --dataset cifar10 --epochs 20 --batch-size 128 --output-dir outputs/cifar10 --amp
```

Flags:

- `--dataset`: mnist or cifar10
- `--data-dir`: where datasets are stored/downloaded
- `--output-dir`: where checkpoints are saved
- `--base-channels`: model width (32, 48, 64, ...)
- `--amp`: enable mixed precision on CUDA
