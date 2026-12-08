# MNIST-lecture_fixed

PyTorch公式の [examples\MNIST](https://github.com/pytorch/examples/blob/main/mnist/main.py) を、講義で学んだ方法で改良したリポジトリ
元のコードは `original\main.py`  (BSD 3-Clause License、`original/LICENSE`)

## 実行方法

```
uv sync
uv run scripts/train.py --config configs/debug.toml
uv run pytest
```