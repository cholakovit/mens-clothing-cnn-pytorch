# Men's clothing image classifier (PyTorch)

8-class CNN for men's clothing: casual/formal shirts, formal pants, jeans, cargos, hoodies, printed/solid t-shirts. Training uses `ImageFolder`; inference loads `checkpoint.pt` and `meta.json`.

## Model

`ClothingCNN`: four conv blocks with filters 32 → 64 → 128 → 256, batch norm, ReLU, pooling, then adaptive average pooling and a small MLP classifier. Input images are resized to 224×224 and normalized with ImageNet mean/std.

## Requirements

- Python 3.10+
- Dependencies: `torch`, `torchvision`, `pillow`, `tqdm` (see `pyproject.toml`)

## Setup

```bash
cd classification
uv sync
```

## Inference

Requires `checkpoint.pt` and `meta.json` in this directory.

```bash
uv run python predict.py path/to/image.jpg
```

## Training

Expects an `ImageFolder` layout at `archive/dataset_clean/<class_name>/*.jpg` (one subfolder per class). Adjust `DATA_DIR` in `train.py` if your data lives elsewhere.

```bash
uv run python train.py
```

Writes `checkpoint.pt` and `meta.json`.

## Files

| File | Role |
|------|------|
| `model.py` | `ClothingCNN` |
| `train.py` | Train / validation split, save weights + class map |
| `predict.py` | Load checkpoint, classify one image |
| `meta.json` | `class_to_idx` / `idx_to_class` for labels |

## License

Add a `LICENSE` file if you publish the repository.
