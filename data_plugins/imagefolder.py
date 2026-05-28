"""
ImageFolder dataloader plugin.

Expected layout:
  {root}/{train_dir}/{class_name}/*.jpg
  {root}/{val_dir}/{class_name}/*.jpg

YAML:
  data:
    plugin: data_plugins.imagefolder
    root: /path/to/dataset
    train_dir: train
    val_dir: val
    batch_size: 32
    image_size: 224
"""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_dataloaders(cfg):
    data = cfg.section("data")
    root = data.get("root")
    if not root:
        raise ValueError("data.root is required for data_plugins.imagefolder")

    root_path = Path(root).expanduser().resolve()
    train_dir = root_path / str(data.get("train_dir", "train"))
    val_dir = root_path / str(data.get("val_dir", "val"))
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    if not val_dir.is_dir():
        raise FileNotFoundError(f"Validation directory not found: {val_dir}")

    batch_size = int(data.get("batch_size", 32))
    num_workers = int(data.get("num_workers", 0))
    image_size = int(data.get("image_size", 224))

    tfm = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_ds = datasets.ImageFolder(train_dir, transform=tfm)
    val_ds = datasets.ImageFolder(val_dir, transform=tfm)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    meta = {"num_classes": len(train_ds.classes), "class_names": train_ds.classes}
    return train_loader, val_loader, meta
