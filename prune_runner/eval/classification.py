from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def evaluate_classification(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    num_classes: int | None = None,
) -> dict:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    if num_classes is None:
        num_classes = 1000
    per_class_correct = [0] * num_classes
    per_class_total = [0] * num_classes

    for batch in tqdm(val_loader, desc="eval", leave=False):
        images, targets = batch[0], batch[1]
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss_sum += F.cross_entropy(logits, targets, reduction="sum").item()
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += targets.numel()
        for c in range(num_classes):
            mask = targets == c
            per_class_total[c] += mask.sum().item()
            per_class_correct[c] += ((preds == targets) & mask).sum().item()

    per_class = {}
    for c in range(num_classes):
        if per_class_total[c] > 0:
            per_class[str(c)] = 100.0 * per_class_correct[c] / per_class_total[c]

    n = max(total, 1)
    return {
        "top1": 100.0 * correct / n,
        "val_loss": loss_sum / n,
        "per_class": per_class,
    }
