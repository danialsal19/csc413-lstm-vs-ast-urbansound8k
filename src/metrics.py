"""Classification and efficiency metrics shared by training and evaluation."""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch
from torch import Tensor, nn

from src.data import CLASS_NAMES, SAFETY_CRITICAL_CLASSES


def confusion_from_predictions(labels: Tensor, predictions: Tensor, num_classes: int = 10) -> Tensor:
    if labels.ndim != 1 or predictions.ndim != 1:
        raise ValueError("Labels and predictions must be 1-D tensors.")
    if labels.shape != predictions.shape:
        raise ValueError("Labels and predictions must have the same shape.")
    encoded = labels.to(dtype=torch.int64) * num_classes + predictions.to(dtype=torch.int64)
    return torch.bincount(encoded.cpu(), minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )


def metrics_from_confusion(confusion: Tensor) -> Dict[str, object]:
    confusion = confusion.to(dtype=torch.float64)
    true_positive = confusion.diag()
    predicted_count = confusion.sum(dim=0)
    support = confusion.sum(dim=1)
    precision = true_positive / predicted_count.clamp_min(1)
    recall = true_positive / support.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    total = confusion.sum().clamp_min(1)
    accuracy = float(true_positive.sum().div(total).item())
    macro_f1 = float(f1.mean().item())

    per_class: Dict[str, Dict[str, float]] = {}
    for index, class_name in enumerate(CLASS_NAMES):
        per_class[class_name] = {
            "precision": float(precision[index].item()),
            "recall": float(recall[index].item()),
            "f1": float(f1[index].item()),
            "support": int(support[index].item()),
        }

    safety = {
        class_name: per_class[class_name]
        for class_name in SAFETY_CRITICAL_CLASSES
        if class_name in per_class
    }
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "safety_critical": safety,
        "confusion_matrix": confusion.to(dtype=torch.int64).tolist(),
    }


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def count_all_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def mean_std(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        raise ValueError("Cannot aggregate an empty value list.")
    tensor = torch.tensor(list(values), dtype=torch.float64)
    return {
        "mean": float(tensor.mean().item()),
        "std": float(tensor.std(unbiased=False).item()) if len(values) > 1 else 0.0,
        "values": [float(value) for value in values],
    }


def flatten_confusion(matrices: Sequence[Sequence[Sequence[int]]]) -> List[List[int]]:
    total = torch.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=torch.int64)
    for matrix in matrices:
        total += torch.tensor(matrix, dtype=torch.int64)
    return total.tolist()
