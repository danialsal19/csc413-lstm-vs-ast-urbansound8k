import argparse
import copy
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, TypedDict

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from src.data import (
    UrbanSound8KDataset,
    fit_feature_normalization,
    get_fold_split,
    get_recording_ids_by_fold,
)
from src.models import LSTMClassifier


class FoldResult(TypedDict):
    test_fold: int
    validation_fold: int
    training_folds: List[int]
    excluded_training_recording_ids: int
    excluded_validation_recording_ids: int
    best_epoch: int
    test_loss: float
    accuracy: float
    macro_f1: float
    confusion_matrix: List[List[int]]
    checkpoint_path: str


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_loader(
    dataset: UrbanSound8KDataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def _run_epoch(
    model: LSTMClassifier,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[float, Tensor]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_examples = 0
    confusion = torch.zeros((10, 10), dtype=torch.int64)

    with torch.set_grad_enabled(training):
        for features, labels in loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.shape[0]
            total_loss += loss.item() * batch_size
            total_examples += batch_size
            predictions = logits.argmax(dim=1)
            encoded = labels * 10 + predictions
            confusion += torch.bincount(encoded.cpu(), minlength=100).reshape(10, 10)

    if total_examples == 0:
        raise ValueError("Cannot evaluate an empty data loader.")
    return total_loss / total_examples, confusion


def _metrics(confusion: Tensor) -> Dict[str, float]:
    confusion = confusion.to(dtype=torch.float64)
    true_positive = confusion.diag()
    precision_denominator = confusion.sum(dim=0)
    recall_denominator = confusion.sum(dim=1)
    precision = true_positive / precision_denominator.clamp_min(1)
    recall = true_positive / recall_denominator.clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    total = confusion.sum().clamp_min(1)
    return {
        "accuracy": float(true_positive.sum().div(total).item()),
        "macro_f1": float(f1.mean().item()),
    }


def _train_fold(
    test_fold: int,
    *,
    data_root: Path,
    batch_size: int,
    epochs: int,
    patience: int,
    learning_rate: float,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    num_workers: int,
    seed: int,
    device: torch.device,
    checkpoint_dir: Path,
    feature_cache: Optional[Dict[str, Tensor]],
) -> FoldResult:
    training_folds, validation_fold = get_fold_split(test_fold)
    recording_ids_by_fold = get_recording_ids_by_fold(data_root)
    test_recording_ids = recording_ids_by_fold[test_fold]
    validation_recording_ids = recording_ids_by_fold[validation_fold]
    training_recording_ids = set().union(
        *(recording_ids_by_fold[fold] for fold in training_folds)
    )
    validation_exclusions = test_recording_ids
    training_exclusions = test_recording_ids | validation_recording_ids

    normalization_data = UrbanSound8KDataset(
        data_root,
        folds=training_folds,
        exclude_recording_ids=training_exclusions,
        feature_cache=feature_cache,
    )
    normalization = fit_feature_normalization(normalization_data)

    training_data = UrbanSound8KDataset(
        data_root,
        folds=training_folds,
        normalization=normalization,
        augment=True,
        exclude_recording_ids=training_exclusions,
        feature_cache=feature_cache,
    )
    validation_data = UrbanSound8KDataset(
        data_root,
        folds=(validation_fold,),
        normalization=normalization,
        exclude_recording_ids=validation_exclusions,
        feature_cache=feature_cache,
    )
    test_data = UrbanSound8KDataset(
        data_root,
        folds=(test_fold,),
        normalization=normalization,
        feature_cache=feature_cache,
    )

    training_loader = _make_loader(training_data, batch_size, num_workers, True, device)
    validation_loader = _make_loader(validation_data, batch_size, num_workers, False, device)
    test_loader = _make_loader(test_data, batch_size, num_workers, False, device)

    _set_seed(seed + test_fold)
    model = LSTMClassifier(
        input_size=training_data.feature_config.n_mels,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    best_validation_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        training_loss, _ = _run_epoch(model, training_loader, loss_function, device, optimizer)
        validation_loss, validation_confusion = _run_epoch(
            model, validation_loader, loss_function, device
        )
        validation_metrics = _metrics(validation_confusion)
        print(
            f"fold {test_fold:02d} epoch {epoch:02d}: "
            f"train_loss={training_loss:.4f} val_loss={validation_loss:.4f} "
            f"val_accuracy={validation_metrics['accuracy']:.4f} "
            f"val_macro_f1={validation_metrics['macro_f1']:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError(f"No validation checkpoint was produced for fold {test_fold}.")
    model.load_state_dict(best_state)
    test_loss, test_confusion = _run_epoch(model, test_loader, loss_function, device)
    test_metrics = _metrics(test_confusion)
    checkpoint_path = checkpoint_dir / f"fold_{test_fold:02d}.pt"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_state_dict": {
                name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
            },
            "model_config": {
                "input_size": training_data.feature_config.n_mels,
                "hidden_size": hidden_size,
                "num_layers": num_layers,
                "num_classes": 10,
                "dropout": dropout,
            },
            "feature_config": asdict(training_data.feature_config),
            "normalization": {
                "mean": normalization[0],
                "standard_deviation": normalization[1],
            },
            "split": {
                "test_fold": test_fold,
                "validation_fold": validation_fold,
                "training_folds": list(training_folds),
                "excluded_training_recording_ids": len(
                    training_recording_ids & training_exclusions
                ),
                "excluded_validation_recording_ids": len(
                    validation_recording_ids & validation_exclusions
                ),
            },
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "test_metrics": {
                "loss": test_loss,
                "accuracy": test_metrics["accuracy"],
                "macro_f1": test_metrics["macro_f1"],
                "confusion_matrix": test_confusion.tolist(),
            },
        },
        checkpoint_path,
    )
    return {
        "test_fold": test_fold,
        "validation_fold": validation_fold,
        "training_folds": list(training_folds),
        "excluded_training_recording_ids": len(
            training_recording_ids & training_exclusions
        ),
        "excluded_validation_recording_ids": len(
            validation_recording_ids & validation_exclusions
        ),
        "best_epoch": best_epoch,
        "test_loss": test_loss,
        "accuracy": test_metrics["accuracy"],
        "macro_f1": test_metrics["macro_f1"],
        "confusion_matrix": test_confusion.tolist(),
        "checkpoint_path": str(checkpoint_path),
    }


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train and evaluate the LSTM on UrbanSound8K.")
    parser.add_argument("--data-root", type=Path, default=project_root / "data")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or another torch device")
    parser.add_argument("--cache-features", action="store_true")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=project_root / "checkpoints" / "lstm_cv",
        help="Directory for one best-validation checkpoint per test fold.",
    )
    parser.add_argument("--output", type=Path, help="Optional path for the cross-validation JSON.")
    args = parser.parse_args()

    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
        parser.error("epochs, patience, and batch size must be positive.")
    if args.learning_rate <= 0 or args.hidden_size <= 0 or args.num_layers <= 0:
        parser.error("learning rate, hidden size, and layer count must be positive.")
    if args.num_workers < 0 or not 0.0 <= args.dropout < 1.0:
        parser.error("num-workers must be non-negative and dropout must be in [0, 1).")
    if not args.folds or len(set(args.folds)) != len(args.folds):
        parser.error("folds must be a non-empty list without duplicates.")
    if any(fold not in range(1, 11) for fold in args.folds):
        parser.error("fold numbers must be between 1 and 10.")
    return args


def main() -> None:
    args = _parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    feature_cache: Optional[Dict[str, Tensor]] = {} if args.cache_features else None
    fold_results: List[FoldResult] = []
    for fold in args.folds:
        result = _train_fold(
            fold,
            data_root=args.data_root,
            batch_size=args.batch_size,
            epochs=args.epochs,
            patience=args.patience,
            learning_rate=args.learning_rate,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            num_workers=args.num_workers,
            seed=args.seed,
            device=device,
            checkpoint_dir=args.checkpoint_dir,
            feature_cache=feature_cache,
        )
        fold_results.append(result)
        print(
            f"fold {fold:02d} test: loss={result['test_loss']:.4f} "
            f"accuracy={result['accuracy']:.4f} macro_f1={result['macro_f1']:.4f}"
        )

    summary = {
        "folds": fold_results,
        "mean_accuracy": sum(float(result["accuracy"]) for result in fold_results)
        / len(fold_results),
        "mean_macro_f1": sum(float(result["macro_f1"]) for result in fold_results)
        / len(fold_results),
    }
    print(json.dumps(summary, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
