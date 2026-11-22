"""Unified 10-fold training for LSTM and pretrained AST on UrbanSound8K."""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, TypedDict

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from src.data import (
    UrbanSound8KDataset,
    feature_config_for,
    fit_feature_normalization,
    get_fold_split,
    get_recording_ids_by_fold,
)
from src.losses import build_loss, logit_margins
from src.metrics import count_trainable_parameters, metrics_from_confusion
from src.models import DEFAULT_AST_CHECKPOINT, ASTClassifier, LSTMClassifier


class FoldResult(TypedDict):
    test_fold: int
    validation_fold: int
    training_folds: List[int]
    excluded_training_recording_ids: int
    excluded_validation_recording_ids: int
    best_epoch: int
    mean_epoch_seconds: float
    test_loss: float
    accuracy: float
    macro_f1: float
    confusion_matrix: List[List[int]]
    history: List[Dict[str, float]]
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


def _build_model(
    model_name: str,
    *,
    feature_dim: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    pretrained_name: str,
    freeze_encoder: bool,
    device: torch.device,
) -> nn.Module:
    if model_name == "lstm":
        model: nn.Module = LSTMClassifier(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
    elif model_name == "ast":
        model = ASTClassifier(
            num_classes=10,
            pretrained_name=pretrained_name,
            freeze_encoder=freeze_encoder,
        )
    else:
        raise ValueError(f"Unknown model '{model_name}'.")
    return model.to(device)


def _build_optimizer(
    model_name: str,
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if model_name == "lstm":
        return torch.optim.Adam(parameters, lr=learning_rate, weight_decay=weight_decay)
    if model_name == "ast":
        return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
    raise ValueError(f"Unknown model '{model_name}'.")


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    *,
    collect_stability: bool = False,
) -> Tuple[float, Tensor, Dict[str, float]]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_examples = 0
    confusion = torch.zeros((10, 10), dtype=torch.int64)
    margin_sum = 0.0
    high_confidence = 0
    stability_examples = 0

    with torch.set_grad_enabled(training):
        for features, labels in loader:
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                assert optimizer is not None
                optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_examples += batch_size
            predictions = logits.argmax(dim=1)
            encoded = labels * 10 + predictions
            confusion += torch.bincount(encoded.cpu(), minlength=100).reshape(10, 10)

            if collect_stability:
                with torch.no_grad():
                    margins = logit_margins(logits.detach(), labels)
                    probabilities = torch.softmax(logits.detach(), dim=-1)
                    confidence = probabilities.max(dim=-1).values
                    margin_sum += float(margins.sum().item())
                    high_confidence += int((confidence >= 0.99).sum().item())
                    stability_examples += batch_size

    if total_examples == 0:
        raise ValueError("Cannot evaluate an empty data loader.")

    stability = {
        "mean_logit_margin": margin_sum / max(stability_examples, 1),
        "high_confidence_fraction": high_confidence / max(stability_examples, 1),
    }
    return total_loss / total_examples, confusion, stability


def _prepare_fold_datasets(
    test_fold: int,
    *,
    data_root: Path,
    model_name: str,
    feature_cache: Optional[Dict[str, Tensor]],
) -> Tuple[
    UrbanSound8KDataset,
    UrbanSound8KDataset,
    UrbanSound8KDataset,
    Tuple[Tensor, Tensor],
    Tuple[int, ...],
    int,
    int,
    int,
]:
    training_folds, validation_fold = get_fold_split(test_fold)
    recording_ids_by_fold = get_recording_ids_by_fold(data_root)
    test_recording_ids = recording_ids_by_fold[test_fold]
    validation_recording_ids = recording_ids_by_fold[validation_fold]
    training_recording_ids = set().union(
        *(recording_ids_by_fold[fold] for fold in training_folds)
    )
    validation_exclusions = test_recording_ids
    training_exclusions = test_recording_ids | validation_recording_ids
    feature_config = feature_config_for("ast" if model_name == "ast" else "lstm")

    normalization_data = UrbanSound8KDataset(
        data_root,
        folds=training_folds,
        feature_config=feature_config,
        exclude_recording_ids=training_exclusions,
        feature_cache=feature_cache,
    )
    normalization = fit_feature_normalization(normalization_data)

    training_data = UrbanSound8KDataset(
        data_root,
        folds=training_folds,
        feature_config=feature_config,
        normalization=normalization,
        augment=True,
        exclude_recording_ids=training_exclusions,
        feature_cache=feature_cache,
    )
    validation_data = UrbanSound8KDataset(
        data_root,
        folds=(validation_fold,),
        feature_config=feature_config,
        normalization=normalization,
        exclude_recording_ids=validation_exclusions,
        feature_cache=feature_cache,
    )
    test_data = UrbanSound8KDataset(
        data_root,
        folds=(test_fold,),
        feature_config=feature_config,
        normalization=normalization,
        feature_cache=feature_cache,
    )
    return (
        training_data,
        validation_data,
        test_data,
        normalization,
        training_folds,
        validation_fold,
        len(training_recording_ids & training_exclusions),
        len(validation_recording_ids & validation_exclusions),
    )


def train_fold(
    test_fold: int,
    *,
    model_name: str,
    loss_name: str,
    data_root: Path,
    batch_size: int,
    epochs: int,
    patience: int,
    learning_rate: float,
    weight_decay: float,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    pretrained_name: str,
    freeze_encoder: bool,
    num_workers: int,
    seed: int,
    device: torch.device,
    checkpoint_dir: Path,
    feature_cache: Optional[Dict[str, Tensor]],
) -> FoldResult:
    (
        training_data,
        validation_data,
        test_data,
        normalization,
        training_folds,
        validation_fold,
        excluded_training,
        excluded_validation,
    ) = _prepare_fold_datasets(
        test_fold,
        data_root=data_root,
        model_name=model_name,
        feature_cache=feature_cache,
    )

    training_loader = _make_loader(training_data, batch_size, num_workers, True, device)
    validation_loader = _make_loader(validation_data, batch_size, num_workers, False, device)
    test_loader = _make_loader(test_data, batch_size, num_workers, False, device)

    _set_seed(seed + test_fold)
    model = _build_model(
        model_name,
        feature_dim=training_data.feature_config.n_mels,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        pretrained_name=pretrained_name,
        freeze_encoder=freeze_encoder,
        device=device,
    )
    optimizer = _build_optimizer(model_name, model, learning_rate, weight_decay)
    loss_function = build_loss(loss_name)  # type: ignore[arg-type]

    best_validation_loss = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    history: List[Dict[str, float]] = []
    epoch_durations: List[float] = []

    for epoch in range(1, epochs + 1):
        epoch_started = time.perf_counter()
        training_loss, _, training_stability = _run_epoch(
            model,
            training_loader,
            loss_function,
            device,
            optimizer,
            collect_stability=True,
        )
        validation_loss, validation_confusion, validation_stability = _run_epoch(
            model,
            validation_loader,
            loss_function,
            device,
            collect_stability=True,
        )
        epoch_durations.append(time.perf_counter() - epoch_started)
        validation_metrics = metrics_from_confusion(validation_confusion)
        record = {
            "epoch": float(epoch),
            "train_loss": training_loss,
            "val_loss": validation_loss,
            "val_accuracy": float(validation_metrics["accuracy"]),  # type: ignore[arg-type]
            "val_macro_f1": float(validation_metrics["macro_f1"]),  # type: ignore[arg-type]
            "train_mean_logit_margin": training_stability["mean_logit_margin"],
            "train_high_confidence_fraction": training_stability["high_confidence_fraction"],
            "val_mean_logit_margin": validation_stability["mean_logit_margin"],
            "val_high_confidence_fraction": validation_stability["high_confidence_fraction"],
            "epoch_seconds": epoch_durations[-1],
        }
        history.append(record)
        print(
            f"{model_name}/{loss_name} fold {test_fold:02d} epoch {epoch:02d}: "
            f"train_loss={training_loss:.4f} val_loss={validation_loss:.4f} "
            f"val_accuracy={record['val_accuracy']:.4f} "
            f"val_macro_f1={record['val_macro_f1']:.4f} "
            f"margin={record['train_mean_logit_margin']:.3f}"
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
    test_loss, test_confusion, test_stability = _run_epoch(
        model, test_loader, loss_function, device, collect_stability=True
    )
    test_metrics = metrics_from_confusion(test_confusion)

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"fold_{test_fold:02d}.pt"
    model_config: Dict[str, object]
    if model_name == "lstm":
        model_config = {
            "input_size": training_data.feature_config.n_mels,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
            "num_classes": 10,
            "dropout": dropout,
        }
    else:
        model_config = {
            "num_classes": 10,
            "pretrained_name": pretrained_name,
            "freeze_encoder": freeze_encoder,
        }

    torch.save(
        {
            "format_version": 2,
            "model_name": model_name,
            "loss_name": loss_name,
            "model_state_dict": {
                name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
            },
            "model_config": model_config,
            "feature_config": asdict(training_data.feature_config),
            "normalization": {
                "mean": normalization[0],
                "standard_deviation": normalization[1],
            },
            "trainable_parameters": count_trainable_parameters(model),
            "split": {
                "test_fold": test_fold,
                "validation_fold": validation_fold,
                "training_folds": list(training_folds),
                "excluded_training_recording_ids": excluded_training,
                "excluded_validation_recording_ids": excluded_validation,
            },
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "history": history,
            "test_metrics": {
                "loss": test_loss,
                "accuracy": test_metrics["accuracy"],
                "macro_f1": test_metrics["macro_f1"],
                "per_class": test_metrics["per_class"],
                "safety_critical": test_metrics["safety_critical"],
                "confusion_matrix": test_confusion.tolist(),
                "mean_logit_margin": test_stability["mean_logit_margin"],
                "high_confidence_fraction": test_stability["high_confidence_fraction"],
            },
        },
        checkpoint_path,
    )
    return {
        "test_fold": test_fold,
        "validation_fold": validation_fold,
        "training_folds": list(training_folds),
        "excluded_training_recording_ids": excluded_training,
        "excluded_validation_recording_ids": excluded_validation,
        "best_epoch": best_epoch,
        "mean_epoch_seconds": sum(epoch_durations) / max(len(epoch_durations), 1),
        "test_loss": test_loss,
        "accuracy": float(test_metrics["accuracy"]),  # type: ignore[arg-type]
        "macro_f1": float(test_metrics["macro_f1"]),  # type: ignore[arg-type]
        "confusion_matrix": test_confusion.tolist(),
        "history": history,
        "checkpoint_path": str(checkpoint_path),
    }


def tune_hyperparameters(
    *,
    model_name: str,
    loss_name: str,
    data_root: Path,
    learning_rates: Sequence[float],
    batch_sizes: Sequence[int],
    epoch_grid: Sequence[int],
    patience: int,
    weight_decay: float,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    pretrained_name: str,
    freeze_encoder: bool,
    num_workers: int,
    seed: int,
    device: torch.device,
    feature_cache: Optional[Dict[str, Tensor]],
    tune_fold: int = 10,
) -> Dict[str, object]:
    """Validation-based grid search on a single official fold split."""
    best: Optional[Dict[str, object]] = None
    trials: List[Dict[str, object]] = []
    for learning_rate, batch_size, epochs in itertools.product(
        learning_rates, batch_sizes, epoch_grid
    ):
        print(
            f"tune {model_name}/{loss_name}: lr={learning_rate} "
            f"batch={batch_size} epochs={epochs}"
        )
        result = train_fold(
            tune_fold,
            model_name=model_name,
            loss_name=loss_name,
            data_root=data_root,
            batch_size=batch_size,
            epochs=epochs,
            patience=patience,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            pretrained_name=pretrained_name,
            freeze_encoder=freeze_encoder,
            num_workers=num_workers,
            seed=seed,
            device=device,
            checkpoint_dir=Path(__file__).resolve().parents[1]
            / "checkpoints"
            / "tune"
            / f"{model_name}_{loss_name}",
            feature_cache=feature_cache,
        )
        # Use best validation loss from the retained history.
        best_val = min(float(row["val_loss"]) for row in result["history"])
        trial = {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "epochs": epochs,
            "best_validation_loss": best_val,
            "test_accuracy": result["accuracy"],
            "test_macro_f1": result["macro_f1"],
        }
        trials.append(trial)
        if best is None or best_val < float(best["best_validation_loss"]):
            best = trial
    assert best is not None
    return {"best": best, "trials": trials}


def _parse_float_list(raw: str) -> List[float]:
    values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected a comma-separated list of floats.")
    return values


def _parse_int_list(raw: str) -> List[int]:
    values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise argparse.ArgumentTypeError("Expected a comma-separated list of ints.")
    return values


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Train LSTM or AST on UrbanSound8K with official 10-fold CV."
    )
    parser.add_argument("--model", choices=("lstm", "ast"), default="lstm")
    parser.add_argument("--loss", choices=("standard", "corrected"), default="standard")
    parser.add_argument("--data-root", type=Path, default=project_root / "data" / "raw")
    parser.add_argument("--folds", type=int, nargs="+", default=list(range(1, 11)))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--pretrained-name", default=DEFAULT_AST_CHECKPOINT)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or another torch device")
    parser.add_argument("--cache-features", action="store_true")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Directory for one best-validation checkpoint per test fold.",
    )
    parser.add_argument("--output", type=Path, help="Optional path for the cross-validation JSON.")
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run validation-based hyperparameter tuning before full cross-validation.",
    )
    parser.add_argument(
        "--tune-learning-rates",
        type=_parse_float_list,
        default=None,
        help="Comma-separated learning rates for --tune.",
    )
    parser.add_argument(
        "--tune-batch-sizes",
        type=_parse_int_list,
        default=None,
        help="Comma-separated batch sizes for --tune.",
    )
    parser.add_argument(
        "--tune-epochs",
        type=_parse_int_list,
        default=None,
        help="Comma-separated epoch budgets for --tune.",
    )
    parser.add_argument("--tune-fold", type=int, default=10)
    args = parser.parse_args()

    if args.learning_rate is None:
        args.learning_rate = 1e-3 if args.model == "lstm" else 5e-5
    if args.weight_decay is None:
        args.weight_decay = 0.0 if args.model == "lstm" else 0.01
    if args.batch_size is None:
        args.batch_size = 64 if args.model == "lstm" else 8
    if args.epochs is None:
        args.epochs = 30 if args.model == "lstm" else 10
    if args.checkpoint_dir is None:
        args.checkpoint_dir = (
            project_root / "checkpoints" / f"{args.model}_{args.loss}_cv"
        )
    if args.tune_learning_rates is None:
        args.tune_learning_rates = (
            [1e-3, 3e-4] if args.model == "lstm" else [5e-5, 1e-5]
        )
    if args.tune_batch_sizes is None:
        args.tune_batch_sizes = [64, 32] if args.model == "lstm" else [8, 4]
    if args.tune_epochs is None:
        args.tune_epochs = [20, 30] if args.model == "lstm" else [5, 10]

    if args.epochs <= 0 or args.patience <= 0 or args.batch_size <= 0:
        parser.error("epochs, patience, and batch size must be positive.")
    if args.learning_rate <= 0 or args.hidden_size <= 0 or args.num_layers <= 0:
        parser.error("learning rate, hidden size, and layer count must be positive.")
    if args.weight_decay < 0:
        parser.error("weight decay must be non-negative.")
    if args.num_workers < 0 or not 0.0 <= args.dropout < 1.0:
        parser.error("num-workers must be non-negative and dropout must be in [0, 1).")
    if not args.folds or len(set(args.folds)) != len(args.folds):
        parser.error("folds must be a non-empty list without duplicates.")
    if any(fold not in range(1, 11) for fold in args.folds):
        parser.error("fold numbers must be between 1 and 10.")
    if args.tune_fold not in range(1, 11):
        parser.error("tune-fold must be between 1 and 10.")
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
    tuning_summary = None
    if args.tune:
        tuning_summary = tune_hyperparameters(
            model_name=args.model,
            loss_name=args.loss,
            data_root=args.data_root,
            learning_rates=args.tune_learning_rates,
            batch_sizes=args.tune_batch_sizes,
            epoch_grid=args.tune_epochs,
            patience=args.patience,
            weight_decay=args.weight_decay,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            pretrained_name=args.pretrained_name,
            freeze_encoder=args.freeze_encoder,
            num_workers=args.num_workers,
            seed=args.seed,
            device=device,
            feature_cache=feature_cache,
            tune_fold=args.tune_fold,
        )
        best = tuning_summary["best"]
        assert isinstance(best, dict)
        args.learning_rate = float(best["learning_rate"])
        args.batch_size = int(best["batch_size"])
        args.epochs = int(best["epochs"])
        print(f"selected hyperparameters: {json.dumps(best)}")

    fold_results: List[FoldResult] = []
    for fold in args.folds:
        result = train_fold(
            fold,
            model_name=args.model,
            loss_name=args.loss,
            data_root=args.data_root,
            batch_size=args.batch_size,
            epochs=args.epochs,
            patience=args.patience,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            hidden_size=args.hidden_size,
            num_layers=args.num_layers,
            dropout=args.dropout,
            pretrained_name=args.pretrained_name,
            freeze_encoder=args.freeze_encoder,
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
        "model": args.model,
        "loss": args.loss,
        "hyperparameters": {
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "patience": args.patience,
            "weight_decay": args.weight_decay,
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "pretrained_name": args.pretrained_name,
            "freeze_encoder": args.freeze_encoder,
        },
        "tuning": tuning_summary,
        "folds": fold_results,
        "mean_accuracy": sum(float(result["accuracy"]) for result in fold_results)
        / len(fold_results),
        "mean_macro_f1": sum(float(result["macro_f1"]) for result in fold_results)
        / len(fold_results),
        "mean_epoch_seconds": sum(float(result["mean_epoch_seconds"]) for result in fold_results)
        / len(fold_results),
    }
    print(json.dumps(summary, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
