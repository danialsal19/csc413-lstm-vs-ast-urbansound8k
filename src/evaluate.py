"""Unified evaluation harness for LSTM vs AST on UrbanSound8K."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from src.data import (
    CLASS_NAMES,
    SAFETY_CRITICAL_CLASSES,
    FeatureConfig,
    UrbanSound8KDataset,
    feature_config_for,
)
from src.losses import (
    PRECISION_CLIFFS,
    compare_gradient_accuracy,
    logit_margins,
)
from src.metrics import (
    count_all_parameters,
    count_trainable_parameters,
    flatten_confusion,
    mean_std,
    metrics_from_confusion,
)
from src.models import ASTClassifier, LSTMClassifier


def _device_from_arg(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def _load_checkpoint(path: Path, map_location: torch.device) -> Dict[str, object]:
    checkpoint = torch.load(path, map_location=map_location)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint is missing model_state_dict: {path}")
    return checkpoint


def _build_model_from_checkpoint(checkpoint: Dict[str, object], device: torch.device) -> nn.Module:
    model_name = str(checkpoint.get("model_name", "lstm"))
    config = checkpoint.get("model_config", {})
    if not isinstance(config, dict):
        raise ValueError("Checkpoint model_config must be a dictionary.")

    if model_name == "lstm":
        model: nn.Module = LSTMClassifier(
            input_size=int(config.get("input_size", 64)),
            hidden_size=int(config.get("hidden_size", 128)),
            num_layers=int(config.get("num_layers", 2)),
            num_classes=int(config.get("num_classes", 10)),
            dropout=float(config.get("dropout", 0.3)),
        )
    elif model_name == "ast":
        model = ASTClassifier(
            num_classes=int(config.get("num_classes", 10)),
            pretrained_name=str(
                config.get("pretrained_name", "MIT/ast-finetuned-audioset-10-10-0.4593")
            ),
            freeze_encoder=bool(config.get("freeze_encoder", False)),
        )
    else:
        raise ValueError(f"Unsupported model_name in checkpoint: {model_name}")

    state_dict = checkpoint["model_state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint model_state_dict must be a dictionary.")
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def _feature_config_from_checkpoint(checkpoint: Dict[str, object], model_name: str) -> FeatureConfig:
    raw = checkpoint.get("feature_config")
    if isinstance(raw, dict):
        return FeatureConfig(**raw)
    return feature_config_for("ast" if model_name == "ast" else "lstm")


def _normalization_from_checkpoint(
    checkpoint: Dict[str, object],
) -> Optional[Tuple[Tensor, Tensor]]:
    raw = checkpoint.get("normalization")
    if not isinstance(raw, dict):
        return None
    mean = raw.get("mean")
    std = raw.get("standard_deviation")
    if mean is None or std is None:
        return None
    return mean, std


def _make_loader(
    dataset: UrbanSound8KDataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    collect_examples: bool = False,
) -> Dict[str, object]:
    model.eval()
    confusion = torch.zeros((10, 10), dtype=torch.int64)
    margin_values: List[float] = []
    high_confidence = 0
    total = 0
    latency_ms: List[float] = []
    successes: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []

    for batch in loader:
        if len(batch) == 3:
            features, labels, metadata_batch = batch
        else:
            features, labels = batch
            metadata_batch = None

        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        logits = model(features)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000.0
        latency_ms.extend([elapsed / max(labels.shape[0], 1)] * labels.shape[0])

        predictions = logits.argmax(dim=1)
        encoded = labels * 10 + predictions
        confusion += torch.bincount(encoded.cpu(), minlength=100).reshape(10, 10)

        margins = logit_margins(logits, labels)
        probabilities = torch.softmax(logits, dim=-1)
        confidence = probabilities.max(dim=-1).values
        margin_values.extend(margins.detach().cpu().tolist())
        high_confidence += int((confidence >= 0.99).sum().item())
        total += labels.shape[0]

        if collect_examples:
            for index in range(labels.shape[0]):
                true_label = int(labels[index].item())
                pred_label = int(predictions[index].item())
                record = {
                    "true_label": true_label,
                    "true_class": CLASS_NAMES[true_label],
                    "predicted_label": pred_label,
                    "predicted_class": CLASS_NAMES[pred_label],
                    "confidence": float(confidence[index].item()),
                    "logit_margin": float(margins[index].item()),
                    "logits": logits[index].detach().cpu().tolist(),
                    "probabilities": probabilities[index].detach().cpu().tolist(),
                }
                if metadata_batch is not None:
                    # DataLoader default collation turns dict metadata into dict-of-lists.
                    record["metadata"] = {
                        key: (
                            value[index]
                            if isinstance(value, list)
                            else (
                                value[index].item()
                                if torch.is_tensor(value) and value.ndim > 0
                                else value
                            )
                        )
                        for key, value in metadata_batch.items()
                    }
                if true_label == pred_label:
                    successes.append(record)
                else:
                    failures.append(record)

    metrics = metrics_from_confusion(confusion)
    metrics.update(
        {
            "mean_logit_margin": float(sum(margin_values) / max(len(margin_values), 1)),
            "max_logit_margin": float(max(margin_values) if margin_values else 0.0),
            "fraction_above_fp32_cliff": float(
                sum(value > PRECISION_CLIFFS["fp32"] for value in margin_values)
                / max(len(margin_values), 1)
            ),
            "high_confidence_fraction": high_confidence / max(total, 1),
            "inference_latency_ms": mean_std(latency_ms) if latency_ms else mean_std([0.0]),
            "num_examples": total,
        }
    )
    if collect_examples:
        metrics["example_pool"] = {"successes": successes, "failures": failures}
    return metrics


def select_report_examples(
    example_pool: Dict[str, List[Dict[str, object]]],
) -> Dict[str, object]:
    """Pick one confident success and one informative failure for the report."""
    successes = sorted(
        example_pool.get("successes", []),
        key=lambda row: float(row["confidence"]),
        reverse=True,
    )
    failures = sorted(
        example_pool.get("failures", []),
        key=lambda row: float(row["confidence"]),
        reverse=True,
    )

    def _prefer_safety(rows: List[Dict[str, object]]) -> Optional[Dict[str, object]]:
        for row in rows:
            if row["true_class"] in SAFETY_CRITICAL_CLASSES:
                return row
        return rows[0] if rows else None

    return {
        "successful_prediction": _prefer_safety(successes),
        "unsuccessful_prediction": _prefer_safety(failures),
    }


def measure_gradient_stability(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int = 4,
) -> Dict[str, float]:
    model.eval()
    aggregates: Dict[str, List[float]] = {}
    for batch_index, batch in enumerate(loader):
        if batch_index >= max_batches:
            break
        features, labels = batch[0], batch[1]
        features = features.to(device)
        labels = labels.to(device)
        with torch.no_grad():
            logits = model(features)
        comparison = compare_gradient_accuracy(logits, labels)
        for key, value in comparison.items():
            aggregates.setdefault(key, []).append(float(value))
    return {key: float(sum(values) / len(values)) for key, values in aggregates.items()}


def evaluate_checkpoint(
    checkpoint_path: Path,
    *,
    data_root: Path,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    feature_cache: Optional[Dict[str, Tensor]] = None,
) -> Dict[str, object]:
    checkpoint = _load_checkpoint(checkpoint_path, map_location=device)
    model_name = str(checkpoint.get("model_name", "lstm"))
    loss_name = str(checkpoint.get("loss_name", "standard"))
    split = checkpoint.get("split", {})
    if not isinstance(split, dict) or "test_fold" not in split:
        raise ValueError(f"Checkpoint is missing split.test_fold: {checkpoint_path}")
    test_fold = int(split["test_fold"])

    feature_config = _feature_config_from_checkpoint(checkpoint, model_name)
    normalization = _normalization_from_checkpoint(checkpoint)
    dataset = UrbanSound8KDataset(
        data_root,
        folds=(test_fold,),
        feature_config=feature_config,
        normalization=normalization,
        feature_cache=feature_cache,
        return_metadata=True,
    )
    loader = _make_loader(dataset, batch_size, num_workers, device)
    model = _build_model_from_checkpoint(checkpoint, device)

    metrics = evaluate_loader(model, loader, device, collect_examples=True)
    example_pool = metrics.pop("example_pool")  # type: ignore[arg-type]
    report_examples = select_report_examples(example_pool)  # type: ignore[arg-type]
    gradient_stability = measure_gradient_stability(model, loader, device)

    history = checkpoint.get("history", [])
    return {
        "checkpoint_path": str(checkpoint_path),
        "model_name": model_name,
        "loss_name": loss_name,
        "test_fold": test_fold,
        "trainable_parameters": count_trainable_parameters(model),
        "total_parameters": count_all_parameters(model),
        "checkpoint_trainable_parameters": checkpoint.get("trainable_parameters"),
        "best_epoch": checkpoint.get("best_epoch"),
        "history": history,
        "metrics": metrics,
        "gradient_stability": gradient_stability,
        "report_examples": report_examples,
        "feature_config": asdict(feature_config),
    }


def aggregate_run(fold_reports: Sequence[Dict[str, object]]) -> Dict[str, object]:
    if not fold_reports:
        raise ValueError("No fold reports to aggregate.")
    accuracies = [float(report["metrics"]["accuracy"]) for report in fold_reports]  # type: ignore[index]
    macro_f1s = [float(report["metrics"]["macro_f1"]) for report in fold_reports]  # type: ignore[index]
    latencies = [
        float(report["metrics"]["inference_latency_ms"]["mean"])  # type: ignore[index]
        for report in fold_reports
    ]
    epoch_times = []
    for report in fold_reports:
        history = report.get("history", [])
        if isinstance(history, list) and history:
            epoch_times.append(
                sum(float(row["epoch_seconds"]) for row in history) / len(history)
            )

    confusion = flatten_confusion(
        [report["metrics"]["confusion_matrix"] for report in fold_reports]  # type: ignore[index]
    )
    pooled_metrics = metrics_from_confusion(torch.tensor(confusion, dtype=torch.int64))

    # Prefer fold-1 examples when available for stable report artifacts.
    preferred = next(
        (report for report in fold_reports if int(report["test_fold"]) == 1),
        fold_reports[0],
    )
    return {
        "num_folds": len(fold_reports),
        "mean_accuracy": mean_std(accuracies),
        "mean_macro_f1": mean_std(macro_f1s),
        "mean_inference_latency_ms": mean_std(latencies),
        "mean_epoch_seconds": mean_std(epoch_times) if epoch_times else None,
        "trainable_parameters": preferred["trainable_parameters"],
        "total_parameters": preferred["total_parameters"],
        "pooled_metrics": pooled_metrics,
        "safety_critical": pooled_metrics["safety_critical"],
        "report_examples": preferred["report_examples"],
        "gradient_stability": preferred["gradient_stability"],
        "folds": fold_reports,
    }


def discover_checkpoints(checkpoint_dir: Path) -> List[Path]:
    paths = sorted(checkpoint_dir.glob("fold_*.pt"))
    if not paths:
        raise FileNotFoundError(f"No fold_*.pt checkpoints found in {checkpoint_dir}")
    return paths


def _parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Benchmark LSTM/AST checkpoints on UrbanSound8K folds."
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help=(
            "One or more run specs as name=checkpoint_dir "
            "(e.g. lstm_standard=checkpoints/lstm_standard_cv)."
        ),
    )
    parser.add_argument("--data-root", type=Path, default=project_root / "data" / "raw")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cache-features", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "results" / "evaluation",
        help="Directory for JSON summaries, curves, and qualitative examples.",
    )
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("batch-size must be positive.")
    if args.num_workers < 0:
        parser.error("num-workers must be non-negative.")
    return args


def _parse_run_specs(raw_specs: Sequence[str]) -> List[Tuple[str, Path]]:
    runs: List[Tuple[str, Path]] = []
    for spec in raw_specs:
        if "=" not in spec:
            raise ValueError(
                f"Invalid run spec '{spec}'. Expected name=checkpoint_dir."
            )
        name, path_text = spec.split("=", 1)
        name = name.strip()
        path = Path(path_text.strip())
        if not name:
            raise ValueError(f"Run name missing in spec '{spec}'.")
        runs.append((name, path))
    return runs


def _save_loss_curves(history: object, destination: Path) -> None:
    if not isinstance(history, list) or not history:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    val_loss = [float(row["val_loss"]) for row in history]
    margins = [float(row.get("train_mean_logit_margin", 0.0)) for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, train_loss, label="train")
    axes[0].plot(epochs, val_loss, label="validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training / validation loss")
    axes[0].legend()

    axes[1].plot(epochs, margins, label="train margin")
    axes[1].axhline(PRECISION_CLIFFS["fp32"], linestyle="--", label="fp32 cliff")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean logit margin")
    axes[1].set_title("Softmax-collapse diagnostics")
    axes[1].legend()
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    device = _device_from_arg(args.device)
    feature_cache: Optional[Dict[str, Tensor]] = {} if args.cache_features else None
    args.output_dir.mkdir(parents=True, exist_ok=True)

    comparison: Dict[str, object] = {"runs": {}}
    for run_name, checkpoint_dir in _parse_run_specs(args.runs):
        fold_paths = discover_checkpoints(checkpoint_dir)
        fold_reports = [
            evaluate_checkpoint(
                path,
                data_root=args.data_root,
                device=device,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                feature_cache=feature_cache,
            )
            for path in fold_paths
        ]
        summary = aggregate_run(fold_reports)
        comparison["runs"][run_name] = summary

        run_dir = args.output_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        (run_dir / "report_examples.json").write_text(
            json.dumps(summary["report_examples"], indent=2) + "\n",
            encoding="utf-8",
        )
        preferred_history = next(
            (
                report["history"]
                for report in fold_reports
                if int(report["test_fold"]) == 1
            ),
            fold_reports[0]["history"],
        )
        _save_loss_curves(preferred_history, run_dir / "loss_curves.png")
        print(
            f"{run_name}: accuracy={summary['mean_accuracy']['mean']:.4f} "
            f"macro_f1={summary['mean_macro_f1']['mean']:.4f} "
            f"params={summary['trainable_parameters']} "
            f"latency_ms={summary['mean_inference_latency_ms']['mean']:.3f}"
        )

    comparison_path = args.output_dir / "comparison.json"
    comparison_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {comparison_path}")


if __name__ == "__main__":
    main()
