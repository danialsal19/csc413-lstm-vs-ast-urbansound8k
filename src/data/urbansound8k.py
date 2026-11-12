import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
import torchaudio
from torch import Tensor
from torch.utils.data import Dataset


NUM_FOLDS = 10
NUM_CLASSES = 10


def get_recording_ids_by_fold(data_root: Path) -> Dict[int, Set[str]]:
    metadata_path = Path(data_root) / "UrbanSound8K.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"UrbanSound8K metadata not found: {metadata_path}")

    recording_ids = {fold: set() for fold in range(1, NUM_FOLDS + 1)}
    with metadata_path.open(newline="", encoding="utf-8") as metadata_file:
        reader = csv.DictReader(metadata_file)
        required_columns = {"fold", "fsID"}
        missing_columns = required_columns.difference(reader.fieldnames or [])
        if missing_columns:
            raise ValueError(
                f"Metadata is missing required columns: {', '.join(sorted(missing_columns))}"
            )
        for row in reader:
            fold = int(row["fold"])
            recording_id = row["fsID"]
            if fold not in recording_ids or not recording_id:
                raise ValueError(f"Invalid fold or recording ID in metadata: {row}")
            recording_ids[fold].add(recording_id)
    return recording_ids


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 22_050
    duration_seconds: float = 4.0
    n_mels: int = 64
    n_fft: int = 1_024
    hop_length: int = 256
    top_db: float = 80.0


class UrbanSound8KDataset(Dataset[Tuple[Tensor, Tensor]]):
    """UrbanSound8K clips represented as fixed-length log-mel frame sequences."""

    def __init__(
        self,
        data_root: Path,
        folds: Optional[Sequence[int]] = None,
        *,
        feature_config: FeatureConfig = FeatureConfig(),
        normalization: Optional[Tuple[Tensor, Tensor]] = None,
        augment: bool = False,
        time_mask_width: int = 24,
        frequency_mask_width: int = 8,
        num_time_masks: int = 2,
        num_frequency_masks: int = 2,
        exclude_recording_ids: Optional[Sequence[str]] = None,
        feature_cache: Optional[Dict[str, Tensor]] = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.feature_config = feature_config
        self.normalization = normalization
        self.augment = augment
        self.time_mask_width = time_mask_width
        self.frequency_mask_width = frequency_mask_width
        self.num_time_masks = num_time_masks
        self.num_frequency_masks = num_frequency_masks
        excluded_recording_ids = set(exclude_recording_ids or ())
        self.feature_cache = feature_cache

        if feature_config.sample_rate <= 0 or feature_config.duration_seconds <= 0:
            raise ValueError("Sample rate and clip duration must be positive.")
        if min(time_mask_width, frequency_mask_width, num_time_masks, num_frequency_masks) < 0:
            raise ValueError("SpecAugment mask widths and counts cannot be negative.")
        if (
            feature_config.n_mels <= 0
            or feature_config.n_fft <= 0
            or feature_config.hop_length <= 0
        ):
            raise ValueError("Mel feature dimensions must be positive.")

        selected_folds = set(folds) if folds is not None else set(range(1, NUM_FOLDS + 1))
        invalid_folds = selected_folds.difference(range(1, NUM_FOLDS + 1))
        if invalid_folds:
            raise ValueError(
                f"Fold numbers must be between 1 and {NUM_FOLDS}: {sorted(invalid_folds)}"
            )

        metadata_path = self.data_root / "UrbanSound8K.csv"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"UrbanSound8K metadata not found: {metadata_path}")

        self.rows: List[Tuple[Path, int, str]] = []
        seen_files = set()
        with metadata_path.open(newline="", encoding="utf-8") as metadata_file:
            reader = csv.DictReader(metadata_file)
            required_columns = {"slice_file_name", "fold", "classID", "fsID"}
            missing_columns = required_columns.difference(reader.fieldnames or [])
            if missing_columns:
                raise ValueError(
                    f"Metadata is missing required columns: {', '.join(sorted(missing_columns))}"
                )
            for row in reader:
                fold = int(row["fold"])
                label = int(row["classID"])
                filename = row["slice_file_name"]
                recording_id = row["fsID"]
                if fold not in range(1, NUM_FOLDS + 1):
                    raise ValueError(f"Invalid fold {fold} for {filename}.")
                if label not in range(NUM_CLASSES):
                    raise ValueError(f"Invalid class ID {label} for {filename}.")
                if not recording_id:
                    raise ValueError(f"Missing recording ID for {filename}.")
                if Path(filename).name != filename:
                    raise ValueError(f"Invalid audio filename in metadata: {filename}")
                if filename in seen_files:
                    raise ValueError(f"Duplicate audio filename in metadata: {filename}")
                seen_files.add(filename)
                if fold in selected_folds and recording_id not in excluded_recording_ids:
                    audio_path = self.data_root / f"fold{fold}" / filename
                    if not audio_path.is_file():
                        raise FileNotFoundError(
                            f"Audio file listed in metadata is missing: {audio_path}"
                        )
                    self.rows.append((audio_path, label, recording_id))

        if not self.rows:
            raise ValueError(
                f"No UrbanSound8K clips found for folds {sorted(selected_folds)} "
                "after recording-ID exclusions."
            )

        self._mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=feature_config.sample_rate,
            n_fft=feature_config.n_fft,
            win_length=feature_config.n_fft,
            hop_length=feature_config.hop_length,
            n_mels=feature_config.n_mels,
            power=2.0,
        )
        self._amplitude_to_db = torchaudio.transforms.AmplitudeToDB(
            stype="power",
            top_db=feature_config.top_db,
        )
        self._resamplers = {}

    def __len__(self) -> int:
        return len(self.rows)

    def _extract_features(self, audio_path: Path) -> Tensor:
        cache_key = str(audio_path)
        if self.feature_cache is not None and cache_key in self.feature_cache:
            return self.feature_cache[cache_key]

        waveform, sample_rate = torchaudio.load(audio_path)
        if waveform.numel() == 0:
            raise ValueError(f"Audio file is empty: {audio_path}")
        waveform = waveform.mean(dim=0, keepdim=True)

        target_rate = self.feature_config.sample_rate
        if sample_rate != target_rate:
            if sample_rate not in self._resamplers:
                self._resamplers[sample_rate] = torchaudio.transforms.Resample(
                    orig_freq=sample_rate,
                    new_freq=target_rate,
                )
            waveform = self._resamplers[sample_rate](waveform)

        target_samples = round(target_rate * self.feature_config.duration_seconds)
        if waveform.shape[1] < target_samples:
            waveform = torch.nn.functional.pad(waveform, (0, target_samples - waveform.shape[1]))
        else:
            waveform = waveform[:, :target_samples]

        features = self._amplitude_to_db(self._mel_spectrogram(waveform))
        features = features.squeeze(0).transpose(0, 1).contiguous()
        if self.feature_cache is not None:
            self.feature_cache[cache_key] = features
        return features

    @staticmethod
    def _mask(features: Tensor, axis: int, max_width: int) -> None:
        dimension_size = features.shape[axis]
        if max_width == 0 or dimension_size == 0:
            return
        width = int(torch.randint(0, min(max_width, dimension_size) + 1, ()).item())
        if width == 0:
            return
        start = int(torch.randint(0, dimension_size - width + 1, ()).item())
        if axis == 0:
            features[start : start + width, :] = 0
        else:
            features[:, start : start + width] = 0

    def __getitem__(self, index: int) -> Tuple[Tensor, Tensor]:
        audio_path, label, _ = self.rows[index]
        features = self._extract_features(audio_path)
        if self.normalization is not None:
            mean, standard_deviation = self.normalization
            features = (features - mean) / standard_deviation.clamp_min(1e-6)
        else:
            features = features.clone()

        if self.augment:
            for _ in range(self.num_time_masks):
                self._mask(features, axis=0, max_width=self.time_mask_width)
            for _ in range(self.num_frequency_masks):
                self._mask(features, axis=1, max_width=self.frequency_mask_width)

        return features, torch.tensor(label, dtype=torch.long)


def get_fold_split(test_fold: int) -> Tuple[Tuple[int, ...], int]:
    """Return training folds and a validation fold without using the test fold."""
    if test_fold not in range(1, NUM_FOLDS + 1):
        raise ValueError(f"Test fold must be between 1 and {NUM_FOLDS}.")
    validation_fold = test_fold % NUM_FOLDS + 1
    training_folds = tuple(
        fold for fold in range(1, NUM_FOLDS + 1) if fold not in (test_fold, validation_fold)
    )
    return training_folds, validation_fold


def fit_feature_normalization(dataset: UrbanSound8KDataset) -> Tuple[Tensor, Tensor]:
    """Estimate per-mel-bin statistics from the supplied training-fold dataset only."""
    feature_sum = torch.zeros(dataset.feature_config.n_mels, dtype=torch.float64)
    squared_sum = torch.zeros_like(feature_sum)
    frame_count = 0

    for audio_path, _, _ in dataset.rows:
        features = dataset._extract_features(audio_path).to(dtype=torch.float64)
        feature_sum += features.sum(dim=0)
        squared_sum += features.square().sum(dim=0)
        frame_count += features.shape[0]

    if frame_count == 0:
        raise ValueError("Cannot fit feature normalization on an empty dataset.")

    mean = feature_sum / frame_count
    variance = (squared_sum / frame_count - mean.square()).clamp_min(1e-12)
    return (
        mean.to(dtype=torch.float32).unsqueeze(0),
        variance.sqrt().to(dtype=torch.float32).unsqueeze(0),
    )
