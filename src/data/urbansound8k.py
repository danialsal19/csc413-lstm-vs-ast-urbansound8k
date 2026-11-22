import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

import torch
import torchaudio
from torch import Tensor
from torch.utils.data import Dataset


NUM_FOLDS = 10
NUM_CLASSES = 10
CLASS_NAMES: Tuple[str, ...] = (
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music",
)
SAFETY_CRITICAL_CLASSES: Tuple[str, ...] = ("gun_shot", "siren")
Representation = Literal["lstm", "ast"]


def resolve_urbansound8k_paths(data_root: Path) -> Tuple[Path, Path]:
    """Locate metadata CSV and fold audio directories under common layouts."""
    root = Path(data_root)
    metadata_candidates = (
        root / "UrbanSound8K.csv",
        root / "metadata" / "UrbanSound8K.csv",
        root / "UrbanSound8K" / "metadata" / "UrbanSound8K.csv",
        root / "UrbanSound8K" / "UrbanSound8K" / "metadata" / "UrbanSound8K.csv",
        root / "UrbanSound8K" / "UrbanSound8K.csv",
    )
    audio_candidates = (
        root,
        root / "audio",
        root / "UrbanSound8K" / "audio",
        root / "UrbanSound8K" / "UrbanSound8K" / "audio",
    )

    metadata_path = next((path for path in metadata_candidates if path.is_file()), None)
    audio_root = next((path for path in audio_candidates if (path / "fold1").is_dir()), None)
    if metadata_path is None:
        raise FileNotFoundError(
            f"UrbanSound8K metadata not found under {root}. "
            "Expected UrbanSound8K.csv next to fold directories or under metadata/."
        )
    if audio_root is None:
        raise FileNotFoundError(
            f"UrbanSound8K fold directories not found under {root}. "
            "Expected fold1..fold10 next to the CSV or under an audio/ directory."
        )
    return metadata_path, audio_root


def get_recording_ids_by_fold(data_root: Path) -> Dict[int, Set[str]]:
    metadata_path, _ = resolve_urbansound8k_paths(data_root)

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
    f_min: float = 0.0
    f_max: Optional[float] = None
    max_frames: Optional[int] = None
    use_kaldi_fbank: bool = False
    # AudioSet statistics used by the official AST feature extractor.
    dataset_mean: Optional[float] = None
    dataset_std: Optional[float] = None


def lstm_feature_config() -> FeatureConfig:
    return FeatureConfig()


def ast_feature_config() -> FeatureConfig:
    """Log-mel settings compatible with Gong et al. / Hugging Face AST."""
    return FeatureConfig(
        sample_rate=16_000,
        duration_seconds=4.0,
        n_mels=128,
        n_fft=400,
        hop_length=160,
        top_db=80.0,
        f_min=20.0,
        f_max=8_000.0,
        max_frames=1_024,
        use_kaldi_fbank=True,
        dataset_mean=-4.2677393,
        dataset_std=4.5689974,
    )


def feature_config_for(representation: Representation) -> FeatureConfig:
    if representation == "lstm":
        return lstm_feature_config()
    if representation == "ast":
        return ast_feature_config()
    raise ValueError(f"Unknown representation '{representation}'.")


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
        return_metadata: bool = False,
    ) -> None:
        self.data_root = Path(data_root)
        self.metadata_path, self.audio_root = resolve_urbansound8k_paths(self.data_root)
        self.feature_config = feature_config
        self.normalization = normalization
        self.augment = augment
        self.time_mask_width = time_mask_width
        self.frequency_mask_width = frequency_mask_width
        self.num_time_masks = num_time_masks
        self.num_frequency_masks = num_frequency_masks
        self.return_metadata = return_metadata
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
        if feature_config.max_frames is not None and feature_config.max_frames <= 0:
            raise ValueError("max_frames must be positive when provided.")

        selected_folds = set(folds) if folds is not None else set(range(1, NUM_FOLDS + 1))
        invalid_folds = selected_folds.difference(range(1, NUM_FOLDS + 1))
        if invalid_folds:
            raise ValueError(
                f"Fold numbers must be between 1 and {NUM_FOLDS}: {sorted(invalid_folds)}"
            )

        self.rows: List[Tuple[Path, int, str, int, str]] = []
        seen_files = set()
        with self.metadata_path.open(newline="", encoding="utf-8") as metadata_file:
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
                class_name = row.get("class", CLASS_NAMES[label] if label < NUM_CLASSES else "")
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
                    audio_path = self.audio_root / f"fold{fold}" / filename
                    if not audio_path.is_file():
                        raise FileNotFoundError(
                            f"Audio file listed in metadata is missing: {audio_path}"
                        )
                    self.rows.append((audio_path, label, recording_id, fold, class_name))

        if not self.rows:
            raise ValueError(
                f"No UrbanSound8K clips found for folds {sorted(selected_folds)} "
                "after recording-ID exclusions."
            )

        self._mel_spectrogram = None
        self._amplitude_to_db = None
        if not feature_config.use_kaldi_fbank:
            self._mel_spectrogram = torchaudio.transforms.MelSpectrogram(
                sample_rate=feature_config.sample_rate,
                n_fft=feature_config.n_fft,
                win_length=feature_config.n_fft,
                hop_length=feature_config.hop_length,
                n_mels=feature_config.n_mels,
                f_min=feature_config.f_min,
                f_max=feature_config.f_max,
                power=2.0,
            )
            self._amplitude_to_db = torchaudio.transforms.AmplitudeToDB(
                stype="power",
                top_db=feature_config.top_db,
            )
        self._resamplers: Dict[int, torchaudio.transforms.Resample] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def metadata_at(self, index: int) -> Dict[str, object]:
        audio_path, label, recording_id, fold, class_name = self.rows[index]
        return {
            "index": index,
            "path": str(audio_path),
            "filename": audio_path.name,
            "label": label,
            "class_name": class_name,
            "recording_id": recording_id,
            "fold": fold,
        }

    @staticmethod
    def _load_waveform(audio_path: Path) -> Tuple[Tensor, int]:
        """Load mono-ready waveforms without requiring TorchCodec."""
        try:
            waveform, sample_rate = torchaudio.load(str(audio_path))
        except Exception:
            import soundfile as sound_file

            audio, sample_rate = sound_file.read(str(audio_path), always_2d=True)
            waveform = torch.from_numpy(audio.T).to(dtype=torch.float32)
        if waveform.numel() == 0:
            raise ValueError(f"Audio file is empty: {audio_path}")
        return waveform, int(sample_rate)

    def _extract_features(self, audio_path: Path) -> Tensor:
        cache_key = (
            f"{audio_path}|sr={self.feature_config.sample_rate}|"
            f"mels={self.feature_config.n_mels}|hop={self.feature_config.hop_length}|"
            f"fft={self.feature_config.n_fft}|max_frames={self.feature_config.max_frames}|"
            f"kaldi={self.feature_config.use_kaldi_fbank}"
        )
        if self.feature_cache is not None and cache_key in self.feature_cache:
            return self.feature_cache[cache_key]

        waveform, sample_rate = self._load_waveform(audio_path)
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

        if self.feature_config.use_kaldi_fbank:
            # Matches the Gong et al. AST / Hugging Face preprocessing recipe.
            frame_shift_ms = 1_000.0 * self.feature_config.hop_length / target_rate
            features = torchaudio.compliance.kaldi.fbank(
                waveform,
                htk_compat=True,
                sample_frequency=target_rate,
                use_energy=False,
                window_type="hanning",
                num_mel_bins=self.feature_config.n_mels,
                dither=0.0,
                frame_shift=frame_shift_ms,
            )
        else:
            assert self._mel_spectrogram is not None and self._amplitude_to_db is not None
            features = self._amplitude_to_db(self._mel_spectrogram(waveform))
            features = features.squeeze(0).transpose(0, 1).contiguous()
        if self.feature_config.max_frames is not None:
            max_frames = self.feature_config.max_frames
            if features.shape[0] < max_frames:
                features = torch.nn.functional.pad(
                    features, (0, 0, 0, max_frames - features.shape[0])
                )
            else:
                features = features[:max_frames]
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

    def __getitem__(self, index: int):
        audio_path, label, _, _, _ = self.rows[index]
        features = self._extract_features(audio_path)
        if self.normalization is not None:
            mean, standard_deviation = self.normalization
            features = (features - mean) / standard_deviation.clamp_min(1e-6)
        elif (
            self.feature_config.dataset_mean is not None
            and self.feature_config.dataset_std is not None
        ):
            features = (
                (features - self.feature_config.dataset_mean)
                / max(self.feature_config.dataset_std, 1e-6)
            )
        else:
            features = features.clone()

        if self.augment:
            for _ in range(self.num_time_masks):
                self._mask(features, axis=0, max_width=self.time_mask_width)
            for _ in range(self.num_frequency_masks):
                self._mask(features, axis=1, max_width=self.frequency_mask_width)

        label_tensor = torch.tensor(label, dtype=torch.long)
        if self.return_metadata:
            return features, label_tensor, self.metadata_at(index)
        return features, label_tensor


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
    if (
        dataset.feature_config.dataset_mean is not None
        and dataset.feature_config.dataset_std is not None
    ):
        mean = torch.tensor(
            [[dataset.feature_config.dataset_mean] * dataset.feature_config.n_mels],
            dtype=torch.float32,
        )
        standard_deviation = torch.tensor(
            [[dataset.feature_config.dataset_std] * dataset.feature_config.n_mels],
            dtype=torch.float32,
        )
        return mean, standard_deviation

    feature_sum = torch.zeros(dataset.feature_config.n_mels, dtype=torch.float64)
    squared_sum = torch.zeros_like(feature_sum)
    frame_count = 0

    for audio_path, _, _, _, _ in dataset.rows:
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
