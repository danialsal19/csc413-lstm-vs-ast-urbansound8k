import torch
from torch import Tensor, nn


class LSTMClassifier(nn.Module):
    """Lightweight bidirectional LSTM for frame-wise audio features."""

    def __init__(
        self,
        input_size: int = 64,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 10,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if min(input_size, hidden_size, num_layers, num_classes) <= 0:
            raise ValueError("Model dimensions and layer count must be positive.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("Dropout must be in the range [0, 1).")

        self.input_size = input_size
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 3:
            raise ValueError("Expected input with shape (batch, time, features).")
        if features.shape[-1] != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} feature bins, received {features.shape[-1]}."
            )
        sequence_output, _ = self.lstm(features)
        pooled_output = sequence_output.mean(dim=1)
        return self.classifier(self.dropout(pooled_output))
