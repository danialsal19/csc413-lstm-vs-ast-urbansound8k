"""Pretrained Audio Spectrogram Transformer fine-tuned for UrbanSound8K."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn


DEFAULT_AST_CHECKPOINT = "MIT/ast-finetuned-audioset-10-10-0.4593"


class ASTClassifier(nn.Module):
    """Gong et al. AST with a replaced 10-way UrbanSound8K classification head.

    Expects log-mel spectrograms shaped ``(batch, time, mel_bins)`` that match
    the pretrained AudioSet feature statistics (typically 1024 x 128).
    """

    def __init__(
        self,
        num_classes: int = 10,
        *,
        pretrained_name: str = DEFAULT_AST_CHECKPOINT,
        freeze_encoder: bool = False,
        attention_dropout: Optional[float] = None,
        hidden_dropout: Optional[float] = None,
    ) -> None:
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive.")

        try:
            from transformers import ASTConfig, ASTForAudioClassification
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise ImportError(
                "The AST model requires the `transformers` package. "
                "Install project requirements and retry."
            ) from exc

        config = ASTConfig.from_pretrained(pretrained_name)
        if attention_dropout is not None:
            config.attention_probs_dropout_prob = attention_dropout
        if hidden_dropout is not None:
            config.hidden_dropout_prob = hidden_dropout
        config.num_labels = num_classes

        self.model = ASTForAudioClassification.from_pretrained(
            pretrained_name,
            config=config,
            ignore_mismatched_sizes=True,
        )
        self.num_classes = num_classes
        self.pretrained_name = pretrained_name

        if freeze_encoder:
            for name, parameter in self.model.named_parameters():
                if not name.startswith("classifier"):
                    parameter.requires_grad = False

    def forward(self, input_values: Tensor) -> Tensor:
        if input_values.ndim != 3:
            raise ValueError(
                "Expected AST input with shape (batch, time, mel_bins)."
            )
        outputs = self.model(input_values=input_values)
        return outputs.logits

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
