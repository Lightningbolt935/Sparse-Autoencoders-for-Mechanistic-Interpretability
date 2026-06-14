"""
Sparse Autoencoder (SAE) for discovering interpretable features in transformer residual streams.

Architecture based on:
- Bricken et al. (2023) "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning"
- Cunningham et al. (2023) "Sparse Autoencoders Find Highly Interpretable Features in Language Models"

The core insight: transformer neurons are *polysemantic* — a single neuron fires for many
unrelated concepts due to superposition. An SAE with L1 sparsity forces the hidden layer to
learn *monosemantic* features: each hidden unit should correspond to exactly one human-interpretable
concept.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import NamedTuple


@dataclass
class SAEConfig:
    input_dim: int = 768        # GPT-2 small residual stream dimension
    hidden_dim: int = 4096      # Feature dictionary size (expansion factor ~5x)
    l1_coefficient: float = 8e-4  # Sparsity penalty lambda
    lr: float = 1e-4
    batch_size: int = 512
    n_steps: int = 2000


class SAEOutput(NamedTuple):
    x_reconstructed: torch.Tensor  # Reconstructed activations
    hidden: torch.Tensor            # Sparse feature activations
    loss: torch.Tensor              # Total loss
    reconstruction_loss: torch.Tensor
    sparsity_loss: torch.Tensor
    l0: torch.Tensor                # Avg features active per token (sparsity metric)


class SparseAutoencoder(nn.Module):
    """
    One-layer sparse autoencoder with:
    - Pre-encoder bias for centering the activation distribution
    - ReLU activation to enforce non-negativity (features are present or absent)
    - Decoder column normalization to prevent feature collapse
    - L1 penalty on hidden activations for sparsity

    The key constraint: decoder columns are kept at unit norm. Without this,
    the model trivially minimizes L1 by making encoder weights large and
    decoder weights small — learning nothing meaningful.
    """

    def __init__(self, cfg: SAEConfig):
        super().__init__()
        self.cfg = cfg

        # Pre-encoder bias: centers activations before encoding
        # This matters because residual stream activations have a non-zero mean
        self.pre_bias = nn.Parameter(torch.zeros(cfg.input_dim))

        # Encoder: d_model -> d_hidden
        self.encoder = nn.Linear(cfg.input_dim, cfg.hidden_dim, bias=True)

        # Decoder: d_hidden -> d_model (columns normalized to unit norm)
        self.decoder = nn.Linear(cfg.hidden_dim, cfg.input_dim, bias=True)

        self._init_weights()

    def _init_weights(self):
        """
        Initialize with small random weights and normalize decoder columns.
        Kaiming init for encoder (feeding into ReLU).
        """
        nn.init.kaiming_uniform_(self.encoder.weight, nonlinearity='relu')
        nn.init.zeros_(self.encoder.bias)
        # Decoder initialized as transpose of encoder (tied initialization)
        self.decoder.weight = nn.Parameter(self.encoder.weight.T.clone())
        nn.init.zeros_(self.decoder.bias)
        self._normalize_decoder_columns()

    @torch.no_grad()
    def _normalize_decoder_columns(self):
        """
        Normalize each decoder column (feature direction) to unit norm.
        Called after every optimizer step to maintain the constraint.
        """
        norms = self.decoder.weight.data.norm(dim=0, keepdim=True)
        self.decoder.weight.data = self.decoder.weight.data / norms.clamp(min=1e-8)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Map residual stream activations to sparse feature space."""
        x_centered = x - self.pre_bias
        pre_activations = self.encoder(x_centered)
        return F.relu(pre_activations)

    def decode(self, hidden: torch.Tensor) -> torch.Tensor:
        """Reconstruct residual stream activations from sparse features."""
        return self.decoder(hidden) + self.pre_bias

    def forward(self, x: torch.Tensor) -> SAEOutput:
        """
        Full forward pass.

        Args:
            x: Residual stream activations, shape (batch, d_model)

        Returns:
            SAEOutput namedtuple with losses and activations
        """
        hidden = self.encode(x)
        x_reconstructed = self.decode(hidden)

        # Reconstruction fidelity: how well do we recover the original activations?
        reconstruction_loss = F.mse_loss(x_reconstructed, x)

        # Sparsity pressure: penalize the number/magnitude of active features
        sparsity_loss = self.cfg.l1_coefficient * hidden.abs().sum(dim=-1).mean()

        total_loss = reconstruction_loss + sparsity_loss

        # L0 "norm": average number of non-zero features per token
        # This is our primary sparsity metric (lower = sparser)
        l0 = (hidden > 0).float().sum(dim=-1).mean()

        return SAEOutput(
            x_reconstructed=x_reconstructed,
            hidden=hidden,
            loss=total_loss,
            reconstruction_loss=reconstruction_loss,
            sparsity_loss=sparsity_loss,
            l0=l0,
        )

    def get_feature_directions(self) -> torch.Tensor:
        """Return the learned feature directions (decoder columns), shape (d_model, d_hidden)."""
        return self.decoder.weight.data.clone()  # (d_model, d_hidden)
