"""
Training loop for the Sparse Autoencoder.

Key design decisions:
1. Two-phase approach: cache activations FIRST, then train SAE on cached data.
   This is far more efficient than extracting activations on-the-fly every step.

2. Decoder renormalization after every optimizer step — critical to prevent
   feature collapse (all features collapsing toward the same direction).

3. Track both reconstruction loss and L0 sparsity as separate metrics.
   The L1 penalty drives sparsity, but L0 is the interpretable metric
   (average number of active features per token).

4. Train with multiple lambda values to characterize the sparsity-fidelity tradeoff.
"""

import torch
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, List
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.sae_model import SparseAutoencoder, SAEConfig


def train_sae(
    activations: np.ndarray,
    cfg: SAEConfig,
    seed: int = 42,
    verbose: bool = True,
) -> tuple:
    """
    Train a single SAE with the given config.

    Args:
        activations: Cached residual stream activations, shape (N, d_model)
        cfg: SAE hyperparameters
        seed: Random seed for reproducibility
        verbose: Whether to print progress

    Returns:
        (model, history) where history is a dict of loss trajectories
    """
    torch.manual_seed(seed)

    # Convert to tensors
    acts_tensor = torch.tensor(activations, dtype=torch.float32)
    dataset = TensorDataset(acts_tensor)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=True)

    model = SparseAutoencoder(cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, betas=(0.9, 0.999))

    # Cosine LR warmup then decay
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.lr,
        total_steps=cfg.n_steps,
        pct_start=0.05,
    )

    history = {
        'step': [],
        'total_loss': [],
        'reconstruction_loss': [],
        'sparsity_loss': [],
        'l0': [],
        'explained_variance': [],
    }

    step = 0
    model.train()

    # Pre-compute total activation variance for explained variance metric
    acts_var = acts_tensor.var(dim=0).sum().item()

    while step < cfg.n_steps:
        for (batch,) in loader:
            if step >= cfg.n_steps:
                break

            output = model(batch)

            optimizer.zero_grad()
            output.loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            # CRITICAL: renormalize decoder columns after every gradient step
            model._normalize_decoder_columns()

            # Compute explained variance: 1 - Var(residual) / Var(original)
            with torch.no_grad():
                residual_var = (batch - output.x_reconstructed).var(dim=0).sum().item()
                explained_var = 1.0 - residual_var / (acts_var / len(acts_tensor) * cfg.batch_size + 1e-8)

            if step % 100 == 0:
                history['step'].append(step)
                history['total_loss'].append(output.loss.item())
                history['reconstruction_loss'].append(output.reconstruction_loss.item())
                history['sparsity_loss'].append(output.sparsity_loss.item())
                history['l0'].append(output.l0.item())
                history['explained_variance'].append(explained_var)

                if verbose:
                    print(
                        f"Step {step:4d} | "
                        f"Loss: {output.loss.item():.4f} | "
                        f"Recon: {output.reconstruction_loss.item():.4f} | "
                        f"L0: {output.l0.item():.1f} | "
                        f"Exp.Var: {explained_var:.3f}"
                    )

            step += 1

    return model, history


def train_lambda_sweep(
    activations: np.ndarray,
    lambda_values: List[float] = [1e-4, 4e-4, 8e-4, 2e-3, 5e-3],
    base_cfg: SAEConfig = None,
    save_dir: str = "checkpoints",
) -> Dict:
    """
    Train SAEs with different L1 coefficients to characterize the
    sparsity–reconstruction tradeoff curve.

    This is one of the key contributions of this project: showing empirically
    how lambda controls the tradeoff between:
    - Low lambda: low L0 (few active features) but poor reconstruction
    - High lambda: more features active but better reconstruction
    - Optimal range: sparse enough to be interpretable, accurate enough to be faithful

    Args:
        activations: Cached residual stream activations
        lambda_values: List of L1 coefficients to sweep over
        base_cfg: Base SAE configuration (lambda will be overridden)
        save_dir: Directory to save checkpoints

    Returns:
        Dictionary mapping lambda -> (model, history)
    """
    if base_cfg is None:
        base_cfg = SAEConfig()

    os.makedirs(save_dir, exist_ok=True)
    results = {}

    for lam in lambda_values:
        print(f"\n{'='*60}")
        print(f"Training SAE with λ = {lam:.0e}")
        print(f"{'='*60}")

        cfg = SAEConfig(
            input_dim=base_cfg.input_dim,
            hidden_dim=base_cfg.hidden_dim,
            l1_coefficient=lam,
            lr=base_cfg.lr,
            batch_size=base_cfg.batch_size,
            n_steps=base_cfg.n_steps,
        )

        model, history = train_sae(activations, cfg)
        results[lam] = (model, history)

        # Save checkpoint
        ckpt_path = os.path.join(save_dir, f"sae_lambda_{lam:.0e}.pt")
        torch.save({
            'model_state': model.state_dict(),
            'cfg': cfg,
            'history': history,
        }, ckpt_path)
        print(f"Saved checkpoint to {ckpt_path}")

    return results
