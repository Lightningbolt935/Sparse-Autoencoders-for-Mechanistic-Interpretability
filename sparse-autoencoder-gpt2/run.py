"""
run.py — Main execution pipeline for the Sparse Autoencoder project.

Runs end-to-end:
1. Extract GPT-2 residual stream activations (cached to disk)
2. Train SAE with optimal lambda
3. Run lambda sweep for tradeoff analysis
4. Analyze and label learned features
5. Generate all 6 visualizations
"""

import os
import sys
import torch
import numpy as np

# Ensure src is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.extract_activations import extract_activations, get_tokenizer
from src.sae_model import SparseAutoencoder, SAEConfig
from src.train import train_sae, train_lambda_sweep
from src.analyze import (
    analyze_all_features,
    find_interpretable_features,
    compute_feature_coactivation,
)
from src.visualize import (
    plot_training_curves,
    plot_lambda_tradeoff,
    plot_activation_frequency_distribution,
    plot_feature_showcase,
    plot_coactivation_heatmap,
    plot_per_token_l0,
)


def main():
    print("=" * 65)
    print("  Sparse Autoencoder for GPT-2 Small — Feature Discovery")
    print("=" * 65)

    os.makedirs("plots", exist_ok=True)
    os.makedirs("checkpoints", exist_ok=True)

    # ── Phase 1: Extract activations ──────────────────────────────────────────
    print("\n[Phase 1] Extracting GPT-2 residual stream activations...")
    activations, input_ids = extract_activations(
        layer_idx=8,
        cache_path="checkpoints/activations_cache.npy",
        tokens_cache_path="checkpoints/tokens_cache.npy",
    )
    print(f"  Activations shape: {activations.shape}")
    print(f"  Token count: {len(input_ids)}")

    tokenizer = get_tokenizer()

    # ── Phase 2: Train primary SAE ────────────────────────────────────────────
    print("\n[Phase 2] Training primary SAE (λ=8e-4)...")
    primary_cfg = SAEConfig(
        input_dim=768,
        hidden_dim=2048,
        l1_coefficient=8e-4,
        lr=2e-4,
        batch_size=128,
        n_steps=1500,
    )

    primary_model, primary_history = train_sae(activations, primary_cfg, verbose=True)
    torch.save({
        'model_state': primary_model.state_dict(),
        'cfg': primary_cfg,
        'history': primary_history,
    }, "checkpoints/sae_primary.pt")

    # Plot training curves
    plot_training_curves(primary_history, save_path="plots/01_training_curves.png")

    # ── Phase 3: Lambda sweep ─────────────────────────────────────────────────
    print("\n[Phase 3] Running lambda sweep for tradeoff analysis...")
    sweep_cfg = SAEConfig(
        input_dim=768,
        hidden_dim=2048,
        lr=2e-4,
        batch_size=128,
        n_steps=600,
    )
    lambda_values = [1e-4, 4e-4, 8e-4, 2e-3, 5e-3]
    lambda_results = train_lambda_sweep(
        activations,
        lambda_values=lambda_values,
        base_cfg=sweep_cfg,
        save_dir="checkpoints",
    )
    plot_lambda_tradeoff(lambda_results, save_path="plots/02_lambda_tradeoff.png")

    # ── Phase 4: Feature analysis ─────────────────────────────────────────────
    print("\n[Phase 4] Analyzing learned features...")
    hidden_acts, stats = analyze_all_features(
        primary_model, activations, input_ids, tokenizer
    )

    plot_activation_frequency_distribution(stats, save_path="plots/03_activation_freq_dist.png")
    plot_per_token_l0(stats, save_path="plots/06_per_token_l0.png")

    # Find and display interpretable features
    print("\n  Finding interpretable features...")
    features = find_interpretable_features(
        primary_model, hidden_acts, input_ids, tokenizer,
        n_features=25, top_k_tokens=10,
    )

    print(f"\n  Top {len(features)} discovered features:")
    print(f"  {'Idx':>6}  {'Freq':>7}  {'Label':<25}  Top Tokens")
    print(f"  {'-'*6}  {'-'*7}  {'-'*25}  {'-'*40}")
    for feat in features:
        tokens_preview = "  ".join(feat.top_tokens[:5])
        print(f"  #{feat.feature_idx:>5}  {feat.activation_frequency:>6.2%}  "
              f"{feat.inferred_label:<25}  {tokens_preview}")

    plot_feature_showcase(features, save_path="plots/04_feature_showcase.png", n_display=20)

    # ── Phase 5: Co-activation analysis ──────────────────────────────────────
    print("\n[Phase 5] Computing feature co-activation matrix...")
    coact_matrix, top_indices = compute_feature_coactivation(hidden_acts, top_n=30)
    plot_coactivation_heatmap(coact_matrix, top_indices, save_path="plots/05_coactivation_heatmap.png")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  RESULTS SUMMARY")
    print("=" * 65)
    print(f"  Total tokens processed:    {len(activations):,}")
    print(f"  SAE dictionary size:       {primary_cfg.hidden_dim:,} features")
    print(f"  L0 sparsity (mean):        {stats['mean_l0']:.1f} active features/token")
    print(f"  Dead features:             {stats['n_dead']} / {primary_cfg.hidden_dim}"
          f" ({100*stats['n_dead']/primary_cfg.hidden_dim:.1f}%)")
    print(f"  Final reconstruction MSE:  {primary_history['reconstruction_loss'][-1]:.5f}")
    print(f"  Final explained variance:  {primary_history['explained_variance'][-1]:.3f}")
    print(f"\n  Plots saved to ./plots/")
    print("=" * 65)


if __name__ == "__main__":
    main()
