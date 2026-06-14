"""
Visualization suite for the Sparse Autoencoder analysis.

Generates 6 publication-quality plots:
1. Training curves (loss components over steps)
2. Sparsity-reconstruction tradeoff across lambda values
3. Feature activation frequency distribution
4. Top-K interpretable feature showcase (the core result)
5. Dead features analysis across lambda sweep
6. Feature co-activation heatmap
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analyze import FeatureInfo

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 150,
})

BLUE   = '#2563EB'
ORANGE = '#EA580C'
GREEN  = '#16A34A'
RED    = '#DC2626'
PURPLE = '#7C3AED'
GREY   = '#6B7280'


def plot_training_curves(history: dict, save_path: str = "plots/01_training_curves.png"):
    """Plot reconstruction loss, sparsity loss, L0, and explained variance over training."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle("SAE Training Dynamics — GPT-2 Small Layer 8", fontsize=13, fontweight='bold', y=1.02)

    steps = history['step']

    # Reconstruction loss
    axes[0].plot(steps, history['reconstruction_loss'], color=BLUE, linewidth=2)
    axes[0].set_title("Reconstruction Loss (MSE)")
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("MSE")

    # Sparsity loss
    axes[1].plot(steps, history['sparsity_loss'], color=ORANGE, linewidth=2)
    axes[1].set_title(r"Sparsity Loss ($\lambda \cdot \|h\|_1$)")
    axes[1].set_xlabel("Training Step")

    # L0 (avg features per token)
    axes[2].plot(steps, history['l0'], color=GREEN, linewidth=2)
    axes[2].set_title("L0 Sparsity (avg active features/token)")
    axes[2].set_xlabel("Training Step")
    axes[2].set_ylabel("Avg active features")

    # Explained variance
    axes[3].plot(steps, history['explained_variance'], color=PURPLE, linewidth=2)
    axes[3].set_title("Explained Variance")
    axes[3].set_xlabel("Training Step")
    axes[3].set_ylabel("R²")
    axes[3].set_ylim(0, 1)
    axes[3].axhline(1.0, color=GREY, linestyle='--', alpha=0.5, label='Perfect reconstruction')
    axes[3].legend(fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_lambda_tradeoff(
    lambda_results: dict,
    save_path: str = "plots/02_lambda_tradeoff.png"
):
    """
    Plot the sparsity-reconstruction tradeoff curve across lambda values.

    This is a key result: it shows that there is a sweet spot where the SAE
    is both sparse enough to be interpretable and accurate enough to be faithful.
    """
    lambdas = sorted(lambda_results.keys())
    final_l0 = []
    final_recon = []
    final_ev = []
    dead_pct = []

    for lam in lambdas:
        _, history = lambda_results[lam]
        final_l0.append(history['l0'][-1])
        final_recon.append(history['reconstruction_loss'][-1])
        final_ev.append(history['explained_variance'][-1])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(r"Sparsity–Fidelity Tradeoff Across $\lambda$ Values", fontsize=13, fontweight='bold')

    lambda_labels = [f"{l:.0e}" for l in lambdas]

    # L0 vs lambda
    axes[0].plot(lambda_labels, final_l0, 'o-', color=ORANGE, linewidth=2, markersize=8)
    axes[0].set_xlabel(r"L1 Coefficient $\lambda$")
    axes[0].set_ylabel("Avg active features per token (L0)")
    axes[0].set_title("Sparsity vs Lambda")
    for i, (x, y) in enumerate(zip(lambda_labels, final_l0)):
        axes[0].annotate(f'{y:.0f}', (x, y), textcoords="offset points",
                         xytext=(0, 8), ha='center', fontsize=8)

    # Reconstruction loss vs lambda
    axes[1].plot(lambda_labels, final_recon, 'o-', color=RED, linewidth=2, markersize=8)
    axes[1].set_xlabel(r"L1 Coefficient $\lambda$")
    axes[1].set_ylabel("Reconstruction MSE")
    axes[1].set_title("Reconstruction Fidelity vs Lambda")

    # Sparsity vs explained variance (the actual tradeoff curve)
    axes[2].scatter(final_l0, final_ev, s=80, c=[plt.cm.plasma(i/len(lambdas))
                    for i in range(len(lambdas))], zorder=5)
    axes[2].plot(final_l0, final_ev, '--', color=GREY, alpha=0.5, zorder=4)
    for i, lam in enumerate(lambda_labels):
        axes[2].annotate(f'λ={lam}', (final_l0[i], final_ev[i]),
                        textcoords="offset points", xytext=(5, 3), fontsize=8)
    axes[2].set_xlabel("L0 (avg active features per token)")
    axes[2].set_ylabel("Explained Variance (R²)")
    axes[2].set_title("Sparsity–Fidelity Tradeoff Curve")
    axes[2].set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_activation_frequency_distribution(
    stats: dict,
    save_path: str = "plots/03_activation_freq_dist.png"
):
    """
    Plot the distribution of feature activation frequencies.

    Typically follows a heavy-tailed distribution: many rare features,
    few common ones. Dead features (freq=0) are shown separately.
    """
    freq = stats['activation_freq']
    n_dead = stats['n_dead']
    n_total = len(freq)
    active_freq = freq[freq > 0]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Feature Activation Frequency Distribution", fontsize=13, fontweight='bold')

    # Histogram of activation frequencies (log scale)
    axes[0].hist(active_freq, bins=50, color=BLUE, alpha=0.8, edgecolor='white')
    axes[0].axvline(active_freq.mean(), color=RED, linestyle='--', linewidth=2,
                    label=f'Mean: {active_freq.mean():.3f}')
    axes[0].set_xlabel("Activation Frequency (fraction of tokens)")
    axes[0].set_ylabel("Number of Features")
    axes[0].set_title(f"Active Feature Distribution\n({n_total - n_dead}/{n_total} features alive)")
    axes[0].legend()

    # Log-scale cumulative distribution
    sorted_freq = np.sort(active_freq)[::-1]
    axes[1].loglog(range(1, len(sorted_freq)+1), sorted_freq, color=PURPLE, linewidth=2)
    axes[1].set_xlabel("Feature rank (by activation frequency)")
    axes[1].set_ylabel("Activation frequency")
    axes[1].set_title("Power-Law Tail: Feature Usage Distribution")
    axes[1].grid(True, which='both', alpha=0.3)

    # Annotate dead features
    dead_pct = 100 * n_dead / n_total
    axes[0].text(0.98, 0.95, f"Dead features: {n_dead} ({dead_pct:.1f}%)",
                 transform=axes[0].transAxes, ha='right', va='top',
                 fontsize=9, color=RED,
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_feature_showcase(
    features: list,
    save_path: str = "plots/04_feature_showcase.png",
    n_display: int = 20,
):
    """
    The core interpretability result: showcase the most interpretable learned features.

    For each feature, display its top activating tokens and activation frequency.
    This is the primary evidence that the SAE is learning meaningful structure.
    """
    features = features[:n_display]
    n = len(features)

    fig_height = max(8, n * 0.55)
    fig, ax = plt.subplots(figsize=(16, fig_height))
    ax.axis('off')

    fig.suptitle(
        "Discovered Interpretable Features — SAE on GPT-2 Small Residual Stream (Layer 8)\n"
        r"Top activating tokens per feature (activation frequency shown as bar)",
        fontsize=12, fontweight='bold', y=1.0
    )

    col_widths = [0.06, 0.16, 0.55, 0.12, 0.11]
    headers = ["Feature\nIdx", "Inferred Label", "Top Activating Tokens", "Act. Freq.", "Mean Act."]
    colors_header = ['#1E3A5F'] * 5

    y_start = 0.98
    row_height = 1.0 / (n + 2)

    # Header
    x_positions = [0.01, 0.08, 0.25, 0.82, 0.92]
    for xi, (h, c) in enumerate(zip(headers, colors_header)):
        ax.text(x_positions[xi], y_start, h, transform=ax.transAxes,
                fontsize=9, fontweight='bold', va='top', color='white',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=c, alpha=0.9))

    # Data rows
    for i, feat in enumerate(features):
        y = y_start - (i + 1.5) * row_height

        row_bg = '#F0F4FF' if i % 2 == 0 else '#FFFFFF'
        ax.add_patch(plt.Rectangle((0, y - row_height*0.4), 1.0, row_height * 0.85,
                                   transform=ax.transAxes, facecolor=row_bg,
                                   alpha=0.5, zorder=0))

        # Feature index
        ax.text(x_positions[0], y, f"#{feat.feature_idx}", transform=ax.transAxes,
                fontsize=9, va='center', ha='left', color='#374151', fontweight='bold')

        # Label
        label_colors = {
            'punctuation/boundary': '#DC2626',
            'articles/determiners': '#2563EB',
            'programming keywords': '#059669',
            'scientific/technical': '#7C3AED',
            'mathematical terms': '#D97706',
            'economic terms': '#0891B2',
            'biological terms': '#65A30D',
            'historical terms': '#9F1239',
            'verb/action words': '#C2410C',
            'conjunctions/prepositions': '#1D4ED8',
            'number/quantity': '#6D28D9',
            'mixed/unclear': '#6B7280',
        }
        lc = label_colors.get(feat.inferred_label, '#6B7280')
        ax.text(x_positions[1], y, feat.inferred_label, transform=ax.transAxes,
                fontsize=8, va='center', ha='left', color=lc, fontstyle='italic')

        # Top tokens (truncated to fit)
        token_str = "  ›  ".join(feat.top_tokens[:8])
        if len(token_str) > 90:
            token_str = token_str[:87] + "..."
        ax.text(x_positions[2], y, token_str, transform=ax.transAxes,
                fontsize=8, va='center', ha='left', color='#1F2937',
                fontfamily='monospace')

        # Activation frequency (color bar representation)
        freq_bar_width = feat.activation_frequency * 0.08
        ax.add_patch(plt.Rectangle((x_positions[3], y - 0.012), freq_bar_width, 0.024,
                                   transform=ax.transAxes, facecolor=BLUE, alpha=0.7))
        ax.text(x_positions[3] + 0.09, y, f"{feat.activation_frequency:.2%}",
                transform=ax.transAxes, fontsize=8, va='center', ha='right')

        # Mean activation when active
        ax.text(x_positions[4], y, f"{feat.mean_activation:.2f}",
                transform=ax.transAxes, fontsize=9, va='center', ha='left',
                color='#374151')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_coactivation_heatmap(
    coact_matrix: np.ndarray,
    top_indices: np.ndarray,
    save_path: str = "plots/05_coactivation_heatmap.png",
):
    """
    Heatmap of feature co-activation patterns.

    Features that frequently activate together may encode semantically related concepts,
    or may be part of the same higher-level circuit in the transformer.
    """
    n = min(30, len(top_indices))
    sub = coact_matrix[:n, :n]

    fig, ax = plt.subplots(figsize=(10, 9))

    im = ax.imshow(sub, cmap='Blues', aspect='auto', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label='P(feat i active | feat j active)', shrink=0.8)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels([f"F{top_indices[i]}" for i in range(n)], rotation=90, fontsize=7)
    ax.set_yticklabels([f"F{top_indices[i]}" for i in range(n)], fontsize=7)

    ax.set_title(
        "Feature Co-Activation Matrix (Top 30 Most Active Features)\n"
        "Dark cells = features that frequently activate together",
        fontsize=11, fontweight='bold'
    )

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_per_token_l0(
    stats: dict,
    save_path: str = "plots/06_per_token_l0.png"
):
    """
    Distribution of L0 (active features) across individual tokens.

    Not all tokens require the same number of features — punctuation tokens
    typically activate fewer features than content words.
    """
    l0_per_token = stats['per_token_l0']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Per-Token Feature Sparsity (L0) Distribution", fontsize=13, fontweight='bold')

    axes[0].hist(l0_per_token, bins=40, color=GREEN, alpha=0.8, edgecolor='white')
    axes[0].axvline(l0_per_token.mean(), color=RED, linestyle='--', linewidth=2,
                    label=f'Mean L0: {l0_per_token.mean():.1f}')
    axes[0].axvline(np.median(l0_per_token), color=ORANGE, linestyle=':', linewidth=2,
                    label=f'Median L0: {np.median(l0_per_token):.1f}')
    axes[0].set_xlabel("Number of active features (L0)")
    axes[0].set_ylabel("Number of tokens")
    axes[0].set_title("L0 Distribution Across All Tokens")
    axes[0].legend()

    # Empirical CDF
    sorted_l0 = np.sort(l0_per_token)
    cdf = np.arange(1, len(sorted_l0)+1) / len(sorted_l0)
    axes[1].plot(sorted_l0, cdf, color=PURPLE, linewidth=2)
    axes[1].set_xlabel("L0 (active features per token)")
    axes[1].set_ylabel("Cumulative fraction of tokens")
    axes[1].set_title("Empirical CDF of Token Sparsity")

    # Annotate percentiles
    for pct in [25, 50, 75, 90]:
        val = np.percentile(l0_per_token, pct)
        axes[1].axvline(val, color=GREY, linestyle='--', alpha=0.5)
        axes[1].text(val, pct/100, f'  p{pct}={val:.0f}', fontsize=8, color=GREY)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")
