"""
Feature analysis for the trained Sparse Autoencoder.

The core question: do the learned features correspond to human-interpretable concepts?

Methodology:
1. For each feature (hidden unit), find the tokens that maximally activate it.
2. Look for patterns: syntactic (punctuation, position), semantic (topic words),
   domain-specific (code keywords, scientific terms), or relational (subject-verb).
3. Identify and characterize "dead features" — units that never activate,
   a known failure mode of SAE training with too-high lambda.
4. Compute feature co-activation statistics.
"""

import torch
import numpy as np
from transformers import GPT2Tokenizer
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.sae_model import SparseAutoencoder


@dataclass
class FeatureInfo:
    feature_idx: int
    top_tokens: List[str]           # Tokens that maximally activate this feature
    top_activations: List[float]    # Corresponding activation values
    activation_frequency: float     # Fraction of tokens where this feature is active
    mean_activation: float          # Mean activation when active
    inferred_label: str             # Human-readable label (manual inspection)


def get_all_hidden_activations(
    model: SparseAutoencoder,
    activations: np.ndarray,
    batch_size: int = 512,
) -> np.ndarray:
    """
    Run all cached residual stream activations through the SAE encoder,
    returning the full (N, d_hidden) feature activation matrix.
    """
    model.eval()
    all_hidden = []

    acts_tensor = torch.tensor(activations, dtype=torch.float32)

    with torch.no_grad():
        for i in range(0, len(acts_tensor), batch_size):
            batch = acts_tensor[i:i+batch_size]
            hidden = model.encode(batch)
            all_hidden.append(hidden.numpy())

    return np.concatenate(all_hidden, axis=0)  # (N, d_hidden)


def find_top_activating_tokens(
    hidden_acts: np.ndarray,         # (N, d_hidden)
    input_ids: np.ndarray,           # (N,)
    tokenizer: GPT2Tokenizer,
    feature_idx: int,
    top_k: int = 15,
) -> Tuple[List[str], List[float]]:
    """
    For a given feature, find the tokens (with their text) that maximally activate it.

    This is the core interpretability method: by examining what inputs maximally
    activate a feature, we can infer what concept the feature represents.
    """
    feature_acts = hidden_acts[:, feature_idx]  # (N,)

    # Get indices of top-k most activating tokens
    top_indices = np.argsort(feature_acts)[-top_k:][::-1]

    top_tokens = []
    top_values = []
    for idx in top_indices:
        if feature_acts[idx] > 0:
            token_str = tokenizer.decode([input_ids[idx]])
            top_tokens.append(repr(token_str))
            top_values.append(float(feature_acts[idx]))

    return top_tokens, top_values


def analyze_all_features(
    model: SparseAutoencoder,
    activations: np.ndarray,
    input_ids: np.ndarray,
    tokenizer: GPT2Tokenizer,
    top_k: int = 10,
) -> Tuple[np.ndarray, Dict]:
    """
    Compute statistics for all features:
    - Activation frequency (fraction of tokens where feature is active)
    - Mean activation when active
    - Top activating tokens

    Returns:
        hidden_acts: Full feature activation matrix (N, d_hidden)
        stats: Dictionary of per-feature statistics
    """
    print("Computing all feature activations...")
    hidden_acts = get_all_hidden_activations(model, activations)

    n_tokens, d_hidden = hidden_acts.shape
    is_active = hidden_acts > 0  # (N, d_hidden)

    activation_freq = is_active.mean(axis=0)   # (d_hidden,)
    mean_when_active = np.where(
        activation_freq > 0,
        hidden_acts.sum(axis=0) / (is_active.sum(axis=0) + 1e-8),
        0.0
    )

    n_dead = (activation_freq == 0).sum()
    print(f"Dead features: {n_dead} / {d_hidden} ({100*n_dead/d_hidden:.1f}%)")
    print(f"Mean L0 (avg active features per token): {is_active.sum(axis=1).mean():.1f}")

    stats = {
        'activation_freq': activation_freq,
        'mean_when_active': mean_when_active,
        'n_dead': int(n_dead),
        'mean_l0': float(is_active.sum(axis=1).mean()),
        'per_token_l0': is_active.sum(axis=1),
    }

    return hidden_acts, stats


def find_interpretable_features(
    model: SparseAutoencoder,
    hidden_acts: np.ndarray,
    input_ids: np.ndarray,
    tokenizer: GPT2Tokenizer,
    n_features: int = 30,
    top_k_tokens: int = 12,
) -> List[FeatureInfo]:
    """
    Select and analyze the most active (non-dead) features.

    We sort by activation frequency (how often a feature fires) to prioritize
    features that are broadly used rather than extremely rare edge cases.
    """
    activation_freq = (hidden_acts > 0).mean(axis=0)

    # Focus on features with meaningful but not overwhelming activation frequency
    # (between 1% and 60% of tokens) — these tend to be most interpretable
    candidate_mask = (activation_freq > 0.01) & (activation_freq < 0.60)
    candidate_indices = np.where(candidate_mask)[0]

    # Sort by activation frequency descending
    sorted_idx = candidate_indices[np.argsort(activation_freq[candidate_indices])[::-1]]
    selected = sorted_idx[:n_features]

    feature_infos = []
    for feat_idx in selected:
        top_tokens, top_vals = find_top_activating_tokens(
            hidden_acts, input_ids, tokenizer, int(feat_idx), top_k=top_k_tokens
        )

        if not top_tokens:
            continue

        info = FeatureInfo(
            feature_idx=int(feat_idx),
            top_tokens=top_tokens,
            top_activations=top_vals,
            activation_frequency=float(activation_freq[feat_idx]),
            mean_activation=float(hidden_acts[:, feat_idx][hidden_acts[:, feat_idx] > 0].mean())
                if (hidden_acts[:, feat_idx] > 0).any() else 0.0,
            inferred_label=_auto_label(top_tokens),
        )
        feature_infos.append(info)

    return feature_infos


def _auto_label(top_tokens: List[str]) -> str:
    """
    Heuristically label a feature based on its top activating tokens.
    This is a simple rule-based labeler; real analysis requires human inspection.
    """
    # Flatten and lowercase for pattern matching
    flat = " ".join(top_tokens).lower()

    patterns = {
        "punctuation/boundary": [',', '.', ';', ':', "','", "'.'"],
        "articles/determiners": ["'the'", "' the'", "'a'", "'an'"],
        "programming keywords": ['def ', 'class ', 'import', 'return', 'function', 'var ', 'const'],
        "scientific/technical": ['neural', 'quantum', 'genetic', 'thermody', 'electro', 'protein'],
        "mathematical terms": ['matrix', 'vector', 'calculus', 'gradient', 'eigen', 'fourier'],
        "economic terms": ['market', 'price', 'fiscal', 'monetary', 'gdp', 'inflation'],
        "biological terms": ['cell', 'gene', 'protein', 'neuron', 'dna', 'immune'],
        "historical terms": ['century', 'revolution', 'war', 'empire', 'ancient'],
        "verb/action words": ['learn', 'train', 'optim', 'compute', 'process'],
        "conjunctions/prepositions": ["'of'", "' of'", "'in'", "' in'", "'and'", "'to'"],
        "number/quantity": ["'1'", "'2'", "'10'", "' million'", "' billion'"],
    }

    for label, keywords in patterns.items():
        if any(kw in flat for kw in keywords):
            return label

    return "mixed/unclear"


def compute_feature_coactivation(
    hidden_acts: np.ndarray,
    top_n: int = 50,
) -> np.ndarray:
    """
    Compute co-activation matrix for the top-n most active features.

    Features that frequently co-activate may encode related concepts.
    This gives a glimpse into the feature interaction structure.
    """
    activation_freq = (hidden_acts > 0).mean(axis=0)
    top_indices = np.argsort(activation_freq)[-top_n:]

    sub = (hidden_acts[:, top_indices] > 0).astype(float)  # (N, top_n)

    # Normalized co-activation: P(feat_i active | feat_j active)
    coact = (sub.T @ sub) / (sub.sum(axis=0, keepdims=True).T + 1e-8)

    return coact, top_indices
