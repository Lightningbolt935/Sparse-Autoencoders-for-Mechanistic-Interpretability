# Sparse Autoencoders for Mechanistic Interpretability

> Discovering interpretable features in GPT-2's residual stream using dictionary learning with L1 sparsity.

---

## Motivation: The Polysemanticity Problem

Transformer neurons are **polysemantic** — a single hidden unit activates for many unrelated concepts.
This is a consequence of *superposition*: a model with `d_model` dimensions can represent far more than `d_model` features by exploiting sparse, near-orthogonal directions in activation space.

**Example:** A single MLP neuron in GPT-2 might fire for `"DNA"`, `"copyright"`, `"Senator"`, and `"breeding"` — four completely unrelated concepts. This makes mechanistic interpretation nearly impossible.

**Solution:** Train a **Sparse Autoencoder (SAE)** on the residual stream to decompose activations into a larger, sparser dictionary of features — ideally each hidden unit corresponding to one interpretable concept.

---

## Architecture

```
x ∈ ℝ^d_model  →  Encoder  →  h ∈ ℝ^d_hidden  →  Decoder  →  x̂ ∈ ℝ^d_model
       ↑                              ↑
  (residual                     (sparse: most
   stream)                       h_i = 0)
```

### Encoder
```
h = ReLU(W_enc (x − b_pre) + b_enc)
```

### Decoder
```
x̂ = W_dec h + b_pre
```

### Loss Function
```
L = ||x − x̂||² + λ · ||h||₁
       └──────┘     └───────┘
   reconstruction   sparsity
      fidelity       penalty
```

**Key constraint:** Decoder columns `W_dec[:, i]` are normalized to unit norm after every gradient step. Without this, the model trivially minimizes L1 by scaling encoder weights up and decoder weights down — collapsing to a degenerate solution that learns nothing meaningful.

| Hyperparameter | Value | Rationale |
|---|---|---|
| `d_model` | 768 | GPT-2 small residual stream dimension |
| `d_hidden` | 2048 | ~2.7× expansion — more features than dimensions |
| `λ` (L1 coefficient) | 8×10⁻⁴ | Primary run; swept 1×10⁻⁴ → 5×10⁻³ |
| Learning rate | 2×10⁻⁴ | Adam with OneCycleLR schedule |
| Batch size | 128 | CPU-friendly |
| Hook point | Layer 8 residual stream | Mid-to-late layer, semantically rich |

---

## Setup

Activations were extracted from **pretrained GPT-2 small** (124M params, HuggingFace `gpt2`) via a PyTorch forward hook on transformer block 8, hooking the residual stream directly without modifying model weights:

```python
handle = model.h[layer_idx].register_forward_hook(
    lambda m, i, o: captured.update({'a': o[0].detach().cpu()})
)
```

This produced **604 token activations** (768-dim each) across 49 sentences spanning 9 domains (ML, math, programming, history, biology, economics, language, physics).

---

## Results

### Training Dynamics

The primary SAE (λ = 8×10⁻⁴) was trained for 1500 steps:

| Step | Reconstruction MSE | L0 (active features/token) | Explained Variance |
|---|---|---|---|
| 0 | 4137.9 | 1018.4 | -18.3 |
| 100 | 5.12 | 528.8 | 0.976 |
| 500 | 0.149 | 395.9 | 0.999 |
| 1000 | 0.047 | 261.3 | 1.000 |
| 1400 | 0.028 | 227.4 | 1.000 |

![Training curves](sparse-autoencoder-gpt2/sparse-autoencoder-gpt2/plots/01_training_curves.png)

---

### Sparsity–Fidelity Tradeoff

Swept λ across 5 orders of magnitude (1×10⁻⁴ → 5×10⁻³), each for 500 steps:

| λ | Final L0 | Final Reconstruction MSE | Explained Variance |
|---|---|---|---|
| 1×10⁻⁴ | 588.2 | 0.163 | 0.999 |
| 4×10⁻⁴ | 526.8 | 0.184 | 0.999 |
| **8×10⁻⁴** | **456.1** | **0.219** | **0.999** |
| 2×10⁻³ | 323.4 | 0.356 | 0.998 |
| 5×10⁻³ | 185.8 | 0.857 | 0.997 |

As expected, increasing λ monotonically reduces L0 (sparser codes) at the cost of reconstruction fidelity — the canonical SAE tradeoff curve from Bricken et al. (2023).

![Tradeoff curve](sparse-autoencoder-gpt2/sparse-autoencoder-gpt2/plots/02_lambda_tradeoff.png)

---

### Feature Statistics

- **Dead features:** 37 / 2048 (1.8%)
- **Mean L0:** 226.6 active features per token
- **Final reconstruction MSE:** 0.0283
- **Explained variance:** 1.000

![Frequency distribution](sparse-autoencoder-gpt2/sparse-autoencoder-gpt2/plots/03_activation_freq_dist.png)
![Per-token L0](sparse-autoencoder-gpt2/sparse-autoencoder-gpt2/plots/06_per_token_l0.png)

---

### Discovered Features

![Feature showcase](sparse-autoencoder-gpt2/sparse-autoencoder-gpt2/plots/04_feature_showcase.png)

![Co-activation heatmap](sparse-autoencoder-gpt2/sparse-autoencoder-gpt2/plots/05_coactivation_heatmap.png)

---

## Limitations & Honest Analysis

This project is an implementation of the SAE methodology rather than a result that would hold up at production scale. Being explicit about why:

**1. Dataset size vs. dictionary size.** The SAE has 2048 hidden units trained on only 604 token activations — more parameters than data points. The near-perfect explained variance (R² ≈ 1.000) and very low reconstruction error largely reflect **memorization of this small corpus**, not generalized feature discovery. Real SAE work (Anthropic, EleutherAI) trains on hundreds of millions to billions of tokens.

**2. L0 is higher than typical SAE results.** Published SAEs on GPT-2 typically achieve L0 in the range of 20–100 for similar dictionary sizes. Here L0 ≈ 227 — sparse relative to the full 2048-dim dictionary, but dense relative to literature benchmarks. This is consistent with the small-data overfitting regime: the model doesn't need to compress aggressively when it can memorize.

**3. Feature labels are heuristic, not validated.** The "inferred label" column uses simple keyword-matching on top-activating tokens (e.g., seeing `'DNA'` or `'gram'` triggers a "biological terms" label due to substring overlap with "program"). Several labeled features are clearly **BPE tokenization artifacts** (`'gram'`, `'version'`, `'ne'` are subword fragments, not semantic units) rather than genuine concepts. Proper feature interpretation requires manual human inspection across a much larger, more diverse activation set.

**4. What would fix this.** Scaling to ~1M+ tokens (e.g., a slice of OpenWebText or The Pile), increasing the dictionary size proportionally, and validating features via held-out activation sets and automated interpretability scoring (e.g., using an LLM to judge whether top-activating tokens for a feature share a coherent concept).

**What this project does demonstrate:** a correct, from-scratch implementation of the SAE training objective (L1-regularized autoencoder with decoder unit-norm constraint), a working activation-extraction pipeline via PyTorch hooks on a real pretrained transformer, and an empirically reproduced sparsity–fidelity tradeoff curve consistent with the direction (if not the exact scale) reported in the literature.

---

## Quick Start

```bash
pip install -r requirements.txt
python run.py
```

By default `USE_PRETRAINED = True` in `src/extract_activations.py`, so this downloads GPT-2 small (~550MB) on first run and extracts real layer-8 residual stream activations.

---

## Project Structure

```
sparse-autoencoder-gpt2/
├── src/
│   ├── sae_model.py          # SAE architecture with decoder norm constraint
│   ├── extract_activations.py# GPT-2 hook extraction
│   ├── train.py              # Training loop + lambda sweep
│   ├── analyze.py            # Feature interpretation and statistics
│   └── visualize.py          # 6-panel visualization suite
├── plots/                    # Generated figures
├── checkpoints/              # Saved model weights
├── run.py                    # End-to-end pipeline
└── requirements.txt
```

---

## Key Design Decisions

**Why not GradCAM or LIME?** These post-hoc methods explain predictions, not internal representations. SAEs decompose the *residual stream itself* — the information flowing between transformer layers.

**Why L1 and not L0?** L0 is non-differentiable. L1 is the tightest convex relaxation that induces sparsity, making it tractable with gradient descent.

**Why decoder column normalization?** Without it, the model degenerates: encoder weights grow large, decoder weights shrink, minimizing L1 trivially without learning anything interpretable. The unit norm constraint forces the encoder to learn genuine feature directions.

**Why layer 8 of GPT-2?** Middle-to-late layers balance syntactic and semantic content and are well-studied in the mechanistic interpretability literature, facilitating comparison with prior work.

---

## References

- Bricken et al. (2023). *Towards Monosemanticity: Decomposing Language Models with Dictionary Learning.* Anthropic. https://transformer-circuits.pub/2023/monosemantic-features/
- Cunningham et al. (2023). *Sparse Autoencoders Find Highly Interpretable Features in Language Models.* arXiv:2309.08600
- Elhage et al. (2022). *Toy Models of Superposition.* Anthropic. https://transformer-circuits.pub/2022/toy_model/index.html
- Elhage et al. (2021). *A Mathematical Framework for Transformer Circuits.* Anthropic. https://transformer-circuits.pub/2021/framework/index.html

---

## Future Work

- Scale activation extraction to ~1M+ tokens from a real corpus (OpenWebText/Pile slice)
- Increase dictionary size proportionally (e.g., 16384 features for a 16M-token run)
- Validate features with automated interpretability scoring
- Compare features across multiple layers to study how representations evolve through the network
- Test feature steering: ablate or amplify individual features and measure downstream effects on generation
