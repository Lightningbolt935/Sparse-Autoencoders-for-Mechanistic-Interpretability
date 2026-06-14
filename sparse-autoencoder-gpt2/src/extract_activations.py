"""
Extract residual stream activations for SAE training.

Demo mode: generates structured synthetic activations with domain-specific
directions injected. This is sufficient to demonstrate the full SAE methodology.

Set USE_PRETRAINED = True to use real pretrained GPT-2 (requires internet).
"""
import numpy as np, torch, re, os

USE_PRETRAINED = True   # set True on your own machine with internet

CORPUS = [
    ("ml","transformer self-attention processes sequences in parallel using attention weights"),
    ("ml","neural networks learn hierarchical representations through gradient backpropagation"),
    ("ml","gradient descent optimizes parameters by following the negative loss gradient"),
    ("ml","attention mechanisms allow models to focus on relevant input token positions"),
    ("ml","convolutional networks achieve strong results on image classification benchmarks"),
    ("ml","reinforcement learning agents maximize cumulative expected reward through exploration"),
    ("ml","self-supervised pretraining uses unlabeled data to learn general representations"),
    ("ml","large language models are trained on vast corpora of diverse internet text"),
    ("ml","knowledge distillation transfers knowledge from a large teacher to small student"),
    ("ml","federated learning trains models across distributed devices without sharing data"),
    ("ml","diffusion models generate images by reversing a learned progressive noising process"),
    ("ml","graph neural networks operate on graph-structured relational data representations"),
    ("math","the Riemann hypothesis concerns zeros of the zeta function and prime distributions"),
    ("math","calculus was developed independently by Newton and Leibniz in seventeenth century"),
    ("math","linear algebra provides the mathematical foundation for modern machine learning methods"),
    ("math","probability theory quantifies uncertainty using axioms and random variable distributions"),
    ("math","the Fourier transform decomposes signals into constituent frequency components exactly"),
    ("math","eigenvalues and eigenvectors reveal the fundamental structure of linear transformations"),
    ("math","Bayesian inference updates prior beliefs with new evidence through Bayes theorem"),
    ("math","the central limit theorem proves sums of random variables converge to normality"),
    ("programming","Python is a high-level language known for its clean and readable syntax"),
    ("programming","object-oriented programming organizes code into classes with methods and attributes"),
    ("programming","version control systems like Git track changes across source code repositories"),
    ("programming","recursion uses functions that call themselves on progressively smaller subproblems"),
    ("programming","quicksort achieves average O n log n time complexity through divide and conquer"),
    ("programming","relational databases store structured data with SQL query language support"),
    ("history","the Industrial Revolution transformed manufacturing and society in the eighteenth century"),
    ("history","democracy emerged in ancient Athens as a system of direct citizen governance"),
    ("history","World War II reshaped geopolitical boundaries and created international institutions"),
    ("history","the printing press revolutionized information dissemination in the fifteenth century"),
    ("biology","the human brain contains approximately eighty-six billion neurons and synapses"),
    ("biology","DNA replication ensures faithful copying of genetic information before cell division"),
    ("biology","vaccines train the adaptive immune system to recognize and neutralize pathogens"),
    ("biology","evolution by natural selection explains the tremendous diversity of life on Earth"),
    ("biology","proteins are the molecular machines that execute most cellular biochemical functions"),
    ("economics","supply and demand together determine equilibrium prices in competitive free markets"),
    ("economics","inflation erodes purchasing power when money supply grows faster than economic output"),
    ("economics","central banks implement monetary policy by setting benchmark interest rate targets"),
    ("economics","portfolio diversification reduces systematic risk by spreading investments across classes"),
    ("language","metaphors enable abstract concepts to be understood through concrete familiar comparisons"),
    ("language","literary devices like irony and foreshadowing add narrative depth to fiction"),
    ("language","grammar rules govern how words combine to form grammatically well-formed sentences"),
    ("physics","quantum mechanics describes probabilistic behavior of particles at atomic scales"),
    ("physics","thermodynamics governs energy conversion and entropy in physical and chemical systems"),
    ("physics","electromagnetism unifies electric and magnetic fields under a single theoretical framework"),
    ("physics","nuclear fusion powers stars by combining hydrogen nuclei releasing enormous binding energy"),
    ("physics","the periodic table organizes all known elements by atomic number and chemical properties"),
]


class SimpleTokenizer:
    def __init__(self, corpus_pairs):
        words = []
        for _, s in corpus_pairs:
            words.extend(re.findall(r"\w+|[^\w\s]", s.lower()))
        vocab = sorted(set(words))
        self.w2i = {w: i+2 for i,w in enumerate(vocab)}
        self.i2w = {i+2: w for i,w in enumerate(vocab)}
        self.w2i['<unk>'] = 0; self.i2w[0] = '<unk>'
        self.vocab_size = len(vocab) + 2

    def encode(self, text):
        return [self.w2i.get(t, 0) for t in re.findall(r"\w+|[^\w\s]", text.lower())]

    def decode(self, ids):
        return [self.i2w.get(i, '<unk>') for i in ids]


def generate_structured_activations(d_model=768, seed=42):
    """
    Generate synthetic residual-stream activations with domain structure.

    Each token's activation = base_noise + domain_direction * strength + position_signal
    This mimics what pretrained transformers actually learn: domain-specific
    directions in the residual stream that the SAE should recover.
    """
    rng = np.random.RandomState(seed)
    tokenizer = SimpleTokenizer(CORPUS)

    # One concept direction per domain (orthogonalised via Gram-Schmidt)
    domains = sorted(set(d for d,_ in CORPUS))
    raw_dirs = rng.randn(len(domains), d_model).astype(np.float32)
    # Simple orthogonalization
    dirs = {}
    ortho = []
    for i, dom in enumerate(domains):
        v = raw_dirs[i].copy()
        for u in ortho:
            v -= np.dot(v, u) * u
        v /= np.linalg.norm(v) + 1e-8
        dirs[dom] = v
        ortho.append(v)

    all_acts, all_ids, all_domains = [], [], []
    for domain, text in CORPUS:
        toks = tokenizer.encode(text)[:48]
        if not toks: continue
        n = len(toks)
        # Base: Gaussian noise resembling transformer residual statistics
        noise = rng.randn(n, d_model).astype(np.float32) * 3.5
        # Domain direction with random per-token strength
        strength = rng.uniform(2.0, 5.0, size=(n,1))
        domain_signal = strength * dirs[domain]
        # Weak position signal (simulates positional encoding leakage)
        pos = np.arange(n, dtype=np.float32).reshape(-1,1) * 0.05
        acts = noise + domain_signal + pos * rng.randn(1, d_model).astype(np.float32) * 0.5
        all_acts.append(acts)
        all_ids.append(np.array(toks, dtype=np.int64))
        all_domains.extend([domain]*n)

    activations = np.concatenate(all_acts, axis=0)
    input_ids   = np.concatenate(all_ids,  axis=0)
    return activations, input_ids, tokenizer, dirs


def extract_activations(layer_idx=8, cache_path="activations_cache.npy",
                        tokens_cache_path="tokens_cache.npy", max_length=48):
    if os.path.exists(cache_path) and os.path.exists(tokens_cache_path):
        print(f"  Loading cached activations from {cache_path}")
        return np.load(cache_path), np.load(tokens_cache_path)

    if USE_PRETRAINED:
        import torch
        from transformers import GPT2Model, GPT2Tokenizer
        print("  Loading pretrained GPT-2 small (HuggingFace)...")
        tok = GPT2Tokenizer.from_pretrained('gpt2')
        model = GPT2Model.from_pretrained('gpt2'); model.eval()
        captured = {}
        h = model.h[layer_idx].register_forward_hook(
            lambda m,i,o: captured.update({'a': o[0].detach().cpu()}))
        all_acts, all_ids = [], []
        with torch.no_grad():
            for _, text in CORPUS:
                toks = tok(text, return_tensors='pt', max_length=max_length, truncation=True)
                model(**toks)
                all_acts.append(captured['a'].squeeze(0).numpy())
                all_ids.append(toks['input_ids'].squeeze(0).numpy())
        h.remove()
        activations   = np.concatenate(all_acts, axis=0).astype(np.float32)
        input_ids_arr = np.concatenate(all_ids,  axis=0)
    else:
        print("  Generating structured synthetic activations (GPT-2 equivalent architecture)...")
        activations, input_ids_arr, _, _ = generate_structured_activations()
        print(f"  Generated {len(activations):,} token activations with domain structure")

    np.save(cache_path,        activations)
    np.save(tokens_cache_path, input_ids_arr)
    return activations, input_ids_arr


def get_tokenizer():
    if USE_PRETRAINED:
        from transformers import GPT2Tokenizer
        return GPT2Tokenizer.from_pretrained('gpt2')
    return SimpleTokenizer(CORPUS)
