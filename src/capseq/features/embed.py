"""Frozen DNA-LM embeddings, cached (PLAN.md Phase 4).

Mean/CLS/max-pooled embeddings from a frozen DNA language model (DNABERT-2 by
default). Embeddings are cached to ``data/cache`` keyed by accession + backbone
config so the probe never recomputes them.

Two backends, same interface:

  * **transformers backend** — real DNABERT-2 / Nucleotide Transformer when
    ``torch`` + ``transformers`` are installed and the weights are reachable.
  * **fallback backend** — a deterministic random projection of high-k k-mer
    counts (a fixed "frozen featurizer"). It is *not* a language model and carries
    no information beyond k-mer composition; its job is purely to let Phase 4 run
    end-to-end on CPU with no downloads. When the probe is built on the fallback,
    the Phase 4 decision is expected to read "no signal beyond k-mers — get a real
    backbone", which is the honest outcome, not a bug.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from capseq.features.kmer import kmer_frequencies


def backbone_available(name: str) -> bool:
    if name == "fallback":
        return False
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except Exception:
        return False


def _cache_key(accessions: list[str], backbone: str, pooling: str, max_tokens: int) -> str:
    h = hashlib.sha256()
    h.update(f"{backbone}|{pooling}|{max_tokens}|".encode())
    for a in accessions:
        h.update(a.encode())
        h.update(b"\x00")
    return h.hexdigest()[:16]


# --- fallback featurizer ----------------------------------------------------------

def _fallback_embeddings(sequences: list[str], dim: int = 256, kmer_k: int = 6,
                         seed: int = 1337) -> np.ndarray:
    """Deterministic random projection of canonical k-mer frequencies → dim."""
    X, vocab = kmer_frequencies(sequences, k=kmer_k, canonical=True)
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((len(vocab), dim)).astype(np.float32) / np.sqrt(len(vocab))
    emb = X @ proj
    # light nonlinearity + L2 norm so it behaves a bit like a pooled hidden state
    emb = np.tanh(emb)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (emb / norms).astype(np.float32)


# --- transformers backend ---------------------------------------------------------

def _transformer_embeddings(
    sequences: list[str], hf_id: str, pooling: str, max_tokens: int, batch_size: int = 8
) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    model = AutoModel.from_pretrained(hf_id, trust_remote_code=True)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    out = []
    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i : i + batch_size]
            enc = tok(
                batch, return_tensors="pt", padding=True, truncation=True,
                max_length=max_tokens,
            ).to(device)
            hidden = model(**enc)[0]  # [B, T, H]
            mask = enc["attention_mask"].unsqueeze(-1).float()
            if pooling == "cls":
                pooled = hidden[:, 0]
            elif pooling == "max":
                hidden = hidden.masked_fill(mask == 0, float("-inf"))
                pooled = hidden.max(dim=1).values
            else:  # mean
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            out.append(pooled.cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


# --- public API -------------------------------------------------------------------

def embed_sequences(
    accessions: list[str],
    sequences: list[str],
    *,
    backbone: str = "dnabert2",
    hf_id: str = "zhihan1996/DNABERT-2-117M",
    pooling: str = "mean",
    max_tokens: int = 512,
    cache_dir: str | Path | None = None,
    seed: int = 1337,
    force_fallback: bool = False,
) -> tuple[np.ndarray, str]:
    """Return (embeddings [n, d], backend_used). Caches by accession+config."""
    use_real = (not force_fallback) and backbone_available(backbone)
    backend = backbone if use_real else "fallback"

    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = _cache_key(accessions, backend, pooling, max_tokens)
        cache_path = cache_dir / f"emb_{backend}_{key}.npz"
        if cache_path.exists():
            data = np.load(cache_path, allow_pickle=True)
            if list(data["accessions"]) == list(accessions):
                return data["emb"].astype(np.float32), backend

    if use_real:
        emb = _transformer_embeddings(sequences, hf_id, pooling, max_tokens)
    else:
        emb = _fallback_embeddings(sequences, seed=seed)

    if cache_path is not None:
        np.savez(cache_path, emb=emb, accessions=np.array(accessions, dtype=object))
    return emb, backend
