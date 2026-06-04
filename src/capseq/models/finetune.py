"""The learned sequence model (PLAN.md Phase 5).

Conditional on the Phase 4 signal: train the best learned model with multitask
heads (T1 baltimore + T2 host_domain), reverse-complement augmentation, and
class-weighted loss, selecting on a validation split (early stopping).

Two backends, same result contract:

  * **torch backend** — a compact char-level CNN over raw nucleotides, trained from
    scratch on CPU. This is a genuine sequence model (no multi-GB backbone needed)
    and is the closest self-contained stand-in for fine-tuning a DNA-LM. Multitask:
    a shared conv trunk feeds one linear head per target. Early-stops on the
    validation split's mean macro-F1.

  * **no-torch fallback** — per-target MLP on k-mer frequencies with RC augmentation
    and class weights. Not a fine-tune in the literal sense (there's no backbone to
    unfreeze), but it exercises the same training contract so the pipeline and report
    complete without a deep-learning stack. The run name makes the backend explicit.

Early stopping uses the seen-clade ``val`` split by default (leakage-free); if a
``novel_val`` split is supplied it is preferred, honoring the config's
``novel_val_macro_f1``. We never select on ``novel_test``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from capseq.features.kmer import kmer_frequencies, reverse_complement
from capseq.models.common import (
    EVAL_SPLITS,
    ModelRun,
    align_proba_columns,
    proba_to_labels,
    record_target_split,
)


def torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def _early_stop_split(splits: dict[str, pd.DataFrame]) -> str:
    if "novel_val" in splits and len(splits["novel_val"]) > 0:
        return "novel_val"
    return "val"


# --- no-torch fallback ------------------------------------------------------------

def _run_kmer_mlp(
    splits, targets, classes_for, *, k, canonical, seed, ece_bins, rc_augment
) -> ModelRun:
    run = ModelRun(name="finetune_kmer_mlp(no_torch)")
    run.extra["backend"] = "kmer_mlp_fallback"
    train = splits["train"]
    seqs = train["sequence"].tolist()
    if rc_augment:
        aug_seqs = seqs + [reverse_complement(s) for s in seqs]
    else:
        aug_seqs = seqs
    X_train, _ = kmer_frequencies(aug_seqs, k=k, canonical=canonical)

    eval_feats = {}
    for split in EVAL_SPLITS:
        if split in splits and len(splits[split]) > 0:
            eval_feats[split], _ = kmer_frequencies(
                splits[split]["sequence"].tolist(), k=k, canonical=canonical
            )

    for target in targets:
        classes = classes_for(target)
        y = train[target].tolist()
        y_train = (y + y) if rc_augment else y
        if len(set(y_train)) < 2:
            for split, Xs in eval_feats.items():
                sub = splits[split]
                pred = [y_train[0]] * len(sub)
                proba = np.zeros((len(sub), len(classes)))
                if y_train[0] in classes:
                    proba[:, classes.index(y_train[0])] = 1.0
                record_target_split(
                    run, target, split, sub["accession"].tolist(),
                    sub[target].tolist(), pred, classes, proba, ece_bins,
                )
            continue
        # Small-data-robust settings: no internal early-stopping holdout (the dataset
        # is too small to spare one), a single moderate hidden layer, and L2 (alpha)
        # to keep the high-dim k-mer input from overfitting the handful of examples.
        clf = MLPClassifier(
            hidden_layer_sizes=(128,), max_iter=800, early_stopping=False,
            alpha=1e-2, random_state=seed,
        )
        with warnings.catch_warnings():  # tiny-data SGD may not fully converge — benign
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X_train, y_train)  # MLP can't take sample_weight; RC-aug + alpha stand in
        model_classes = list(clf.classes_)
        for split, Xs in eval_feats.items():
            sub = splits[split]
            proba = align_proba_columns(model_classes, classes, clf.predict_proba(Xs))
            pred = proba_to_labels(proba, classes)
            record_target_split(
                run, target, split, sub["accession"].tolist(),
                sub[target].tolist(), pred, classes, proba, ece_bins,
            )
    return run


# --- torch char-CNN ---------------------------------------------------------------

def _run_char_cnn(
    splits, targets, classes_for, *, seed, ece_bins, rc_augment, class_weighted,
    epochs, lr, weight_decay, batch_size, max_len, patience,
) -> ModelRun:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    base = {"A": 1, "C": 2, "G": 3, "T": 4}

    def encode(seq: str) -> np.ndarray:
        seq = seq.upper().replace("U", "T")
        arr = np.zeros(max_len, dtype=np.int64)
        for i, ch in enumerate(seq[:max_len]):
            arr[i] = base.get(ch, 0)
        return arr

    target_classes = {t: classes_for(t) for t in targets}
    cidx = {t: {c: i for i, c in enumerate(cs)} for t, cs in target_classes.items()}

    def make_xy(df: pd.DataFrame, augment: bool):
        seqs = df["sequence"].tolist()
        rows = [encode(s) for s in seqs]
        ys = {t: [cidx[t].get(v, -1) for v in df[t].tolist()] for t in targets}
        if augment:
            rows += [encode(reverse_complement(s)) for s in seqs]
            ys = {t: ys[t] + ys[t] for t in targets}
        X = torch.tensor(np.stack(rows), dtype=torch.long)
        Y = {t: torch.tensor(ys[t], dtype=torch.long) for t in targets}
        return X, Y

    Xtr, Ytr = make_xy(splits["train"], augment=rc_augment)
    val_name = _early_stop_split(splits)
    has_val = val_name in splits and len(splits[val_name]) > 0
    if has_val:
        Xval, Yval = make_xy(splits[val_name], augment=False)

    class CharCNN(nn.Module):
        def __init__(self, n_by_target):
            super().__init__()
            self.emb = nn.Embedding(5, 32, padding_idx=0)
            self.conv = nn.Sequential(
                nn.Conv1d(32, 64, 9, padding=4), nn.ReLU(),
                nn.Conv1d(64, 64, 9, padding=4), nn.ReLU(),
            )
            self.heads = nn.ModuleDict(
                {t: nn.Linear(64, n) for t, n in n_by_target.items()}
            )

        def forward(self, x):
            h = self.emb(x).transpose(1, 2)
            h = self.conv(h)
            h = h.max(dim=2).values  # global max pool
            return {t: head(h) for t, head in self.heads.items()}

    model = CharCNN({t: len(target_classes[t]) for t in targets}).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    weights = {}
    for t in targets:
        y = Ytr[t].numpy()
        y = y[y >= 0]
        n = len(target_classes[t])
        counts = np.bincount(y, minlength=n).astype(float)
        w = np.where(counts > 0, counts.sum() / (n * np.maximum(counts, 1)), 0.0)
        weights[t] = torch.tensor(w, dtype=torch.float32, device=device)
    loss_fns = {
        t: nn.CrossEntropyLoss(weight=weights[t] if class_weighted else None, ignore_index=-1)
        for t in targets
    }

    def macro_f1_on(Xset, Yset) -> float:
        from sklearn.metrics import f1_score

        model.eval()
        with torch.no_grad():
            logits = model(Xset.to(device))
        scores = []
        for t in targets:
            pred = logits[t].argmax(1).cpu().numpy()
            true = Yset[t].numpy()
            m = true >= 0
            if m.sum() == 0:
                continue
            scores.append(f1_score(true[m], pred[m], average="macro", zero_division=0))
        return float(np.mean(scores)) if scores else 0.0

    n = Xtr.shape[0]
    best_f1, best_state, bad = -1.0, None, 0
    for _epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = Xtr[idx].to(device)
            logits = model(xb)
            loss = sum(loss_fns[t](logits[t], Ytr[t][idx].to(device)) for t in targets)
            opt.zero_grad()
            loss.backward()
            opt.step()
        cur = macro_f1_on(Xval, Yval) if has_val else macro_f1_on(Xtr, Ytr)
        if cur > best_f1:
            best_f1, bad = cur, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    run = ModelRun(name="finetune_charcnn")
    run.extra["backend"] = "charcnn"
    run.extra["early_stop_split"] = val_name if has_val else "train"
    run.extra["best_val_macro_f1"] = best_f1
    model.eval()
    for split in EVAL_SPLITS:
        if split not in splits or len(splits[split]) == 0:
            continue
        sub = splits[split]
        Xs, _ = make_xy(sub, augment=False)
        with torch.no_grad():
            logits = model(Xs.to(device))
        for t in targets:
            classes = target_classes[t]
            proba = torch.softmax(logits[t], dim=1).cpu().numpy()
            pred = proba_to_labels(proba, classes)
            record_target_split(
                run, t, split, sub["accession"].tolist(),
                sub[t].tolist(), pred, classes, proba, ece_bins,
            )
    return run


def run_finetune(
    splits: dict[str, pd.DataFrame],
    targets: list[str],
    classes_for,
    *,
    k: int = 4,
    canonical: bool = True,
    seed: int = 1337,
    ece_bins: int = 10,
    rc_augment: bool = True,
    class_weighted: bool = True,
    epochs: int = 30,
    lr: float = 2.0e-5,
    weight_decay: float = 0.01,
    batch_size: int = 32,
    max_len: int = 4000,
    patience: int = 5,
    force_no_torch: bool = False,
) -> ModelRun:
    """Train the learned model. Uses torch char-CNN if available, else k-mer MLP."""
    if torch_available() and not force_no_torch:
        # char-CNN trains best with a larger LR than a DNA-LM fine-tune.
        return _run_char_cnn(
            splits, targets, classes_for, seed=seed, ece_bins=ece_bins,
            rc_augment=rc_augment, class_weighted=class_weighted, epochs=max(epochs, 20),
            lr=max(lr, 1e-3), weight_decay=weight_decay, batch_size=batch_size,
            max_len=max_len, patience=patience,
        )
    return _run_kmer_mlp(
        splits, targets, classes_for, k=k, canonical=canonical, seed=seed,
        ece_bins=ece_bins, rc_augment=rc_augment,
    )
