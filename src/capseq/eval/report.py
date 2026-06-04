"""Report + verdict generation (PLAN.md Phase 6 — the deliverable).

Builds ``reports/VERDICT.md``: the side-by-side (baselines | probe | fine-tune) ×
(seen-clade | novel-clade) macro-F1 table, per-class F1, confusion matrices,
calibration (ECE), and the explicit Yes/No answer to the decisive question:

    On viral families entirely absent from training, does the learned model beat
    the strongest lookup baseline at predicting Baltimore class and host domain?
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from capseq.models.common import ModelRun

LOOKUP_NAME = "lookup_nearest"


def _fmt(x) -> str:
    return "—" if x is None else f"{x:.3f}"


def _slug(s: str) -> str:
    """Filesystem/markdown-safe slug (model names may contain parens, e.g. '(no_torch)')."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def _novel(run: ModelRun, target: str, key="macro_f1"):
    return run.metrics.get(target, {}).get("novel_test", {}).get(key)


def _seen(run: ModelRun, target: str, key="macro_f1"):
    return run.metrics.get(target, {}).get("seen_test", {}).get(key)


def decide(
    learned: ModelRun, lookup: ModelRun, targets: list[str], margin: float = 0.05
) -> dict:
    """The decisive question, per target and overall.

    The headline Yes/No is anchored on the **primary** target (Baltimore class — T1,
    designated "Primary" in PLAN.md) and requires a margin ``> margin`` ("large enough
    to matter"), so a YES is a real claim and not a within-noise win on a secondary
    target. Every target's delta and a win/tie/loss verdict are still reported, plus
    an ``all_targets_win`` flag for the stricter reading.
    """
    primary = "baltimore" if "baltimore" in targets else targets[0]
    per_target = []
    wins = 0
    counted = 0
    primary_win = False
    for t in targets:
        lf = _novel(learned, t)
        bf = _novel(lookup, t)
        delta = None if (lf is None or bf is None) else (lf - bf)
        if delta is None:
            verdict = "n/a"
        elif delta > margin:
            verdict = "win"
        elif delta < -margin:
            verdict = "loss"
        else:
            verdict = "tie"
        if delta is not None:
            counted += 1
            wins += int(verdict == "win")
        if t == primary:
            primary_win = verdict == "win"
        per_target.append({
            "target": t,
            "primary": t == primary,
            "learned_novel_macro_f1": lf,
            "lookup_novel_macro_f1": bf,
            "delta": None if delta is None else round(delta, 4),
            "verdict": verdict,
            "learned_beats_lookup": verdict == "win",
        })
    return {
        "question": (
            "On viral families entirely absent from training, does the learned model "
            "beat the strongest lookup baseline at predicting Baltimore class (primary) "
            "and host domain, by a margin large enough to matter?"
        ),
        "answer": "YES" if primary_win else "NO",
        "primary_target": primary,
        "margin_required": margin,
        "all_targets_win": counted > 0 and wins == counted,
        "per_target": per_target,
        "learned_model": learned.name,
        "lookup_model": lookup.name,
    }


def _headline_table(runs: dict[str, ModelRun], targets: list[str]) -> str:
    lines = []
    for t in targets:
        lines.append(f"\n#### Target: `{t}`\n")
        lines.append("| Model | seen-clade macro-F1 | novel-clade macro-F1 | seen bal-acc | novel bal-acc | novel ECE |")
        lines.append("|---|---|---|---|---|---|")
        for name, run in runs.items():
            lines.append(
                f"| {name} | {_fmt(_seen(run, t))} | {_fmt(_novel(run, t))} | "
                f"{_fmt(_seen(run, t, 'balanced_accuracy'))} | "
                f"{_fmt(_novel(run, t, 'balanced_accuracy'))} | "
                f"{_fmt(_novel(run, t, 'ece'))} |"
            )
    return "\n".join(lines)


def _per_class_table(run: ModelRun, target: str, split: str) -> str:
    node = run.metrics.get(target, {}).get(split, {})
    pc = node.get("per_class")
    if not pc:
        return "_(no data)_"
    lines = ["| class | precision | recall | f1 | support |", "|---|---|---|---|---|"]
    for c, m in pc.items():
        lines.append(
            f"| {c} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |"
        )
    return "\n".join(lines)


def _plot_headline(runs: dict[str, ModelRun], targets: list[str], out_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    names = list(runs.keys())
    fig, axes = plt.subplots(1, len(targets), figsize=(6 * len(targets), 4), squeeze=False)
    for ci, t in enumerate(targets):
        ax = axes[0][ci]
        seen = [(_seen(runs[n], t) or 0.0) for n in names]
        novel = [(_novel(runs[n], t) or 0.0) for n in names]
        x = np.arange(len(names))
        ax.bar(x - 0.2, seen, 0.4, label="seen-clade")
        ax.bar(x + 0.2, novel, 0.4, label="novel-clade")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("macro-F1")
        ax.set_title(f"{t}: seen vs novel")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


def _plot_confusion(run: ModelRun, target: str, split: str, out_path: Path) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    node = run.metrics.get(target, {}).get(split, {})
    cm = node.get("confusion_matrix")
    classes = node.get("classes")
    if not cm or not classes:
        return False
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(1.0 + 0.7 * len(classes), 1.0 + 0.7 * len(classes)))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{run.name} · {target} · {split}", fontsize=8)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


def build_verdict(
    runs: dict[str, ModelRun],
    targets: list[str],
    reports_dir: str | Path,
    *,
    learned_name: str,
    lookup_name: str = LOOKUP_NAME,
    phase4_decision: dict | None = None,
    margin: float = 0.05,
    context: dict | None = None,
    data_source: str = "unknown",
) -> Path:
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # baselines.json (machine-readable, all runs).
    baselines_json = {name: run.to_json() for name, run in runs.items()}
    (reports_dir / "baselines.json").write_text(json.dumps(baselines_json, indent=2))

    learned = runs.get(learned_name)
    lookup = runs.get(lookup_name)
    decision = decide(learned, lookup, targets, margin=margin) if (learned and lookup) else None
    if decision:
        (reports_dir / "verdict.json").write_text(json.dumps(decision, indent=2))

    headline_png = reports_dir / "headline_macro_f1.png"
    has_plot = _plot_headline(runs, targets, headline_png)

    # Confusion matrices for the learned model on both test sets.
    cm_imgs = []
    if learned:
        for t in targets:
            for split in ["seen_test", "novel_test"]:
                p = reports_dir / f"cm_{_slug(learned_name)}_{_slug(t)}_{split}.png"
                if _plot_confusion(learned, t, split, p):
                    cm_imgs.append((t, split, p.name))

    md = []
    md.append("# VERDICT — capseq POC\n")
    md.append("> Does a *learned* model predict viral capabilities on **unseen clades** "
              "better than copying the nearest known relative?\n")
    if data_source == "synthetic":
        md.append(
            "\n> ⚠️ **SYNTHETIC SMOKE TEST.** These numbers come from the generated "
            "fixture (`capseq run-all`), not real genomes. They validate that the "
            "*pipeline* runs end-to-end and can detect the intended effect — they are "
            "**not** a scientific result. Run `capseq download` → the real pipeline for "
            "the real verdict.\n"
        )
    if context:
        md.append("\n**Run context**\n")
        for k, v in context.items():
            md.append(f"- {k}: `{v}`")
        md.append("")

    if decision:
        emoji = {"win": "✅ win", "loss": "❌ loss", "tie": "➖ tie", "n/a": "n/a"}
        md.append("\n## Decisive question\n")
        md.append(f"> {decision['question']}\n")
        md.append(f"### Answer: **{decision['answer']}**\n")
        md.append(
            f"Anchored on the primary target **`{decision['primary_target']}`**, "
            f"margin to matter = `{decision['margin_required']}`. "
            f"All targets win: **{decision['all_targets_win']}**.\n"
        )
        md.append(f"Learned model: `{decision['learned_model']}` · "
                  f"Lookup baseline: `{decision['lookup_model']}`\n")
        md.append("| target | | learned novel-F1 | lookup novel-F1 | Δ (learned−lookup) | verdict |")
        md.append("|---|---|---|---|---|---|")
        for r in decision["per_target"]:
            star = "★ primary" if r.get("primary") else ""
            md.append(
                f"| {r['target']} | {star} | {_fmt(r['learned_novel_macro_f1'])} | "
                f"{_fmt(r['lookup_novel_macro_f1'])} | {_fmt(r['delta'])} | "
                f"{emoji.get(r['verdict'], r['verdict'])} |"
            )
        md.append("\n_The headline number is the **novel-clade** column: in-distribution "
                  "(seen-clade) performance is expected to favor lookup and is not the test._\n")

    md.append("\n## Headline: macro-F1 by model × split\n")
    md.append(_headline_table(runs, targets))
    if has_plot:
        md.append(f"\n![headline]({headline_png.name})\n")

    if phase4_decision:
        md.append("\n## Phase 4 decision gate (probe vs k-mer baseline, novel-clade)\n")
        md.append(f"- Backend: `{phase4_decision.get('backend')}`")
        md.append(f"- Recommendation: **{phase4_decision.get('recommendation')}**")
        md.append("\n| target | probe novel-F1 | baseline novel-F1 | probe wins? |")
        md.append("|---|---|---|---|")
        for r in phase4_decision.get("per_target", []):
            md.append(
                f"| {r['target']} | {_fmt(r['probe_novel_macro_f1'])} | "
                f"{_fmt(r['baseline_novel_macro_f1'])} | "
                f"{'✅' if r['probe_beats_baseline'] else '❌'} |"
            )
        md.append(f"\n> {phase4_decision.get('note', '')}\n")

    if learned:
        md.append(f"\n## Per-class F1 — learned model (`{learned_name}`)\n")
        for t in targets:
            md.append(f"\n**{t} · novel-clade**\n")
            md.append(_per_class_table(learned, t, "novel_test"))
            md.append(f"\n**{t} · seen-clade**\n")
            md.append(_per_class_table(learned, t, "seen_test"))
        if cm_imgs:
            md.append("\n## Confusion matrices (learned model)\n")
            for t, split, fname in cm_imgs:
                md.append(f"\n**{t} · {split}**\n\n![{fname}]({fname})\n")

    md.append("\n---\n")
    md.append("_Generated by `capseq report`. Numbers above are the source of truth; "
              "this file is regenerated, not hand-edited._\n")

    verdict_path = reports_dir / "VERDICT.md"
    verdict_path.write_text("\n".join(md))
    return verdict_path
