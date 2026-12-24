"""Redraw every figure in results/ from the files the other scripts write.

No figure is drawn from numbers typed by hand: each panel reads a file and
labels itself from what it computes. Run after 03 (and after 04 for figure 3):

    python src/07_figures.py

Inputs, and the script that writes each:
    data/leishmania_potency_training.csv     02_build_dataset.py
    results/oof_predictions.csv              03_train_model.py
    results/model_performance.csv            03_train_model.py
    results/coconut_scores.csv               04_screen_coconut.py
    results/coconut_top_candidates.csv       04_screen_coconut.py

A figure whose inputs are absent is skipped with a message naming the script
that produces them.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")

SPECIES = "Leishmania donovani"
STAGE = "amastigote"
ACTIVE_CUT = 6.0

FOCAL = "#1F6F8B"
MUTED = "#B9C6CC"
META = "#6B6B6B"

PAGE_WIDTH_IN = 7.2
BASE, SMALL, TICK = 10, 9, 8   # smallest stays above the 7 pt floor at page width


def apply_style():
    """House style, set explicitly so the script stands alone."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE,
        "legend.fontsize": SMALL, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
        "axes.titlelocation": "left", "axes.titleweight": "regular",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "axes.grid": False,
    })


def panel_letter(ax, letter):
    ax.text(-0.18, 1.02, letter, transform=ax.transAxes,
            fontsize=BASE + 1, fontweight="bold", va="bottom", ha="left")


def enrichment_curve(y_true, scores, fractions):
    """Share of actives among the top-ranked fraction, for each fraction."""
    order = np.argsort(-scores)
    ranked = np.asarray(y_true)[order]
    out = []
    for f in fractions:
        k = max(1, int(round(f * len(ranked))))
        out.append(ranked[:k].mean())
    return np.array(out)


# ---------------------------------------------------------------- figure 1
def figure_data_audit():
    path = os.path.join(DATA, "leishmania_potency_training.csv")
    if not os.path.exists(path):
        print("skip data audit: run src/02_build_dataset.py first")
        return
    df = pd.read_csv(path)
    counts = (df.groupby(["species", "stage"]).size().unstack(fill_value=0))
    for col in ("amastigote", "promastigote"):
        if col not in counts:
            counts[col] = 0
    counts = counts.loc[counts.sum(axis=1).sort_values().index]
    block = df[(df.species == SPECIES) & (df.stage == STAGE)]

    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 3.1),
                             layout="constrained")
    ax = axes[0]
    y = np.arange(len(counts))
    ax.barh(y + 0.19, counts["amastigote"], height=0.36, color=FOCAL,
            label="amastigote")
    ax.barh(y - 0.19, counts["promastigote"], height=0.36, color=MUTED,
            label="promastigote")
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace("Leishmania", "L.") for s in counts.index],
                       fontstyle="italic")
    ax.set_xlabel("Usable dose-response measurements")
    ax.set_title(f"{SPECIES.replace('Leishmania', 'L.')} {STAGE}s dominate the data")
    ax.legend(loc="lower right")
    ax.margins(x=0.04)
    panel_letter(ax, "a")

    ax = axes[1]
    ax.hist(block.pchembl, bins=24, color=FOCAL)
    ax.axvline(ACTIVE_CUT, color=META, linestyle="--", linewidth=1)
    ax.text(ACTIVE_CUT + 0.08, ax.get_ylim()[1] * 0.95, "1 \u00b5M",
            color=META, fontsize=SMALL, va="top")
    ax.set_xlabel("pChEMBL ($-\\log_{10}$ IC$_{50}$/EC$_{50}$)")
    ax.set_ylabel("Molecules")
    share = 100 * (block.pchembl >= ACTIVE_CUT).mean()
    ax.set_title(f"{share:.1f}% of the training block reaches 1 \u00b5M")
    ax.margins(x=0.04)
    panel_letter(ax, "b")

    out = os.path.join(RESULTS, "leishmania_data_audit.png")
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}  ({len(block):,} molecules in the training block, "
          f"{share:.1f}% active)")


# ---------------------------------------------------------------- figure 2
def figure_model_performance():
    oof_path = os.path.join(RESULTS, "oof_predictions.csv")
    perf_path = os.path.join(RESULTS, "model_performance.csv")
    if not (os.path.exists(oof_path) and os.path.exists(perf_path)):
        print("skip model performance: run src/03_train_model.py first")
        return
    from sklearn.metrics import roc_curve, roc_auc_score
    oof = pd.read_csv(oof_path)
    perf = pd.read_csv(perf_path).set_index(["split", "model"])

    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 3.1),
                             layout="constrained")
    ax = axes[0]
    styles = {"scaffold": (FOCAL, "-"), "random": (MUTED, "--")}
    for split, (colour, dash) in styles.items():
        sub = oof[(oof.split == split) & (oof.model == "rf")]
        fpr, tpr, _ = roc_curve(sub.y_true, sub.score)
        # the curve pools the held-out folds, so the AUC shown is the pooled one;
        # the fold mean in model_performance.csv is a different statistic.
        auc = roc_auc_score(sub.y_true, sub.score)
        ax.plot(fpr, tpr, color=colour, linestyle=dash, linewidth=1.6,
                label=f"{split} split (pooled AUC {auc:.3f})")
    ax.plot([0, 1], [0, 1], color=META, linestyle=":", linewidth=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Most of the signal survives a scaffold split")
    ax.legend(loc="lower right")
    ax.margins(0.04)
    panel_letter(ax, "a")

    ax = axes[1]
    fractions = np.linspace(0.01, 0.5, 50)
    for split, (colour, dash) in styles.items():
        sub = oof[(oof.split == split) & (oof.model == "rf")]
        curve = 100 * enrichment_curve(sub.y_true.values, sub.score.values, fractions)
        ax.plot(100 * fractions, curve, color=colour, linestyle=dash,
                linewidth=1.6, label=f"{split} split")
    base = 100 * oof[(oof.split == "scaffold") & (oof.model == "rf")].y_true.mean()
    ax.axhline(base, color=META, linestyle="--", linewidth=1)
    ax.text(50, base + 1.5, f"random picking ({base:.1f}%)", color=META,
            fontsize=SMALL, ha="right", va="bottom")
    ax.set_xlabel("Top-ranked fraction screened (%)")
    ax.set_ylabel("Actives among picks (%)")
    sub = oof[(oof.split == "scaffold") & (oof.model == "rf")]
    top1 = 100 * enrichment_curve(sub.y_true.values, sub.score.values, [0.01])[0]
    ax.set_title(f"Top 1% of the scaffold-split ranking is {top1:.1f}% active")
    ax.legend(loc="upper right")
    ax.margins(0.04)
    panel_letter(ax, "b")

    out = os.path.join(RESULTS, "leishmania_model_performance.png")
    fig.savefig(out)
    plt.close(fig)
    auc_s = roc_auc_score(sub.y_true, sub.score)
    fold_mean = perf.loc[("scaffold", "rf"), "roc_auc"]
    print(f"wrote {out}  (scaffold split: pooled out-of-fold ROC-AUC {auc_s:.3f}, "
          f"mean over folds {fold_mean:.3f}; top 1% of the pooled ranking is "
          f"{top1:.1f}% active against a {base:.1f}% base rate)")


# ---------------------------------------------------------------- figure 3
def figure_screen():
    scores_path = os.path.join(RESULTS, "coconut_scores.csv")
    top_path = os.path.join(RESULTS, "coconut_top_candidates.csv")
    if not (os.path.exists(scores_path) and os.path.exists(top_path)):
        print("skip COCONUT screen: run src/04_screen_coconut.py first")
        return
    scores = pd.read_csv(scores_path, usecols=["score"])
    top = pd.read_csv(top_path)

    fig, axes = plt.subplots(1, 2, figsize=(PAGE_WIDTH_IN, 3.1),
                             layout="constrained")
    ax = axes[0]
    ax.hist(scores.score, bins=60, color=MUTED)
    ax.set_yscale("log")
    above = int((scores.score >= 0.5).sum())
    ax.axvline(0.5, color=FOCAL, linestyle="--", linewidth=1.2)
    ax.text(0.52, ax.get_ylim()[1] * 0.3, f"{above:,} above 0.5",
            color=FOCAL, fontsize=SMALL)
    ax.set_xlabel("Predicted probability of activity")
    ax.set_ylabel("Natural products")
    ax.set_title(f"{above:,} of {len(scores):,} clear the 0.5 cut")
    ax.margins(x=0.04)
    panel_letter(ax, "a")

    ax = axes[1]
    identical = top.max_tanimoto_to_train >= 0.9999
    ax.scatter(top.loc[~identical, "max_tanimoto_to_train"],
               top.loc[~identical, "score"], s=5, color=FOCAL, alpha=0.55,
               linewidths=0, label="not in training set")
    ax.scatter(top.loc[identical, "max_tanimoto_to_train"],
               top.loc[identical, "score"], s=14, facecolors="none",
               edgecolors=META, linewidths=0.7,
               label="already measured (Tanimoto 1.00)")
    ax.set_xlabel("Tanimoto similarity to nearest training molecule")
    ax.set_ylabel("Predicted probability")
    ax.set_title(f"{int(identical.sum())} of the top {len(top):,} are training molecules")
    ax.legend(loc="upper left")
    ax.margins(0.04)
    panel_letter(ax, "b")

    out = os.path.join(RESULTS, "coconut_virtual_screen.png")
    fig.savefig(out)
    plt.close(fig)
    top2000 = top.nlargest(2000, "score")
    id2000 = int((top2000.max_tanimoto_to_train >= 0.9999).sum())
    print(f"wrote {out}  ({above:,} of {len(scores):,} at or above 0.5; "
          f"already measured: {int(identical.sum())} of the top {len(top):,}, "
          f"{id2000} of the top 2,000)")


def main():
    apply_style()
    os.makedirs(RESULTS, exist_ok=True)
    figure_data_audit()
    figure_model_performance()
    figure_screen()


if __name__ == "__main__":
    main()
