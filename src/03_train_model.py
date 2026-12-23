"""Featurise, cross-validate and fit the final classifier.

Reads data/leishmania_potency_training.csv, writes results/model_performance.csv
and the fitted model to results/leishmania_rf_model.pkl.
"""
import os, pickle
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")
RESULTS = os.path.join(HERE, "..", "results")

FP_RADIUS, FP_BITS = 2, 2048
ACTIVE_CUT = 6.0          # pChEMBL; stronger than miltefosine
SPECIES, STAGE = "Leishmania donovani", "amastigote"
DESC_ORDER = ["MolWt", "MolLogP", "TPSA", "HBD", "HBA", "RotB", "Rings",
              "FractionCSP3", "HeavyAtoms"]

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)


def descriptors(mol):
    return np.array([
        Descriptors.MolWt(mol), Descriptors.MolLogP(mol), Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol), Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol), rdMolDescriptors.CalcNumRings(mol),
        Descriptors.FractionCSP3(mol), Descriptors.HeavyAtomCount(mol),
    ], dtype=np.float32)


def featurise(smiles):
    """Return the feature vector for one SMILES, or None if it will not parse."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fp = _gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    return np.concatenate([fp, descriptors(mol)])


def scaffold_of(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "UNPARSED"
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        scaffold = ""
    return scaffold or "ACYCLIC"


def enrichment(y_true, scores, fraction):
    k = max(1, int(round(fraction * len(y_true))))
    top = np.argsort(-scores)[:k]
    return y_true[top].mean() / y_true.mean()


def ci95(values):
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return v.mean(), 0.0
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return v.mean(), half


def make_model(kind, seed=0):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                      class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=seed)
    return LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced")


def cross_validate(X, y, splitter, groups, kind):
    rows = []
    iterator = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for train_idx, test_idx in iterator:
        clf = make_model(kind)
        clf.fit(X[train_idx], y[train_idx])
        scores = clf.predict_proba(X[test_idx])[:, 1]
        y_test = y[test_idx]
        if y_test.sum() == 0:
            continue
        rows.append({
            "roc": roc_auc_score(y_test, scores),
            "pr": average_precision_score(y_test, scores),
            "ef1": enrichment(y_test, scores, 0.01),
            "ef5": enrichment(y_test, scores, 0.05),
        })
    return pd.DataFrame(rows)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    df = pd.read_csv(os.path.join(DATA, "leishmania_potency_training.csv"))
    df = df[(df.species == SPECIES) & (df.stage == STAGE)].copy()

    features, labels, scaffolds = [], [], []
    for row in df.itertuples():
        vector = featurise(row.smiles)
        if vector is None:
            continue
        features.append(vector)
        labels.append(int(row.pchembl >= ACTIVE_CUT))
        scaffolds.append(scaffold_of(row.smiles))
    X = np.vstack(features)
    y = np.array(labels)
    groups = np.array(scaffolds)
    print(f"{len(y)} molecules, {y.sum()} active ({100 * y.mean():.1f}%), "
          f"{len(set(groups))} distinct scaffolds")

    summary = []
    splits = [
        ("scaffold", GroupKFold(n_splits=5), groups),
        ("random", StratifiedKFold(5, shuffle=True, random_state=0), None),
    ]
    for split_name, splitter, group_arg in splits:
        for kind in ("rf", "logreg"):
            res = cross_validate(X, y, splitter, group_arg, kind)
            roc, roc_ci = ci95(res.roc)
            pr, pr_ci = ci95(res.pr)
            print(f"{split_name:9s} {kind:7s} ROC {roc:.3f}+/-{roc_ci:.3f}  "
                  f"PR {pr:.3f}+/-{pr_ci:.3f}  EF1% {res.ef1.mean():.1f}")
            summary.append({"split": split_name, "model": kind, "roc_auc": roc,
                            "roc_ci95": roc_ci, "pr_auc": pr, "pr_ci95": pr_ci,
                            "ef_1pct": res.ef1.mean(), "ef_5pct": res.ef5.mean()})
    pd.DataFrame(summary).to_csv(os.path.join(RESULTS, "model_performance.csv"), index=False)

    final = RandomForestClassifier(n_estimators=1000, min_samples_leaf=2,
                                   class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=0).fit(X, y)
    with open(os.path.join(RESULTS, "leishmania_rf_model.pkl"), "wb") as fh:
        pickle.dump({"model": final, "fp_radius": FP_RADIUS, "fp_bits": FP_BITS,
                     "desc_order": DESC_ORDER, "active_cut": ACTIVE_CUT,
                     "label": f"pChEMBL>={ACTIVE_CUT} vs {SPECIES} {STAGE}s",
                     "n_train": int(len(y)), "n_active": int(y.sum())}, fh)
    print("final model written to results/leishmania_rf_model.pkl")


if __name__ == "__main__":
    main()
