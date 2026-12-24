"""Are the 'fatty alcohols' at the top of the ranking really polyacetylenes?

NPClassifier has no polyacetylene class, so a structural test is the only way
to find them: a conjugated diyne (C#C-C#C) is the falcarinol-type signature.
This script tests the ranking and the training block for it and writes
results/polyacetylene_analysis.csv.

    python src/08_polyacetylenes.py

Inputs: data/leishmania_potency_training.csv (02), and, for the ranking,
results/coconut_top_candidates.csv (04).
"""
import os
import pandas as pd
from rdkit import Chem, RDLogger

import importlib.util
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
RDLogger.DisableLog("rdApp.*")

SPECIES = "Leishmania donovani"
STAGE = "amastigote"
ACTIVE_CUT = 6.0
LONG_CHAIN = 10
DIYNE = Chem.MolFromSmarts("C#CC#C")


def has_diyne(smiles):
    if not isinstance(smiles, str):
        return False
    mol = Chem.MolFromSmiles(smiles)
    return bool(mol is not None and mol.HasSubstructMatch(DIYNE))


def longest_aliphatic_chain(mol):
    """Longest path through carbons that are neither aromatic nor in a ring."""
    idx = [a.GetIdx() for a in mol.GetAtoms()
           if a.GetSymbol() == "C" and not a.GetIsAromatic() and not a.IsInRing()]
    if not idx:
        return 0
    keep = set(idx)
    best = 0
    for start in idx:
        stack = [(start, {start})]
        while stack:
            node, seen = stack.pop()
            best = max(best, len(seen))
            for nb in mol.GetAtomWithIdx(node).GetNeighbors():
                j = nb.GetIdx()
                if j in keep and j not in seen:
                    stack.append((j, seen | {j}))
    return best


def main():
    rows = []

    train = pd.read_csv(os.path.join(DATA, "leishmania_potency_training.csv"))
    train = train[(train.species == SPECIES) & (train.stage == STAGE)].copy()
    train["diyne"] = train.smiles.map(has_diyne)
    train["chain"] = [longest_aliphatic_chain(Chem.MolFromSmiles(s))
                      if Chem.MolFromSmiles(s) else 0 for s in train.smiles]
    train["long"] = train.chain >= LONG_CHAIN
    train["active"] = train.pchembl >= ACTIVE_CUT

    for name, sub in (("training: conjugated diyne", train[train.diyne]),
                      ("training: everything else", train[~train.diyne]),
                      ("training: long chain, diyne", train[train.long & train.diyne]),
                      ("training: long chain, no diyne", train[train.long & ~train.diyne]),
                      ("training: short chain, no diyne", train[~train.long & ~train.diyne])):
        if len(sub):
            rows.append({"group": name, "molecules": len(sub),
                         "median_pchembl": round(sub.pchembl.median(), 2),
                         "pct_active": round(100 * sub.active.mean(), 1),
                         "min_chain": int(sub.chain.min()), "max_chain": int(sub.chain.max())})

    base = train.loc[~train.long & ~train.diyne, "active"].mean()
    print(f"conjugated diynes in the training block: {int(train.diyne.sum())} of {len(train)}")
    print(f"  median pChEMBL {train.loc[train.diyne, 'pchembl'].median():.2f}, "
          f"{100 * train.loc[train.diyne, 'active'].mean():.1f}% active")
    print(f"long chain without diynes vs short chain without diynes: "
          f"{train.loc[train.long & ~train.diyne, 'active'].mean() / base:.2f}-fold")

    top_path = os.path.join(RESULTS, "coconut_top_candidates.csv")
    if os.path.exists(top_path):
        top = pd.read_csv(top_path)
        top["diyne"] = top.canonical_smiles.map(has_diyne)
        for n in (200, 2000, 20000):
            sl = top.nlargest(min(n, len(top)), "score")
            rows.append({"group": f"ranking: top {n}", "molecules": len(sl),
                         "median_pchembl": "", "pct_active": "",
                         "min_chain": "", "max_chain": "",
                         "with_diyne": int(sl.diyne.sum()),
                         "pct_with_diyne": round(100 * sl.diyne.mean(), 1)})
            print(f"top {n:>6,} of the ranking: {int(sl.diyne.sum()):>4,} carry a conjugated "
                  f"diyne ({100 * sl.diyne.mean():.1f}%)")
        labels = (top.nlargest(200, "score")
                     .groupby([top.np_classifier_class.fillna("(unclassified)"), "diyne"])
                     .size().unstack(fill_value=0))
        labels.to_csv(os.path.join(RESULTS, "polyacetylene_labels_top200.csv"))
        print("wrote results/polyacetylene_labels_top200.csv")
        print("NPClassifier classes carrying the word 'acetylen' anywhere in the top "
              f"{len(top):,}: "
              f"{int(top.np_classifier_class.fillna('').str.contains('cetylen', case=False).sum())}")
    else:
        print("ranking not tested: run src/04_screen_coconut.py first")

    out = os.path.join(RESULTS, "polyacetylene_analysis.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
