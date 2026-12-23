"""Score a COCONUT release with the fitted model and rank it.

Usage:  python src/04_screen_coconut.py path/to/coconut_csv_lite.csv

COCONUT is not redistributed with this repository. Download a release from
https://coconut.naturalproducts.net/download and pass its CSV path.

Writes results/coconut_scores.csv (every molecule) and
results/coconut_top_candidates.csv (the top of the ranking, annotated with
similarity and Murcko scaffold overlap against the training set).
"""
import os, sys, time, pickle
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module
train = import_module("03_train_model")

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")
RESULTS = os.path.join(HERE, "..", "results")

CHUNK = 25_000
TOP_N = 20_000          # how many of the ranking to annotate in detail
NOVEL_TANIMOTO = 0.40   # below this counts as chemistry unlike the training set
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def score_library(csv_path, model):
    """Stream the library in chunks so memory stays flat."""
    ids, scores, failed = [], [], 0
    started = time.time()
    columns = ["identifier", "canonical_smiles"]
    for chunk in pd.read_csv(csv_path, usecols=columns, chunksize=CHUNK):
        vectors = [train.featurise(s) for s in chunk.canonical_smiles.fillna("")]
        ok = [i for i, v in enumerate(vectors) if v is not None]
        failed += len(vectors) - len(ok)
        if not ok:
            continue
        X = np.vstack([vectors[i] for i in ok])
        ids.extend(chunk["identifier"].values[ok])
        scores.extend(model.predict_proba(X)[:, 1])
        print(f"  {len(ids):,} scored  {time.time() - started:.0f}s", flush=True)
    print(f"unparsable structures: {failed}")
    return pd.DataFrame({"identifier": ids, "score": scores})


def training_reference():
    """Fingerprints and Murcko scaffolds of the training molecules."""
    df = pd.read_csv(os.path.join(DATA, "leishmania_potency_training.csv"))
    df = df[(df.species == train.SPECIES) & (df.stage == train.STAGE)]
    fps, ids, potencies, scaffolds = [], [], [], set()
    for row in df.itertuples():
        mol = Chem.MolFromSmiles(row.smiles)
        if mol is None:
            continue
        fps.append(_gen.GetFingerprint(mol))
        ids.append(row.molecule_chembl_id)
        potencies.append(row.pchembl)
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:
            scaffold = ""
        if scaffold:
            scaffolds.add(scaffold)
    return fps, ids, potencies, scaffolds


def annotate(candidates, fps, ids, potencies, scaffolds):
    """Nearest training neighbour and scaffold novelty for each candidate."""
    sims, nn_id, nn_pchembl, murcko = [], [], [], []
    for smiles in candidates.canonical_smiles.fillna(""):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            sims.append(np.nan); nn_id.append(None)
            nn_pchembl.append(np.nan); murcko.append("")
            continue
        similarity = np.array(DataStructs.BulkTanimotoSimilarity(_gen.GetFingerprint(mol), fps))
        best = int(similarity.argmax())
        sims.append(float(similarity[best]))
        nn_id.append(ids[best])
        nn_pchembl.append(potencies[best])
        try:
            murcko.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol))
        except Exception:
            murcko.append("")
    candidates = candidates.copy()
    candidates["max_tanimoto_to_train"] = sims
    candidates["nearest_train_id"] = nn_id
    candidates["nearest_train_pchembl"] = nn_pchembl
    candidates["murcko"] = murcko
    candidates["scaffold_in_train"] = candidates.murcko.isin(scaffolds)
    candidates["novel_chemistry"] = (
        ~candidates.scaffold_in_train
        & (candidates.max_tanimoto_to_train < NOVEL_TANIMOTO)
    )
    return candidates


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    coconut_csv = sys.argv[1]
    os.makedirs(RESULTS, exist_ok=True)

    with open(os.path.join(RESULTS, "leishmania_rf_model.pkl"), "rb") as fh:
        bundle = pickle.load(fh)
    model = bundle["model"]
    print("model:", bundle["label"], "| trained on", bundle["n_train"], "molecules")

    scored = score_library(coconut_csv, model)
    scored.to_csv(os.path.join(RESULTS, "coconut_scores.csv"), index=False)
    print(f"scored {len(scored):,} molecules; {(scored.score >= 0.5).sum():,} at or above 0.5")

    meta_columns = ["identifier", "canonical_smiles", "name", "molecular_weight", "alogp",
                    "rotatable_bond_count", "lipinski_rule_of_five_violations",
                    "qed_drug_likeliness", "np_likeness", "np_classifier_pathway",
                    "np_classifier_superclass", "np_classifier_class"]
    meta = pd.read_csv(coconut_csv, usecols=meta_columns)
    top = scored.sort_values("score", ascending=False).head(TOP_N).merge(meta, on="identifier")

    fps, ids, potencies, scaffolds = training_reference()
    print(f"training reference: {len(fps)} molecules, {len(scaffolds)} scaffolds")
    top = annotate(top, fps, ids, potencies, scaffolds)

    path = os.path.join(RESULTS, "coconut_top_candidates.csv")
    top.to_csv(path, index=False)
    print(f"wrote {path}")
    print("novel chemistry among the top:", int(top.novel_chemistry.sum()))


if __name__ == "__main__":
    main()
