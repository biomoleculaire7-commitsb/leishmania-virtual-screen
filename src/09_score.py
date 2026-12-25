"""Score one or more molecules with the trained model.

    python src/09_score.py "CCCCCCCCCCCCCCCCOP(=O)([O-])OCC[N+](C)(C)C"
    python src/09_score.py --file my_smiles.txt

Each line of a file is one SMILES, optionally followed by a space and a name.

Needs results/leishmania_rf_model.pkl, written by src/03_train_model.py, and
data/leishmania_potency_training.csv, written by src/02_build_dataset.py.

The score is the share of the forest's trees voting "active". It is not a
probability and not a predicted potency. The script also reports the Tanimoto
similarity to the nearest training molecule, because a score for a structure
far from anything the model has seen should not be trusted.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

import importlib.util

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RDLogger.DisableLog("rdApp.*")

SPECIES = "Leishmania donovani"
STAGE = "amastigote"


def load_train_module():
    """Reuse the featuriser from 03 so the representation cannot drift."""
    path = os.path.join(HERE, "src", "03_train_model.py")
    spec = importlib.util.spec_from_file_location("train_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def training_fingerprints():
    df = pd.read_csv(os.path.join(HERE, "data", "leishmania_potency_training.csv"))
    df = df[(df.species == SPECIES) & (df.stage == STAGE)]
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps, ids = [], []
    for r in df.itertuples():
        mol = Chem.MolFromSmiles(r.smiles)
        if mol is not None:
            fps.append(gen.GetFingerprint(mol))
            ids.append(r.molecule_chembl_id)
    return fps, ids, gen


def read_inputs(argv):
    if len(argv) > 1 and argv[0] == "--file":
        out = []
        with open(argv[1]) as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(None, 1)
                out.append((parts[0], parts[1] if len(parts) > 1 else ""))
        return out
    return [(s, "") for s in argv]


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)

    model_path = os.path.join(HERE, "results", "leishmania_rf_model.pkl")
    if not os.path.exists(model_path):
        sys.exit("model not found: run src/03_train_model.py first")
    with open(model_path, "rb") as fh:
        bundle = pickle.load(fh)
    model = bundle["model"]
    train = load_train_module()
    fps, ids, gen = training_fingerprints()

    print(f"model: {bundle['label']}, trained on {bundle['n_train']:,} molecules")
    print(f"{'score':>7}  {'nearest':>7}  {'training id':<16} {'verdict':<22} input")
    print("-" * 92)

    for smiles, name in read_inputs(args):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"{'--':>7}  {'--':>7}  {'--':<16} {'unreadable structure':<22} {name or smiles}")
            continue
        vec = train.featurise(smiles)
        score = float(model.predict_proba(np.vstack([vec]))[0, 1])
        sims = DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mol), fps)
        best = int(np.argmax(sims))
        near, near_id = sims[best], ids[best]

        if near >= 0.9999:
            verdict = "already in training"
        elif near < 0.30:
            verdict = "outside the domain"
        elif score >= 0.60:
            verdict = "high"
        elif score >= 0.45:
            verdict = "middling"
        else:
            verdict = "low"
        print(f"{score:>7.3f}  {near:>7.3f}  {near_id:<16} {verdict:<22} {name or smiles[:40]}")

    print("\nThe score is a vote share, not a potency and not a probability.")
    print("A difference below about 0.15 is within the model's own noise.")
    print("Nothing here has been tested experimentally.")


if __name__ == "__main__":
    main()
