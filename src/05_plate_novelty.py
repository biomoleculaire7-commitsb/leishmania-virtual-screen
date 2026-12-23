"""Similarity of each proposed plate compound to the training set.

Usage:  python src/05_plate_novelty.py path/to/coconut_csv_lite.csv

The plate in results/candidate_plate.csv is curated by hand, so its negative
controls sit far down the ranking and are absent from the annotated top slice
written by 04_screen_coconut.py. This script looks every plate compound up in
the COCONUT release by its identifier and measures it against the training set
directly, so that the figures quoted in the README cover controls and
candidates on the same footing.

Writes results/candidate_novelty.csv.
"""
import csv
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module

train = import_module("03_train_model")

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")
RESULTS = os.path.join(HERE, "..", "results")

_gen = rdFingerprintGenerator.GetMorganGenerator(radius=train.FP_RADIUS,
                                                 fpSize=train.FP_BITS)


def training_reference():
    """Fingerprints, ids and potencies of the training molecules."""
    df = pd.read_csv(os.path.join(DATA, "leishmania_potency_training.csv"))
    df = df[(df.species == train.SPECIES) & (df.stage == train.STAGE)]
    fps, ids, potencies = [], [], []
    for row in df.itertuples():
        mol = Chem.MolFromSmiles(row.smiles)
        if mol is None:
            continue
        fps.append(_gen.GetFingerprint(mol))
        ids.append(row.molecule_chembl_id)
        potencies.append(row.pchembl)
    return fps, ids, potencies


def plate_structures(coconut_csv, wanted):
    """SMILES for each wanted COCONUT identifier, read in one pass."""
    found = {}
    with open(coconut_csv, newline="") as handle:
        reader = csv.DictReader(handle)
        column = ("canonical_smiles" if "canonical_smiles" in reader.fieldnames
                  else reader.fieldnames[1])
        for record in reader:
            identifier = (record.get("identifier") or "").split(".")[0]
            if identifier in wanted and identifier not in found:
                found[identifier] = record[column]
                if len(found) == len(wanted):
                    break
    return found


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    coconut_csv = sys.argv[1]

    plate = pd.read_csv(os.path.join(RESULTS, "candidate_plate.csv"))
    plate = plate[plate.coconut_id.notna()]
    wanted = set(plate.coconut_id)
    print(f"plate compounds with a COCONUT identifier: {len(wanted)}")

    fps, ids, potencies = training_reference()
    print(f"training reference molecules: {len(fps)}")

    structures = plate_structures(coconut_csv, wanted)
    missing = wanted - set(structures)
    if missing:
        print(f"not found in the release: {sorted(missing)}")

    rows = []
    for entry in plate.itertuples():
        smiles = structures.get(entry.coconut_id)
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            rows.append({"role": entry.role, "compound": entry.compound,
                         "coconut_id": entry.coconut_id,
                         "max_tanimoto_to_train": None,
                         "nearest_train_id": None,
                         "nearest_train_pchembl": None})
            continue
        similarity = np.array(
            DataStructs.BulkTanimotoSimilarity(_gen.GetFingerprint(mol), fps))
        best = int(similarity.argmax())
        rows.append({"role": entry.role, "compound": entry.compound,
                     "coconut_id": entry.coconut_id,
                     "max_tanimoto_to_train": round(float(similarity[best]), 3),
                     "nearest_train_id": ids[best],
                     "nearest_train_pchembl": potencies[best]})

    out = pd.DataFrame(rows)
    path = os.path.join(RESULTS, "candidate_novelty.csv")
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
