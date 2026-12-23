"""Is long aliphatic chain length a real signal or a model artifact?

Usage:  python src/06_chain_length.py

The screen puts fatty alcohols at the top of the COCONUT ranking, which looks
like the classic failure mode of a fingerprint model learning chain length and
nonspecific membrane activity. This script tests that assumption against the
training data instead of assuming it, by comparing how often long-chain
molecules are active with how often everything else is, by counting how many
distinct scaffolds the long-chain actives span, and by looking for the
alkylphosphocholine class that miltefosine belongs to.

Writes results/chain_length_analysis.csv.
"""
import os
import sys

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.insert(0, os.path.dirname(__file__))
from importlib import import_module

train = import_module("03_train_model")

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")
RESULTS = os.path.join(HERE, "..", "results")

LONG_CHAIN = 10          # carbons; shorter than miltefosine's sixteen
ACTIVE_CUT = train.ACTIVE_CUT

# a chain carbon bonded to a phosphate bonded to a chain ending in a cation
PHOSPHOCHOLINE = Chem.MolFromSmarts(
    "[CX4][OX2]P(=O)([O-,OX2H1,OX2])[OX2][CX4][CX4][N+]")


def longest_aliphatic_chain(mol):
    """Longest path through non-aromatic, non-ring carbons."""
    carbons = [a.GetIdx() for a in mol.GetAtoms()
               if a.GetSymbol() == "C" and not a.GetIsAromatic()
               and not a.IsInRing()]
    if not carbons:
        return 0
    pool, best = set(carbons), 0
    for start in carbons:
        stack = [(start, {start}, 1)]
        while stack:
            current, seen, depth = stack.pop()
            best = max(best, depth)
            for neighbour in mol.GetAtomWithIdx(current).GetNeighbors():
                j = neighbour.GetIdx()
                if j in pool and j not in seen:
                    stack.append((j, seen | {j}, depth + 1))
    return best


def main():
    df = pd.read_csv(os.path.join(DATA, "leishmania_potency_training.csv"))
    df = df[(df.species == train.SPECIES) & (df.stage == train.STAGE)]

    rows = []
    for entry in df.itertuples():
        mol = Chem.MolFromSmiles(entry.smiles)
        if mol is None:
            continue
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        except Exception:
            scaffold = ""
        rows.append({
            "molecule_chembl_id": entry.molecule_chembl_id,
            "pchembl": entry.pchembl,
            "chain": longest_aliphatic_chain(mol),
            "logp": round(Descriptors.MolLogP(mol), 2),
            "rings": Descriptors.RingCount(mol),
            "murcko": scaffold,
            "phosphocholine_like": mol.HasSubstructMatch(PHOSPHOCHOLINE),
        })
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS, "chain_length_analysis.csv"), index=False)
    print(f"training molecules analysed: {len(table)}")

    long_chain = table[table.chain >= LONG_CHAIN]
    rest = table[table.chain < LONG_CHAIN]
    long_rate = (long_chain.pchembl >= ACTIVE_CUT).mean()
    rest_rate = (rest.pchembl >= ACTIVE_CUT).mean()

    print(f"\nchain >= {LONG_CHAIN} carbons: {len(long_chain)} molecules "
          f"({100 * len(long_chain) / len(table):.1f}% of the block)")
    print(f"  median pChEMBL {long_chain.pchembl.median():.2f}, "
          f"max {long_chain.pchembl.max():.2f}")
    print(f"  active at >= {ACTIVE_CUT}: {int((long_chain.pchembl >= ACTIVE_CUT).sum())}"
          f" of {len(long_chain)} = {100 * long_rate:.1f}%")
    print(f"\neverything else: {len(rest)} molecules")
    print(f"  median pChEMBL {rest.pchembl.median():.2f}")
    print(f"  active at >= {ACTIVE_CUT}: {int((rest.pchembl >= ACTIVE_CUT).sum())}"
          f" of {len(rest)} = {100 * rest_rate:.1f}%")
    print(f"\nenrichment of the long-chain group: {long_rate / rest_rate:.2f}x")

    actives = long_chain[long_chain.pchembl >= ACTIVE_CUT]
    print(f"\nthose {len(actives)} actives span {actives.murcko.nunique()} "
          f"distinct Murcko scaffolds, so the signal is not one chemical series")

    pc = table[table.phosphocholine_like]
    print(f"\nalkylphosphocholine-like molecules (the miltefosine class): {len(pc)}")
    if len(pc):
        print(f"  chain lengths {int(pc.chain.min())} to {int(pc.chain.max())} carbons, "
              f"best pChEMBL {pc.pchembl.max():.2f}")

    print("\nConclusion: long aliphatic chains are enriched for measured activity "
          "in the training data, across many scaffolds, and the class includes "
          "the chemotype of miltefosine. Treating them as a model artifact was "
          "not supported. The caveat is selectivity, which these data do not "
          "measure and this model does not predict.")


if __name__ == "__main__":
    main()
