"""Clean the raw ChEMBL records into a training set.

Reads data/chembl_leishmania_raw.csv, writes data/leishmania_potency_training.csv.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")

POTENCY = {"IC50", "EC50", "ED50", "GI50", "IC90", "LC50", "Potency"}
SPREAD_LIMIT = 1.0  # log units; groups disagreeing by more than this are dropped


def assign_stage(descriptions):
    d = descriptions.fillna("").str.lower()
    amastigote = d.str.contains("amastigote")
    promastigote = d.str.contains("promastigote")
    return np.select(
        [amastigote & ~promastigote, promastigote & ~amastigote, amastigote & promastigote],
        ["amastigote", "promastigote", "both"],
        default="unspecified",
    )


def main():
    raw = pd.read_csv(os.path.join(DATA, "chembl_leishmania_raw.csv"), low_memory=False)
    raw["stage"] = assign_stage(raw["assay_description"])
    print("raw records:", len(raw))

    keep = raw[
        raw["standard_type"].isin(POTENCY)
        & (raw["standard_units"] == "nM")
        & (raw["standard_relation"] == "=")
        & raw["pchembl_value"].notna()
        & raw["canonical_smiles"].notna()
        & raw["data_validity_comment"].isna()
        & (raw["standard_flag"] == 1)
    ].copy()
    print("usable potency records:", len(keep))

    grouped = (
        keep.groupby(["molecule_chembl_id", "target_organism", "stage"])
        .agg(
            pchembl=("pchembl_value", "median"),
            lo=("pchembl_value", "min"),
            hi=("pchembl_value", "max"),
            n=("pchembl_value", "size"),
            smiles=("canonical_smiles", "first"),
        )
        .reset_index()
    )
    grouped["spread"] = grouped["hi"] - grouped["lo"]
    inconsistent = (grouped["n"] > 1) & (grouped["spread"] > SPREAD_LIMIT)
    print("dropped as inconsistent:", int(inconsistent.sum()))
    grouped = grouped[~inconsistent]

    out = grouped[grouped["stage"].isin(["amastigote", "promastigote"])].rename(
        columns={"target_organism": "species"}
    )[["molecule_chembl_id", "smiles", "species", "stage", "pchembl", "n", "spread"]]

    path = os.path.join(DATA, "leishmania_potency_training.csv")
    out.to_csv(path, index=False)
    print(f"wrote {path}: {len(out)} measurements on {out.molecule_chembl_id.nunique()} molecules")
    print(out.groupby(["species", "stage"]).size().sort_values(ascending=False).head(10))


if __name__ == "__main__":
    main()
