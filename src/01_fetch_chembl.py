"""Fetch all ChEMBL activity records for the Leishmania organism targets.

Writes data/chembl_leishmania_raw.csv. Needs network access to www.ebi.ac.uk.
"""
import json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), "..", "data")
BASE_URL = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
FIELDS = [
    "molecule_chembl_id", "canonical_smiles", "standard_type", "standard_relation",
    "standard_value", "standard_units", "pchembl_value", "assay_chembl_id", "assay_type",
    "assay_description", "target_chembl_id", "target_organism", "document_chembl_id",
    "document_year", "data_validity_comment", "activity_comment", "bao_label",
    "standard_flag", "potential_duplicate", "standard_text_value",
]
ONLY = ",".join(FIELDS)
LIMIT = 1000

# organism-level Leishmania targets in ChEMBL
TARGETS = {
    "CHEMBL367": "L. donovani", "CHEMBL612848": "L. infantum",
    "CHEMBL612877": "L. amazonensis", "CHEMBL612879": "L. major",
    "CHEMBL612878": "L. braziliensis", "CHEMBL612880": "L. mexicana",
    "CHEMBL612881": "L. tropica", "CHEMBL612790": "L. chagasi",
    "CHEMBL612882": "L. panamensis", "CHEMBL612241": "L. sp.",
    "CHEMBL613212": "L. donovani donovani",
}


def _get(url, attempts=5):
    for a in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=180) as r:
                return json.load(r)
        except Exception:
            if a == attempts - 1:
                raise
            time.sleep(4 * (a + 1))


def total_for(tid):
    url = f"{BASE_URL}?target_chembl_id={tid}&limit=1&only={ONLY}"
    return _get(url)["page_meta"]["total_count"]


def fetch_target(tid, workers=6):
    """Fetch every page of one target, in parallel. Returns a DataFrame."""
    total = total_for(tid)
    offsets = list(range(0, total, LIMIT))
    print(f"  {tid}: {total} records in {len(offsets)} pages", flush=True)
    pages = {}

    def one(offset):
        url = f"{BASE_URL}?target_chembl_id={tid}&limit={LIMIT}&offset={offset}&only={ONLY}"
        return offset, _get(url)["activities"]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for fut in as_completed([ex.submit(one, o) for o in offsets]):
            offset, rows = fut.result()
            pages[offset] = rows
    return pd.DataFrame([r for o in offsets for r in pages[o]])


def main():
    os.makedirs(OUT, exist_ok=True)
    frames = []
    for tid, label in TARGETS.items():
        print(label, flush=True)
        frames.append(fetch_target(tid))
    raw = pd.concat(frames, ignore_index=True)
    path = os.path.join(OUT, "chembl_leishmania_raw.csv")
    raw.to_csv(path, index=False)
    print(f"wrote {path}: {len(raw)} records")


if __name__ == "__main__":
    main()
