# Antileishmanial virtual screen of COCONUT

A phenotypic machine-learning model trained on curated ChEMBL data for
*Leishmania donovani* amastigotes, used to rank all 738,823 natural products in
the COCONUT database.

## Result in one paragraph

The ranking recovers purine nucleoside analogues, prodiginines and chalcones at
the top without being given any pathway or target information. All three are
documented antileishmanial classes. *Leishmania* cannot synthesise purines de
novo and must salvage them from the host, which is the long-standing basis for
the activity of nucleoside analogues such as formycin B and tubercidin. The
model was trained on structures and whole-parasite potency only.

## Data

| Set | Size |
|---|---|
| Raw ChEMBL activity records, 11 *Leishmania* organism targets | 109,728 |
| Cleaned dose-response measurements | 9,426 on 7,375 molecules |
| Training block (*L. donovani* amastigote) | 2,942 molecules, 524 active |
| COCONUT molecules scored | 738,823 |

Active is defined as pChEMBL >= 6, which is stronger than miltefosine
(pChEMBL 4.97-5.94 in the same records).

## Model

2048-bit Morgan fingerprints (radius 2) plus nine physicochemical descriptors;
random forest with balanced class weights.

| Evaluation | ROC-AUC | PR-AUC |
|---|---|---|
| Scaffold split (Bemis-Murcko, 5-fold) | 0.849 | 0.667 |
| Random split (5-fold) | 0.895 | 0.733 |

Performance is reported under a scaffold split, where test scaffolds are absent
from training. The small gap to the random split indicates the model is not
relying on memorised scaffolds. In the out-of-fold ranking, 91.8% of the top 5%
are true actives against a 17.8% base rate.

## What this is not

This is a ranking exercise, not a discovery. The top of the ranking is dominated
by chemical classes already represented in the training data, which is
rediscovery rather than novelty. No compound here has been tested
experimentally. The proposed validation set is in `results/candidate_plate.csv`.

## Layout

    src/01_fetch_chembl.py      pull activity records from the ChEMBL web services
    src/02_build_dataset.py     clean, deduplicate, assign parasite stage
    src/03_train_model.py       featurise, cross-validate, fit the final model
    src/04_screen_coconut.py    score a COCONUT release and rank it
    data/                       the cleaned training set
    results/                    figures, rankings, proposed validation plate

COCONUT is not redistributed here. Download a release from
https://coconut.naturalproducts.net/download and pass the CSV path to
`04_screen_coconut.py`.

## Reproducing

    pip install -r requirements.txt
    python src/01_fetch_chembl.py
    python src/02_build_dataset.py
    python src/03_train_model.py
    python src/04_screen_coconut.py path/to/coconut_csv_lite.csv

## Licence

Code: MIT. Data derived from ChEMBL (CC-BY-SA 3.0) and COCONUT; see their own
terms for redistribution.
