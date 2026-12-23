# Antileishmanial virtual screen of COCONUT

A phenotypic machine-learning model trained on curated ChEMBL data for
*Leishmania donovani* amastigotes, used to rank all 738,823 natural products in
the COCONUT database.

## Result in one paragraph

The ranking recovers purine nucleoside analogues, prodiginines, chalcones and
long-chain amphiphiles at the top without being given any pathway or target
information. All four are documented antileishmanial classes, and the last is
the chemotype of miltefosine, the only approved oral drug for visceral
leishmaniasis. *Leishmania* cannot synthesise purines de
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

## Chain length: tested, not assumed

Fatty alcohols are the largest single class at the top of the COCONUT ranking,
59 of the top 200. That is the classic failure mode of a fingerprint model, so
the assumption was that it had learned chain length and nonspecific membrane
activity. The training data does not support that assumption
(`src/06_chain_length.py`, `results/chain_length_analysis.csv`).

| Group | Molecules | Median pChEMBL | Active at >= 6 |
|---|---|---|---|
| Aliphatic chain >= 10 carbons | 81 | 5.88 | 44.4% |
| Everything else | 2,861 | 5.20 | 17.1% |

Long-chain molecules are enriched 2.6-fold for measured activity, and the 36
actives span 21 distinct Murcko scaffolds, so this is not one chemical series.
The block also contains 23 alkylphosphocholine-like molecules, the class
miltefosine belongs to, reaching pChEMBL 6.60.

The caveat is selectivity. These records measure activity against the parasite
and nothing else, long-chain amphiphiles are membrane-active, and miltefosine's
own selectivity index is modest. The model predicts activity and says nothing
about the host cell. Long-chain hits were kept out of the proposed plate for
that reason and not because the signal is spurious.

## Novelty of the proposed plate

Tanimoto similarity on the model's own 2048-bit Morgan fingerprints, measured
against the 2,942 *L. donovani* amastigote training molecules
(`results/candidate_novelty.csv`).

| Role | Compound | Tanimoto to training | Nearest neighbour | Its pChEMBL |
|---|---|---|---|---|
| Predicted active | Prodigiosin | 0.565 | CHEMBL5532202 | 6.93 |
| Predicted active | Licochalcone E | 0.589 | CHEMBL139702 | 6.12 |
| Novel candidate | Jaspamycin | 0.397 | CHEMBL1232777 | 6.40 |
| Specificity control | Xanthosine | 0.397 | CHEMBL3589195 | 5.83 |
| Novel candidate | 2'-O-Methylinosine | 0.397 | CHEMBL1232777 | 6.40 |
| Predicted inactive | Caffeine | 0.254 | CHEMBL3431057 | 5.35 |
| Predicted inactive | Vanillin | 0.380 | CHEMBL463526 | 5.19 |

The nucleoside class is well represented in the training data and mostly weak:
159 measured nucleosides against *Leishmania*, median pChEMBL 5.04, maximum
7.22, with only five reaching the 6.70-7.27 range that amphotericin B occupies
in the same records. A high rank for a natural-product nucleoside is therefore
not an echo of potent nucleoside examples in training.

## What this is not

This is a ranking exercise, not a discovery, and no compound here has been
tested experimentally.

The very top of the ranking is rediscovery. The prodiginine and chalcone hits
sit closest of all to the training set, at 0.565 and 0.589, beside training
compounds of pChEMBL 6.93 and 6.12. Treat them as a positive control on the
ranking rather than as a finding.

Similarity alone does not mark out the rest of the plate either: vanillin, a
negative control, sits at 0.380 against jaspamycin's 0.397. The case for the
nucleoside candidates rests on the model score together with the state of that
class in the training data, not on structural distance by itself.

The proposed validation set is in `results/candidate_plate.csv`.

## Layout

    src/01_fetch_chembl.py      pull activity records from the ChEMBL web services
    src/02_build_dataset.py     clean, deduplicate, assign parasite stage
    src/03_train_model.py       featurise, cross-validate, fit the final model
    src/04_screen_coconut.py    score a COCONUT release and rank it
    src/05_plate_novelty.py     similarity of the proposed plate to training
    src/06_chain_length.py      whether long aliphatic chains are real signal
    data/                       the cleaned training set
    results/                    figures, rankings, proposed validation plate,
                                similarity of each proposed compound to training

COCONUT is not redistributed here. Download a release from
https://coconut.naturalproducts.net/download and pass the CSV path to
`04_screen_coconut.py`.

## Reproducing

    pip install -r requirements.txt
    python src/01_fetch_chembl.py
    python src/02_build_dataset.py
    python src/03_train_model.py
    python src/04_screen_coconut.py path/to/coconut_csv_lite.csv
    python src/05_plate_novelty.py path/to/coconut_csv_lite.csv
    python src/06_chain_length.py

## Licence

Code: MIT. Data derived from ChEMBL (CC-BY-SA 3.0) and COCONUT; see their own
terms for redistribution.
