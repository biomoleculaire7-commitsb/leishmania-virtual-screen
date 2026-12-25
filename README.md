[Uploading README.md…]()
# Antileishmanial virtual screen of COCONUT

A phenotypic machine-learning model trained on curated ChEMBL data for
*Leishmania donovani* amastigotes, used to rank all 738,823 natural products in
the COCONUT database.

## Result in one paragraph

The ranking recovers prodiginines, chalcones, polyacetylenes and
alkylphosphocholines at the top without being given any pathway or target
information. All are documented antileishmanial classes, and the last is the
chemotype of miltefosine, the only approved oral drug for visceral
leishmaniasis; perifosine, another member of it, ranks fourth of 738,823.

Purine nucleoside analogues sit just below that slice: one in the top 200, 222
in the top 2,000. Formycin B, the compound whose antileishmanial activity
established the purine-salvage rationale, ranks 360. *Leishmania* cannot
synthesise purines de novo and must salvage them from the host, which is the
long-standing basis for the activity of analogues such as formycin B and
tubercidin.

The model was trained on structures and whole-parasite potency only.

## Data

| Set | Size |
|---|---|
| Raw ChEMBL activity records, 11 *Leishmania* organism targets | 109,728 |
| Cleaned dose-response measurements | 9,426 on 7,375 molecules |
| Training block (*L. donovani* amastigote) | 2,942 molecules, 524 active |
| COCONUT molecules scored | 738,823 |

Of the 2,942 training molecules, 2,467 (83.9%) rest on a single measurement,
so no internal consistency check was possible for them; the curation could only
discard disagreeing replicates where replicates existed.

Active is defined as pChEMBL >= 6, which is stronger than miltefosine. Over
this curation miltefosine spans pChEMBL 4.97-5.94, across five records in
*L. braziliensis*, *L. major*, *L. mexicana* and *L. tropica*; like amphotericin
B, it has no record in the *L. donovani* amastigote block itself.

![Curated Leishmania activity data](results/leishmania_data_audit.png)

**Figure 1.** What survives curation. (a) Usable dose-response measurements by
species and life stage; only *L. donovani* amastigotes reach training scale.
(b) Potency distribution of that block, with the 1 uM activity threshold.


## Model

2048-bit Morgan fingerprints (radius 2) plus nine physicochemical descriptors;
random forest with balanced class weights.

| Evaluation | ROC-AUC | PR-AUC | EF 1% | EF 5% |
|---|---|---|---|---|
| Scaffold split (Bemis-Murcko, 5-fold) | 0.853 +/- 0.032 | 0.676 +/- 0.047 | 5.68 | 5.18 |
| Scaffold split, logistic regression | 0.80 | 0.62 | 5.26 | 5.09 |
| Random split (5-fold) | 0.894 +/- 0.014 | 0.735 +/- 0.048 | 5.61 | 5.27 |
| Random split, logistic regression | 0.87 | 0.70 | 5.43 | 5.27 |

Every number in this table comes from `results/model_performance.csv`, written
by `src/03_train_model.py`. The interval is the 95% t interval over the five
folds, so it describes fold-to-fold spread, not the uncertainty of the metric
itself.

The random forest rows are exactly reproducible: on a second machine, under
Windows and a later scikit-learn, `src/03_train_model.py` returned ROC-AUC
0.8530188723155886 and PR-AUC 0.67580486644366 for the scaffold split, matching
this run to the last digit. The logistic-regression rows are not, because its
lbfgs solver stops at a slightly different point depending on the scikit-learn
version and the platform's linear-algebra library: the same second machine
returned 0.804 and 0.619 for the scaffold split. The baseline rows are
therefore reported to two decimals, which is the precision that holds across
platforms; the third decimal of those two rows should not be quoted.

The figures are redrawn from `results/oof_predictions.csv` by
`src/07_figures.py`, which labels each panel from the value it computes.

There are two ways to summarise a five-fold run, and they differ slightly. The
table above averages the metric over the five folds. Pooling all held-out
predictions into one ranking instead gives ROC-AUC 0.849 and PR-AUC 0.667 for
the scaffold split, and 0.895 and 0.733 for the random split
(`results/oof_predictions.csv`, drawn in the figure). Both are reported here
because the figure shows the pooled curve while the table reports fold means;
neither is a correction of the other.

Performance is reported under a scaffold split, where test scaffolds are absent
from training. The small gap to the random split indicates the model is not
relying on memorised scaffolds. Enrichment is averaged over folds, each fold
divided by its own active fraction, so its ceiling is about 5.6 (1 / 0.178).
Within every one of the five scaffold folds the top 1% is entirely active, so
EF 1% equals that fold's ceiling exactly; in the pooled ranking the top 1% is
96.6% active.

![Model performance](results/leishmania_model_performance.png)

**Figure 2.** Cross-validated performance, drawn from the held-out predictions.
(a) ROC curves pooled over folds. (b) Share of actives among the top-ranked
fraction, against the 17.8% base rate.


## Chain length: tested, not assumed

*Fatty alcohols* is the largest single NPClassifier label at the top of the
COCONUT ranking, 59 of the top 200. That is the classic failure mode of a
fingerprint model, so the assumption was that it had learned chain length and
nonspecific membrane activity. (The label turns out to be wrong: see the next
section. Taken as structures rather than labels, polyacetylenes are the largest
group, 80 of the top 200.) The training data does not support that assumption
(`src/06_chain_length.py`, `results/chain_length_analysis.csv`).

| Group | Molecules | Median pChEMBL | Active at >= 6 |
|---|---|---|---|
| Aliphatic chain >= 10 carbons | 81 | 5.88 | 44.4% |
| Everything else | 2,861 | 5.20 | 17.1% |

Long-chain molecules are enriched 2.6-fold for measured activity. Their 36
actives carry 21 distinct Murcko values, but 7 of those molecules have no ring
at all and so no scaffold, leaving 20 scaffolds over 29 ring-bearing actives.
Murcko scaffolds say nothing about acyclic chemotypes, which is what most of
these are.
The block also contains 23 alkylphosphocholine-like molecules, the class
miltefosine belongs to, reaching pChEMBL 6.60.

## The 'fatty alcohols' are polyacetylenes

NPClassifier has no polyacetylene class: the word appears nowhere in the
annotations of the top 20,000. A structural test finds them
(`src/08_polyacetylenes.py`, `results/polyacetylene_analysis.csv`). Every one of
the 59 molecules labelled *Fatty alcohols* in the top 200 carries a conjugated
diyne, the falcarinol-type signature, as do all 19 labelled *Wax monoesters*.

| Slice of the ranking | Molecules | With a conjugated diyne |
|---|---|---|
| Top 200 | 200 | 80 (40.0%) |
| Top 2,000 | 2,000 | 479 (23.9%) |
| Top 20,000 | 20,000 | 590 (2.9%) |

![COCONUT virtual screen](results/coconut_virtual_screen.png)

**Figure 3.** Screening 738,823 structures. (a) Score distribution, with the
0.5 cut. (b) Score against similarity to the nearest training molecule; open
circles are compounds already measured and present in the training set.


Polyacetylenes are therefore the largest group at the very top of the ranking,
ahead of the prodiginines, and they are concentrated there rather than spread
through it. This is recovery of a documented class, not a new claim. Two
polyacetylenes isolated from the Algerian plant *Pituranthos battandieri*,
(-)-panaxydiol and (-)-falcarindiol, reach IC50 5.76 and 5.68 uM against
*L. amazonensis*, close to miltefosine's 6.48 uM in the same assay, with low
toxicity on J774 macrophages ([Mennai 2021](https://doi.org/10.1016/j.parint.2021.102300)).
Capillin, a polyacetylene from *Argyranthemum frutescens*, reaches IC50
1.70 uM against *L. amazonensis* amastigotes with a selectivity index of 117.5,
against 3.12 uM and SI 23.1 for miltefosine in the same assay
([Al-Dalaeen 2026](https://doi.org/10.3390/pathogens15101047)).

That paper also carries the result that cuts the other way, and it is the more
important one here: against *L. donovani* the polyacetylenes were clearly less
active, all of them below the reference drug in both potency and selectivity,
with *L. amazonensis* notably more susceptible. *L. donovani* is the species
this model is trained on. Capillin is an aromatic polyacetylene while the
training actives are aliphatic falcarinol-type, so the two sets are not the
same chemistry, but the published evidence for this class against
*L. donovani* specifically is not encouraging.

The training data explains the rank, and its weakness explains how much to
trust it. Only 11 of the 2,942 training molecules carry a conjugated diyne.
Their median pChEMBL is 7.30 and 81.8% are active, against 17.6% for the rest
-- but all 11 are one chemical series, C17 falcarinol-type chains differing
only in the head group, and each rests on a single measurement with no
replicate. The model has learned one structure-activity series well. Whether
that generalises to polyacetylenes at large is exactly what an experiment
would decide. All 11 fall inside the long-chain group
(17-18 carbons). Removing them, the long-chain enrichment falls from 2.61-fold
to 2.26-fold, so the chain-length signal does not depend on them, but they are
its most potent part.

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
7.22, with only five at 6.70 or above (6.89-7.22). For scale, amphotericin B
spans 6.70-7.27 in this curation, over seven records in *L. braziliensis*,
*L. chagasi*, *L. mexicana*, *L. panamensis* and *L. tropica*; it has no record
at all in the *L. donovani* amastigote block the model is trained on.

## The nucleoside arm of this plate does not test anything

The plate above assumes the model separates the candidates from the specificity
control. It does not. These are the scores it actually assigns:

| Compound | Intended role | Score |
|---|---|---|
| Prodigiosin | predicted active | 0.719 |
| Licochalcone E | predicted active | 0.567 |
| Jaspamycin | candidate | 0.497 |
| **Xanthosine** | **specificity control** | **0.486** |
| 2'-O-Methylinosine | candidate | 0.485 |
| Caffeine | predicted inactive | 0.118 |
| Vanillin | predicted inactive | 0.099 |

The control outscores one of the two candidates, and the gap to the other is
0.0013. Both candidates also fall below the 0.5 cut used in the figures.

Widening the check to ordinary purchasable nucleosides settles it:

| Nucleoside | Score |
|---|---|
| Inosine | 0.525 |
| Jaspamycin *(candidate)* | 0.497 |
| Xanthosine | 0.486 |
| 2'-O-Methylinosine *(candidate)* | 0.485 |
| Guanosine | 0.474 |
| Thymidine | 0.433 |
| Cytidine | 0.407 |
| Adenosine | 0.397 |
| Uridine | 0.349 |

Both candidates sit inside the band occupied by adenosine, guanosine and
inosine; jaspamycin scores below plain inosine. The model makes no distinctive
prediction here: it assigns the whole nucleoside class a middling score, and
the candidates are middling.

Whatever an experiment returned, it could not separate a working model from one
that merely recognises a sugar and a base. This arm should be dropped or
redesigned before any testing. Uridine triacetate, scored 0.165, is still a
nucleoside and is cleanly separated from the candidates, so it would serve as a
real control. The prodiginine, chalcone and polyacetylene arms are unaffected.

## The score is not stable for one compound

COCONUT sometimes holds the same compound under several base identifiers with
differently written structures, and the model does not give them the same
score. Xanthosine appears under three, scored 0.486, 0.427 and 0.378. Inosine
appears under two, scored 0.525 and 0.379.

A spread of 0.15 for what is chemically one molecule sets the real precision of
the score. A difference of 0.01 between two compounds, such as the gap between
a candidate and its control above, carries no meaning.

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
    src/07_figures.py           redraw every figure from the files above
    src/08_polyacetylenes.py    structural test for polyacetylenes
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
    python src/08_polyacetylenes.py
    python src/07_figures.py

## Licence

Code: MIT. Data derived from ChEMBL (CC-BY-SA 3.0) and COCONUT; see their own
terms for redistribution.
