# EGFR inhibitor activity prediction

Predicting whether a small molecule inhibits the EGFR kinase, using only its
chemical structure, from public bioactivity data.

## Aim

EGFR is a receptor tyrosine kinase that drives cell proliferation and is mutated
or overexpressed in several cancers, notably non-small-cell lung cancer. Testing
compounds experimentally is slow and expensive, so the aim here is to learn the
structure–activity relationship from measured data and flag which molecules are
worth testing.

## Data

- Source: ChEMBL bioactivity measurements against EGFR, IC50 values in nM.
- 1000 raw measurements → 979 after dropping rows with no IC50 → 780 unique compounds.
- Each compound carries one canonical SMILES string. ChEMBL stores a single
  canonical form per molecule, and the measurements are joined onto that one record,
  so every row for a given ChEMBL id holds the identical string. This is checked, not
  assumed: the maximum number of distinct SMILES per ChEMBL id is 1, and an `assert`
  in the pipeline enforces it if the data is ever re-downloaded. The check matters
  because the pipeline groups by `["Chembl", "SMILES"]`, which would silently split a
  compound into two rows if one id ever carried two spellings.

## Method

1. Drop measurements with a missing IC50.
2. Collapse repeat measurements to one value per compound using the **median**.
   The same compound can be assayed many times with values spanning two orders of
   magnitude, and the median is not dragged by a single outlier.
3. Convert to pIC50: `pIC50 = -log10(IC50 * 1e-9)`. This compresses eight orders
   of magnitude onto a ~2–10 scale and flips the direction, so higher is more potent.
4. Label as active at **pIC50 > 6** (IC50 below 1 µM), the usual medicinal-chemistry
   cutoff for a compound worth pursuing.
5. Describe each molecule two ways: four Lipinski descriptors (molecular weight,
   logP, H-bond donors, H-bond acceptors) and a **2048-bit Morgan fingerprint**
   (radius 2) — a 0/1 vector recording which circular substructures are present.

## Results

- 780 compounds: **340 active**, **440 inactive**.
- pIC50 distribution: `results/figures/pIC50_distribution.png`
- Cleaned table: `data/processed/egfr_processed.csv`

The Lipinski descriptors separate the two classes poorly. Actives average roughly
45 Da heavier with about one more H-bond acceptor, but the distributions overlap
almost completely. That is expected: those four numbers describe drug-likeness,
not whether a molecule fits the EGFR ATP pocket. The fingerprints carry the
structural detail the descriptors cannot.

## Model

**Split.** 80/20, stratified on the label, `random_state=42` — 624 training and
156 test compounds, with the active fraction preserved in both halves. Every model
below is fitted and scored on this identical split, so differences between them
are down to the model and not to which molecules each one happened to get.

**Features.** The 2048-bit Morgan fingerprint. 1508 of those bits are set in at
least one compound; the remaining 540 columns are constant zero.

**Models.** Logistic regression (`max_iter=1000`) as the baseline, then a random
forest (300 trees). A more complex model that cannot beat the baseline is not
worth its complexity.

| | train acc | test acc | ROC-AUC | precision (active) | recall (active) |
|---|---|---|---|---|---|
| always-inactive floor | – | 0.564 | 0.500 | – | 0.00 |
| logistic regression | 0.989 | **0.859** | 0.940 | 0.82 | 0.87 |
| random forest | 0.998 | **0.904** | 0.953 | 0.87 | 0.91 |

Confusion matrix for the random forest on the 156 test compounds, also saved to
`results/figures/confusion_matrix.png`:

```
                      model predicted
                   inactive    active
really inactive       79          9     <- 9 false alarms, wasted assays
really active          6         62     <- 6 missed binders
```

**Reading these numbers honestly.**

- Accuracy alone is misleading here. Answering "inactive" to everything scores
  **0.564**, so only the margin above that floor is real.
- Both models memorise the training set almost perfectly. The gap between train
  and test — 13 points for the logistic regression, 9 for the forest — is the part
  that does not generalise, and it is expected with 2048 features and only 624
  training compounds.
- The forest wins on test accuracy by 7 compounds out of 156. On a test set that
  size the uncertainty is roughly ±5 points, so this is suggestive, not settled.
- **Recall was prioritised over precision.** A false alarm costs an assay plate;
  a missed binder costs a compound that would have worked. The default 0.5
  threshold is kept, but lowering it to trade precision for recall would be
  defensible for this use case.

### Does a bigger fingerprint help?

2048 bits means distinct substructures can collide onto the same bit. Rerunning
everything at 8192 bits on the same split (`src/new_model.py`):

| bits | distinct bits used | logreg test / AUC | forest test / AUC |
|---|---|---|---|
| 2048 | 1508 of 2048 | 0.859 / 0.940 | 0.904 / 0.953 |
| 8192 | 2292 of 8192 | 0.878 / 0.943 | 0.897 / 0.957 |

Quadrupling the width does reveal more distinct substructures — 2292 against 1508,
so roughly 780 fragments were colliding at 2048. But performance barely moves: the
logistic regression gains about 2 points, the forest loses 0.7, and every change is
well inside the noise of a 156-compound test set. Meanwhile 5900 of the 8192 columns
are constant zero and carry no information at all.

**2048 bits is kept.** Four times the features for no reliable gain is a bad trade,
and the wider matrix only worsens the features-to-compounds ratio that is already
driving the overfitting gap.

## How to run

Replicate the environment first:

```
conda env create -f environment.yml
conda activate chembl
```

Then run the pipeline, then the model:

```
python src/pipeline.py      # clean, label, descriptors, fingerprints, figures
python src/model.py         # split, both models, evaluation, confusion matrix
python src/new_model.py     # 2048 vs 8192 bit comparison
```

`src/safe_parse.py` is a small standalone check on the raw file: it counts how many
lines carry a usable IC50 (979 good, 21 empty out of 1000).

Requires pandas, numpy, matplotlib, rdkit and scikit-learn — all in
`environment.yml`. Everything in `data/processed/` and `results/` is regenerated by
these scripts; only `data/raw/` is kept under version control as read-only input.

## Limitations

- **The train/test split is random, not scaffold-based.** This is the most
  important caveat on every number above. ChEMBL series contain near-duplicate
  molecules — the same scaffold with one substituent moved — assayed separately.
  A random split routinely puts one twin in training and the other in test, so the
  model can score well by recognising a molecule it has effectively already seen.
  Splitting by Murcko scaffold, which keeps whole chemical families on one side,
  would give a lower and more honest number. That is the next thing to do here.
- **pIC50 > 6 is an arbitrary line through a continuous distribution.** Nothing
  physical happens at 1 µM. A compound at pIC50 5.99 and one at 6.01 are
  near-identical in reality but sit in opposite classes, and the model is penalised
  for failing to distinguish them. Regression on pIC50 directly would avoid this.
- **156 test compounds is a small exam.** Differences of a few points between
  models are not reliably distinguishable.
- **The spike at pIC50 ≈ 5 is an artefact.** Most assays stop at 10 µM, and
  compounds that showed no effect are recorded at that ceiling. Those values are
  censored, not measured.
- **Potency is not efficacy.** The model can only speak to target binding. Whether
  a compound is absorbed, survives first-pass metabolism, reaches the tumour or is
  safe (ADMET) is outside what this data can say.
- Single target, single assay type; results do not transfer to other kinases.
