# EGFR inhibitor activity prediction

Predicting whether a small molecule inhibits the EGFR kinase, using only its
chemical structure, from public bioactivity data.

**Headline result: 0.750 test accuracy, 0.810 ROC-AUC**, random forest on Morgan
fingerprints, evaluated on a **scaffold split** — chemical series the model has
never seen. A conventional random split scores 0.904 / 0.953 on the same data and
the same model; the gap between those two numbers is the point of this repo.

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

## Dataset composition

- 780 compounds: **340 active**, **440 inactive**.
- pIC50 distribution: `results/figures/pIC50_distribution.png` (from `src/pipeline.py`)
- Cleaned table: `data/processed/egfr_processed.csv`

The Lipinski descriptors separate the two classes poorly. Actives average roughly
45 Da heavier with about one more H-bond acceptor, but the distributions overlap
almost completely. That is expected: those four numbers describe drug-likeness,
not whether a molecule fits the EGFR ATP pocket. The fingerprints carry the
structural detail the descriptors cannot.

## The split is the result

ChEMBL is built from medicinal-chemistry campaigns: pick one scaffold, make twenty
analogues with a substituent moved around the ring, assay them all. The 780
compounds here contain only **212 distinct Murcko scaffolds**. The largest single
scaffold accounts for **64 compounds**, 8% of the dataset, and 127 scaffolds appear
just once.

A random split cuts straight through those families. Analogue 7 lands in training,
analogue 8 in test, and the model scores well by recognising a molecule it has
effectively already memorised. A **scaffold split** sends whole scaffold groups to
one side or the other, so the test set is chemistry the model has genuinely never
encountered — which is what a real screening campaign looks like.

Both splits target 80/20. The random split gives exactly 624/156; the scaffold
split gives **640/140**, because whole groups cannot be cut in half to hit a target.

| | random split | scaffold split | drop |
|---|---|---|---|
| logistic regression — accuracy | 0.859 | **0.671** | −18.8 |
| logistic regression — ROC-AUC | 0.940 | **0.740** | −20.0 |
| random forest — accuracy | 0.904 | **0.750** | −15.4 |
| random forest — ROC-AUC | 0.953 | **0.810** | −14.3 |

Same data, same features, same models, same code. Only the splitting rule changed.
Roughly 15–19 points of the random-split performance was leakage.

**The scaffold numbers are the honest ones** and the only ones that say anything
about new chemistry. Confusion matrices for all four runs are in `results/figures/`, one PNG each, written by `src/model.py`.

Two observations worth stating carefully:

- **Neither model is immune.** The leakage lived in the data, not in the choice of
  algorithm.
- **The forest fell less than logistic regression** (−15.4 against −18.8), which is
  the opposite of the usual expectation that a more flexible model memorises more.
  A plausible explanation is that logistic regression leans on a small number of
  individual bits, and those tend to be scaffold-specific, while the forest spreads
  its decision across many weak bits. That is a hypothesis, not a demonstrated
  cause.

**Floor for comparison:** answering "inactive" to everything scores 0.564 on the
random split. Both models memorise their training set almost perfectly — train
accuracy 0.99+ throughout — and the train/test gap is the part that does not
generalise, expected with 2048 features and 640 training compounds.

**Recall was prioritised over precision.** A false alarm costs an assay plate; a
missed binder costs a compound that would have worked. The default 0.5 threshold is
kept, but lowering it to trade precision for recall would be defensible here.

## Virtual screening

The project so far only reports numbers. This section makes it do something: rank
compounds nobody has tested against EGFR.

**The library.** 2803 approved drugs (ChEMBL `max_phase=4`), at
`data/raw/screening_library.csv`. Every SMILES was canonicalised through RDKit on
both sides and compared against the 780 training compounds, **including salt
forms** — the parent structure is compared after stripping to the largest fragment.
Six compounds were removed as overlaps, among them erlotinib, whose hydrochloride
salt initially slipped past a naive canonical-SMILES match. Compounds outside
150–900 Da were dropped, since the model never saw peptides or polymers.

That filter is what makes the exercise meaningful. Screening a compound the model
trained on just replays a memorised answer. It also means the obvious wins are
deliberately unavailable: the famous EGFR drugs in the training data cannot be
"rediscovered".

Three API pages failed during the download, so this is roughly 2800 of ChEMBL's
~4200 approved drugs — a representative sample, not the complete set.

One flaw remains: **salt forms of the same drug are still separate rows**.
Deduplication ran on the full canonical SMILES, so afatinib and afatinib dimaleate
both survive and occupy two of the top 20 slots. The overlap check against the
training set does strip salts, so nothing leaked; the ranking is simply less
informative than 20 rows suggests. Deduplicating on parent structure would fix it.

**The screen.** The scaffold-split random forest (AUC 0.810) assigns each library
compound a probability of being EGFR-active. Full ranking in
`results/screening_top20.csv`.

| rank | compound | probability | what it actually is |
|---|---|---|---|
| 1 | afatinib | 0.837 | **approved EGFR inhibitor** |
| 2 | afatinib dimaleate | 0.833 | the same molecule as a salt |
| 3 | dacomitinib (anhydrous) | 0.767 | **approved EGFR inhibitor** |
| 5 | tucatinib | 0.677 | HER2 inhibitor — same ErbB receptor family |
| 6 | macitentan | 0.667 | endothelin antagonist, not a kinase inhibitor |
| 8 | idelalisib | 0.570 | PI3K inhibitor |
| 9 | fedratinib | 0.547 | JAK2 inhibitor |
| 11 | sulfadoxine | 0.503 | sulfonamide antibiotic |
| 12 | ibrutinib | 0.493 | BTK inhibitor |
| 15 | brigatinib | 0.460 | ALK inhibitor |

**What this says.** The model recovered two approved EGFR drugs it had never seen,
and put them at the very top. That is real chemical knowledge, not noise — it
learned the flat aromatic hinge-binding shape that ATP-competitive inhibitors share.

But the rest of the top 20 is dominated by kinase inhibitors for entirely different
targets — PI3K, JAK2, BTK, ALK, ROCK, IDH2 — plus a few non-kinases that happen to
share a sulfonamide-bearing aromatic core.

**So this is a kinase-likeness model, not an EGFR-selectivity model.** The reason is
in the training data: every inactive came from an EGFR assay, so the model was never
once shown "potent at JAK2, inactive at EGFR". Nobody taught it the distinction, so
it did not learn it. Fixing that would mean adding actives from other kinases as
negatives.

**A high score here is a hypothesis worth testing, not a discovery.** None of these
compounds was assayed against EGFR in this work, the model has never seen a protein
structure, and the 0.810 AUC sets how far the ranking should be trusted.

### Does it reject what it should?

Recovering afatinib proves less than it looks. A model that called *everything*
active would also rank afatinib first. The ranking only means something if the
bottom of the list is sensible too, so the same 2803 drugs were checked for what
the model rejects.

**It is not trigger-happy.** Of 2803 approved drugs, only **11** score above 0.5,
and the median probability is **0.12**.

| negative control | probability |
|---|---|
| warfarin | 0.030 |
| metformin | 0.040 |
| ibuprofen | 0.067 |
| morphine | 0.077 |
| caffeine | 0.133 |
| atorvastatin | 0.143 |

The bottom of the whole library is inorganic salts and simple molecules —
potassium phosphate, sodium phosphate, chloral hydrate — all at 0.003.

**The number that matters most:** 44% of the training set was active, yet the model
calls only 0.4% of random approved drugs active. It did not learn that actives are
common. It learned that EGFR inhibitors are a narrow, specific kind of molecule,
and that almost nothing in a pharmacy looks like one.

Positives alone would not have shown that. The pair is the argument.

## Which fragments the model relies on

`feature_importances_` was taken from the **scaffold-split** forest, not the
random-split one. The random-split model scored higher (0.904 / 0.953), but part
of that score came from recognising analogue series it had already seen, so the
bits it leans on would partly be series markers rather than chemistry. The
scaffold model had to generalise to unseen scaffolds, so its bits are the more
honest ones.

The ten highest-weighted bits, with how often each fires and in which class:

| bit | fires | in actives | in inactives | environment |
|---|---|---|---|---|
| 491 | 347 | 283 | 64 | `cNc` — NH joined to an aromatic ring |
| 794 | 180 | 169 | 11 | `cnc(Nc)c(c)c` — anilino NH on a pyrimidine ring |
| 1367 | 264 | 245 | 19 | `cc(N)ncn` — amino-pyrimidine |
| 1226 | 207 | 194 | 13 | `cc(c)ncn` — pyrimidine fused to a ring |
| 1810 | 311 | 264 | 47 | `cncnc` — the two ring nitrogens |
| 888 | 237 | 213 | 24 | `cc(c)Nc(c)n` |
| 329 | 262 | 226 | 36 | `ccc(cc)Nc` |
| 708 | 278 | 249 | 29 | `cc(n)N` |
| 489 | 315 | 264 | 51 | `ncn` |
| 1452 | 484 | 316 | 168 | `cnc` |

Every one of them sits in the **quinazoline core or the anilino NH attached to
it** — the scaffold gefitinib, erlotinib and afatinib are all built on, and the
part that makes the hinge contact in the ATP pocket. Bit 794 is the clearest:
169 actives against 11 inactives.

**What this does and does not show.** Importance says the forest *used* a bit; it
does not say the bit means anything. A fragment shared by one large analogue
series would score just as high while teaching nothing about binding. The reason
to believe these is that the chemistry checks out independently: the fragments
are the known EGFR pharmacophore, not decoration on a side chain.

One SVG per bit is written to `results/figures/bit_<n>.svg`, each showing a
molecule from the dataset with that fragment highlighted.

## Regression on pIC50

The pIC50 > 6 cutoff is an arbitrary line through a continuous quantity: a compound
at 5.99 and one at 6.01 are near-identical molecules forced into opposite classes.
Predicting the number directly avoids discarding that information. Same features,
same scaffold split, only the target changes.

| model | RMSE | typical error in IC50 | R² |
|---|---|---|---|
| Ridge | 0.900 | ~8× out | 0.367 |
| random forest | **0.853** | **~7× out** | **0.432** |

RMSE is in pIC50 units, and one pIC50 unit is a tenfold change in potency. An RMSE
of 0.853 means that when the model predicts 100 nM, the truth is typically somewhere
between about 14 nM and 700 nM. Useful for deciding whether a compound is worth
making; useless for choosing between two analogues, since real medicinal-chemistry
decisions turn on 2–3 fold differences that sit well inside this error.

R² of 0.432 means 43% of the variation in potency is explained; always guessing the
dataset mean would score 0.

The forest beats Ridge by only ~6 points of R². Ridge can only sum fixed
per-fragment contributions, while a forest can capture interactions — a substituent
that helps in one scaffold and hurts in another. That the gain is small suggests the
ceiling lies in the **features**, not the model: 2048 binary substructure flags
record what is in a molecule, not how it sits in a binding pocket.

**Does predicting the number and then thresholding beat classifying directly?** No.
Cutting the forest's predicted pIC50 at 6 gives **0.66** accuracy, against **0.750**
for the classifier trained directly on the labels. Regression is the harder task,
and collapsing its output back into classes discards the extra information without
recovering the accuracy lost.

## Does a bigger fingerprint help?

2048 bits means distinct substructures can collide onto the same bit. Rerunning
everything at 8192 bits (`src/fingerprint_width.py`, **random split**):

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
and the wider matrix only worsens the features-to-compounds ratio already driving
the overfitting gap.

## How to run

Replicate the environment first:

```
conda env create -f environment.yml
conda activate chembl
```

Then run the pipeline, then the model:

```
python src/pipeline.py      # clean, label, descriptors, fingerprints, figures
python src/model.py         # both splits, four runs, screening, regression
python src/fingerprint_width.py     # 2048 vs 8192 bit comparison
```

`src/check_raw_file.py` is a small standalone check on the raw download: it counts how many
lines carry a usable IC50 (979 good, 21 empty out of 1000).

Requires pandas, numpy, matplotlib, rdkit and scikit-learn — all in
`environment.yml`. `data/raw/` is read-only input. Everything in
`data/processed/` and every figure in `results/figures/` is regenerated by these
scripts, so a fresh clone reproduces all of it; the figures are committed as well
so the README can be read without running anything.

Verified on 29 Dec 2026 from a clean state: `data/processed/` was emptied and all
four scripts rerun. Every number quoted in this README came back identical.

## Limitations

- **It is a kinase-likeness model, not an EGFR model.** The screening section shows
  this directly: inhibitors of PI3K, JAK2, BTK and ALK rank nearly as high as EGFR
  drugs. Every negative in the training data came from an EGFR assay, so the model
  was never shown a potent compound that misses EGFR specifically.
- **140 test compounds is a small exam.** Differences of a few points between models
  are not reliably distinguishable.
- **pIC50 > 6 is an arbitrary line.** Nothing physical happens at 1 µM. The
  regression section addresses this, and shows the classifier still wins.
- **The spike at pIC50 ≈ 5 is an artefact.** Most assays stop at 10 µM, and
  compounds that showed no effect are recorded at that ceiling. Those values are
  censored, not measured.
- **Fingerprints are two-dimensional.** They record which substructures are present,
  not conformation, stereochemistry in three dimensions, or how the molecule sits in
  the pocket. This is most likely what limits the regression R² to 0.43.
- **Potency is not efficacy.** The model can only speak to target binding. Whether a
  compound is absorbed, survives first-pass metabolism, reaches the tumour or is safe
  (ADMET) is outside what this data can say.
- Single target, single assay type; results do not transfer to other kinases.

## Next

- Docking the 20 most and 20 least potent compounds into an EGFR crystal structure
  (1M17 / 4HJO / 2ITY) with AutoDock Vina, and correlating the scores against
  measured pIC50 — a structure-based comparison against this ligand-based model.
