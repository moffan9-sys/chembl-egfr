# EGFR activity prediction: classification, scaffold split, virtual screening, regression.
#
# Run from the repo root:  python src/model.py
# All paths below are relative to that, so the script works from a fresh clone.
#
# The script answers four questions, in order:
#   1. Can fingerprints predict EGFR activity at all?          (random split)
#   2. How much of that was leakage from chemical series?      (scaffold split)
#   3. Can the model rank approved drugs it has never seen?    (virtual screening)
#   4. Can it predict the pIC50 number instead of a label?     (regression)

import pandas as pd
import numpy as np
from rdkit import Chem
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupShuffleSplit
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFingerprintGenerator
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error


# ---------------------------------------------------------------- load data
# library: 2803 approved drugs (ChEMBL max_phase=4), filtered so none of them
#          appears in the 780 training compounds, salts included in the check.
# df:      the 780 EGFR compounds with measured IC50, built by pipeline.py.
library = pd.read_csv("data/raw/screening_library.csv")
df = pd.read_csv("data/processed/egfr_processed.csv")

# A SMILES is text. RDKit has to parse it into a Mol object (atoms, bonds,
# rings) before anything chemical can be computed from it.
df["mol"] = df["SMILES"].apply(Chem.MolFromSmiles)
library["mol"] = library["smiles"].apply(Chem.MolFromSmiles)


# The Murcko scaffold is the molecule with every side chain stripped off:
# only the ring systems and the linkers between them survive. Twenty analogues
# from one medicinal-chemistry series collapse to the same scaffold string,
# which is what makes them groupable further down.
df["scaffold"] =df["SMILES"].apply(MurckoScaffold.MurckoScaffoldSmiles)


# ------------------------------------------------------------- fingerprints
# A Morgan fingerprint turns a molecule into 2048 yes/no bits, each standing
# for one substructure. radius=2 means "atom plus everything within 2 bonds".
#
# The same `gen` must be reused for the screening library below. A bit number
# only means something relative to the radius and size it was made with, so a
# second generator with different settings would produce columns that do not
# line up with the training data -- and the model would return confident
# nonsense without raising an error.
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
x = np.stack(df["mol"].apply(gen.GetFingerprintAsNumPy))
y = df["active"]

x_library = np.stack(library["mol"].apply(gen.GetFingerprintAsNumPy))



# -------------------------------------------------- split 1: random (naive)
# stratify=y keeps the active/inactive ratio the same in both halves.
# This split is kept only as the optimistic comparison: it cuts chemical
# series in half, so the test set contains near-copies of training compounds.
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

# Numbers for this model are printed further down by ml_prediction() instead.
# print(confusion_matrix(y_test, y_pred, labels=[False, True]))
# print(classification_report(y_test, y_pred))
# print("ROC-AUC:", roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]))
# print("train accuracy:", model.score(x_train, y_train))
# print("test accuracy:", model.score(x_test, y_test))
# print((y_test == y_pred).sum())


# labels=[False, True] fixes the order of the axes: inactive first, active
# second. Every confusion matrix in this file uses the same order, otherwise
# two matrices cannot be compared by eye.
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    labels=[False, True],
    display_labels=["inactive", "active"],
    colorbar=False,
    cmap="Blues",
)
plt.title("EGFR activity prediction - test set (n=156)")
plt.xlabel("model predicted")
plt.ylabel("experimental truth")
plt.tight_layout()
# Each model writes its own file, or the second would overwrite the first.
plt.savefig("results/figures/Logistic_Regression_confusion_matrix.png", dpi=150)
plt.close()

new_model = RandomForestClassifier(n_estimators = 300, random_state=42, n_jobs=1)
new_model.fit(x_train, y_train)
y_prediction = new_model.predict(x_test)

# print(confusion_matrix(y_test, y_prediction, labels=[False, True]))
# print(classification_report(y_test, y_prediction))
# print("ROC-AUC:", roc_auc_score(y_test, new_model.predict_proba(x_test)[:, 1]))
# print("train accuracy:", new_model.score(x_train, y_train))
# print("test accuracy:", new_model.score(x_test, y_test))
# print((y_test == y_prediction).sum())


ConfusionMatrixDisplay.from_predictions(
    y_test, y_prediction,
    labels=[False, True],
    display_labels=["inactive", "active"],
    colorbar=False,
    cmap="Blues",
)
plt.title("EGFR activity prediction - test set (n=156)")
plt.xlabel("model predicted")
plt.ylabel("experimental truth")
plt.tight_layout()
plt.savefig("results/figures/Random_forest_confusion_matrix.png", dpi=150)
plt.close()


# ----------------------------------------------- split 2: scaffold (honest)
# GroupShuffleSplit guarantees that every compound sharing a scaffold lands on
# the same side of the split. The test set is then chemistry the model has
# genuinely never seen, which is what a real screening campaign looks like.
#
# .split() is a generator, so next() pulls the single split out of it.
# It returns row POSITIONS, not arrays -- the slicing is done by hand below.
# 780 compounds hold only 212 distinct scaffolds, largest group 64 compounds.
# Result: 640 train / 140 test, not 624/156 -- whole groups cannot be cut.
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(x, y, groups=df["scaffold"]))
# x is numpy (plain brackets), y is a pandas Series (.iloc for positions).
# Plain y[train_idx] would match index LABELS, not positions: a silent bug.
x_train_scaf = x[train_idx]
y_train_scaf = y.iloc[train_idx]
x_test_scaf = x[test_idx]
y_test_scaf = y.iloc[test_idx]




# ------------------------------------------------------ shared evaluation
# One function for all four runs, so every model is scored identically.
# `model` arrives already configured but unfitted, which is why the differing
# constructor arguments (max_iter, n_estimators) live at the call site.
# The fitted model is returned as well, so it can be reused for screening.

def ml_prediction(model, x_train, x_test, y_train, y_test, name):
    print(f"The splitting mode used is {name}")
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    conf_matrix = confusion_matrix(y_test, y_pred, labels=[False, True])
    report = classification_report(y_test, y_pred)
    # predict_proba gives P(inactive), P(active); column 1 is the active one
    # because model.classes_ is [False True]. AUC needs the probability, not
    # the hard label: it measures ranking, not a decision at a 0.5 cutoff.
    auc_score = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
    train_score = model.score(x_train, y_train)
    test_score = model.score(x_test, y_test)
    return model, y_pred, conf_matrix, report, auc_score, train_score, test_score


# Results (28 Dec 2026), test accuracy / ROC-AUC:
#   logreg   random 0.859 / 0.940   scaffold 0.671 / 0.740
#   forest   random 0.904 / 0.953   scaffold 0.750 / 0.810
# The scaffold numbers are the honest ones. The ~15-19 point drop is the size
# of the leakage in the random split, not a flaw in the models.
logreg_random = ml_prediction(LogisticRegression(max_iter=1000), x_train, x_test, y_train, y_test, "logreg - random")
logreg_scaffold = ml_prediction(LogisticRegression(max_iter=1000), x_train_scaf, x_test_scaf, y_train_scaf, y_test_scaf, "logreg - scaffold splitting")
forest_random = ml_prediction(RandomForestClassifier(n_estimators=300, random_state=42), x_train, x_test, y_train, y_test, "forest - random")
forest_scaffold = ml_prediction(RandomForestClassifier(n_estimators=300, random_state=42), x_train_scaf, x_test_scaf, y_train_scaf, y_test_scaf, "forest - scaffold")


# ------------------------------------------------------ virtual screening
# Rank 2803 approved drugs the model has never seen. Position 0 of the tuple
# is the fitted scaffold forest -- the honest model, AUC 0.810.
#
# predict_proba, not predict: a ranking needs a number, and .predict() would
# only return True/False with no way to order the hits.
screening_model = forest_scaffold[0]
probabilities = screening_model.predict_proba(x_library)[:, 1]
library["probability"] = probabilities
top20 = library.sort_values("probability", ascending= False).head(20)
# The mol column holds RDKit objects, which cannot be written to CSV, so only
# the text columns are kept. index=False drops the stale library row numbers.
top20_screened = top20[["chembl_id", "pref_name", "probability"]]



top20_screened.to_csv("results/screening_top20.csv", index = False)

# Sanity check on the output: afatinib, dacomitinib (approved EGFR drugs the
# model never saw) and tucatinib (HER2, same receptor family) rank at the top.
# But so do ibrutinib, idelalisib, fedratinib and brigatinib -- kinase
# inhibitors for other targets entirely. The inactives all came from EGFR
# assays, so the model was never shown "potent at JAK2, inactive at EGFR".
# It therefore learned kinase-likeness, not EGFR selectivity.

## Regression for the pIC50 values
# pIC50 > 6 is an arbitrary line through a continuous quantity: 5.99 and 6.01
# are near-identical molecules forced into opposite classes. Predicting the
# number itself avoids throwing that information away.
# Same x, same scaffold split indices -- only the target changes.
val = df["pIC50"]
x_train_regr = x[train_idx]
y_train_regr = val.iloc[train_idx]
x_test_regr = x[test_idx]
y_test_regr = val.iloc[test_idx]

# Ridge is linear regression that penalises large coefficients. With 2048
# features and 640 samples, plain linear regression would fit noise.
reg_model = Ridge()
reg_model.fit(x_train_regr,y_train_regr)
y_pred_regr = reg_model.predict(x_test_regr)

# RMSE is in pIC50 units, and one pIC50 unit is a tenfold change in potency.
# RMSE 0.900 -> 10**0.900 ~ 8x out in IC50 on a typical compound.
# R2 0.367   -> 37% of the variation explained; 0 would equal always guessing
#               the mean. Note: squared=False was removed in sklearn 1.6.
rmse = np.sqrt(mean_squared_error(y_test_regr, y_pred_regr))
r2 = r2_score(y_test_regr, y_pred_regr)
print("RMSE:", rmse, "R2:", r2)

# Threshold the predicted numbers at the same cutoff to get labels back, so
# regression-then-threshold can be compared against direct classification.
active_pred = y_pred_regr > 6
actual_active = y_test_regr > 6

##Regression using Random forest
# Ridge can only add fixed per-fragment contributions. A forest can capture
# interactions ("this bit matters only when that bit is also present"), which
# is closer to how substituent effects actually work in chemistry.
# RMSE 0.853 -> ~7x out. R2 0.432. Better than Ridge, but only by ~6 points:
# most of the ceiling is in the fingerprints, not in the choice of model.
model_rf_reg = RandomForestRegressor(n_estimators=300, random_state=42)
model_rf_reg.fit(x_train_regr,y_train_regr)
y_pred_rf_regr = model_rf_reg.predict(x_test_regr)

rmse_rf = np.sqrt(mean_squared_error(y_test_regr, y_pred_rf_regr))
r2_rf = r2_score(y_test_regr, y_pred_rf_regr)
print("RMSE:", rmse_rf, "R2:", r2_rf)
