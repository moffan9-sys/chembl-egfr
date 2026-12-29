"""Does a bigger fingerprint help?

Block D of Day 5: rebuild the Morgan fingerprints at 8192 bits instead of 2048
and rerun both models on the identical train/test split. Only the number of
bits changes, so any difference in score is down to that and nothing else.
"""

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score

df = pd.read_csv("data/processed/egfr_processed.csv")
df["mol"] = df["SMILES"].apply(Chem.MolFromSmiles)
y = df["active"]

# Split the ROW NUMBERS once, not the fingerprints. Every fingerprint size then
# gets handed exactly the same molecules, so the comparison is fair.
rows = np.arange(len(df))
rows_train, rows_test = train_test_split(
    rows, test_size=0.2, random_state=42, stratify=y
)
y_train = y.iloc[rows_train]
y_test = y.iloc[rows_test]


def fingerprints(n_bits):
    """All 780 molecules as an n_bits-wide 0/1 matrix."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)
    return np.stack(df["mol"].apply(gen.GetFingerprintAsNumPy))


def evaluate(name, model, x_train, x_test):
    """Fit, predict, print the numbers that matter."""
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    auc = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
    cm = confusion_matrix(y_test, y_pred, labels=[False, True])

    print(f"\n{name}")
    print(f"  confusion matrix   {cm.tolist()}")
    print(f"  train accuracy     {model.score(x_train, y_train):.3f}")
    print(f"  test accuracy      {model.score(x_test, y_test):.3f}")
    print(f"  ROC-AUC            {auc:.3f}")


for n_bits in (2048, 8192):
    x = fingerprints(n_bits)
    used = (x.sum(axis=0) > 0).sum()

    print(f"\n===== {n_bits} bits =====")
    print(f"  bits ever set across all 780 molecules: {used} of {n_bits}")
    print(f"  columns that are always zero:           {n_bits - used}")

    x_train = x[rows_train]
    x_test = x[rows_test]

    evaluate("logistic regression", LogisticRegression(max_iter=1000), x_train, x_test)
    evaluate(
        "random forest",
        RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        x_train,
        x_test,
    )
