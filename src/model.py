import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("data/processed/egfr_processed.csv")
df["mol"] = df["SMILES"].apply(Chem.MolFromSmiles)

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
x = np.stack(df["mol"].apply(gen.GetFingerprintAsNumPy))
y = df["active"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

# model = LogisticRegression(max_iter=1000)
# model.fit(x_train, y_train)
# y_pred = model.predict(x_test)

# print(confusion_matrix(y_test, y_pred, labels=[True, False]))
# print(classification_report(y_test, y_pred))
# print("ROC-AUC:", roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]))
# print("train accuracy:", model.score(x_train, y_train))
# print("test accuracy:", model.score(x_test, y_test))
# print((y_test == y_pred).sum())
# ConfusionMatrixDisplay.from_predictions(
#     y_test, y_pred,
#     labels=[False, True],
#     display_labels=["inactive", "active"],
#     colorbar=False,
#     cmap="Blues",
# )
# plt.title("EGFR activity prediction - test set (n=156)")
# plt.xlabel("model predicted")
# plt.ylabel("experimental truth")
# plt.tight_layout()
# plt.savefig("results/figures/confusion_matrix.png", dpi=150)
# plt.show()
# plt.close()

new_model = RandomForestClassifier(n_estimators = 300, random_state=42, n_jobs=1)
new_model.fit(x_train, y_train)
y_prediction = new_model.predict(x_test)

print(confusion_matrix(y_test, y_prediction, labels=[True, False]))
print(classification_report(y_test, y_prediction))
print("ROC-AUC:", roc_auc_score(y_test, new_model.predict_proba(x_test)[:, 1]))
print("train accuracy:", new_model.score(x_train, y_train))
print("test accuracy:", new_model.score(x_test, y_test))
print((y_test == y_prediction).sum())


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
plt.savefig("results/figures/confusion_matrix.png", dpi=150)
plt.show()
plt.close()