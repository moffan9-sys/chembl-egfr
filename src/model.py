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


library = pd.read_csv("data/raw/screening_library.csv")
df = pd.read_csv("data/processed/egfr_processed.csv")
df["mol"] = df["SMILES"].apply(Chem.MolFromSmiles)
library["mol"] = library["smiles"].apply(Chem.MolFromSmiles)


df["scaffold"] =df["SMILES"].apply(MurckoScaffold.MurckoScaffoldSmiles)


gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
x = np.stack(df["mol"].apply(gen.GetFingerprintAsNumPy))
y = df["active"]

x_library = np.stack(library["mol"].apply(gen.GetFingerprintAsNumPy))



x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

# print(confusion_matrix(y_test, y_pred, labels=[False, True]))
# print(classification_report(y_test, y_pred))
# print("ROC-AUC:", roc_auc_score(y_test, model.predict_proba(x_test)[:, 1]))
# print("train accuracy:", model.score(x_train, y_train))
# print("test accuracy:", model.score(x_test, y_test))
# print((y_test == y_pred).sum())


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


splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(x, y, groups=df["scaffold"]))
x_train_scaf = x[train_idx]
y_train_scaf = y.iloc[train_idx]
x_test_scaf = x[test_idx]
y_test_scaf = y.iloc[test_idx]






def ml_prediction(model, x_train, x_test, y_train, y_test, name):
    print(f"The splitting mode used is {name}")
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    conf_matrix = confusion_matrix(y_test, y_pred, labels=[False, True])
    report = classification_report(y_test, y_pred)
    auc_score = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
    train_score = model.score(x_train, y_train)
    test_score = model.score(x_test, y_test)
    return model, y_pred, conf_matrix, report, auc_score, train_score, test_score


logreg_random = ml_prediction(LogisticRegression(max_iter=1000), x_train, x_test, y_train, y_test, "logreg - random")
logreg_scaffold = ml_prediction(LogisticRegression(max_iter=1000), x_train_scaf, x_test_scaf, y_train_scaf, y_test_scaf, "logreg - scaffold splitting")
forest_random = ml_prediction(RandomForestClassifier(n_estimators=300, random_state=42), x_train, x_test, y_train, y_test, "forest - random")
forest_scaffold = ml_prediction(RandomForestClassifier(n_estimators=300, random_state=42), x_train_scaf, x_test_scaf, y_train_scaf, y_test_scaf, "forest - scaffold")


screening_model = forest_scaffold[0]
probabilities = screening_model.predict_proba(x_library)[:, 1]
library["probability"] = probabilities
top20 = library.sort_values("probability", ascending= False).head(20)
top20_screened = top20[["chembl_id", "pref_name", "probability"]]



top20_screened.to_csv("results/screening_top20.csv", index = False)

## Regression for the pIC50 values
val = df["pIC50"]
x_train_regr = x[train_idx]
y_train_regr = val.iloc[train_idx]
x_test_regr = x[test_idx]
y_test_regr = val.iloc[test_idx]

reg_model = Ridge()
reg_model.fit(x_train_regr,y_train_regr)
y_pred_regr = reg_model.predict(x_test_regr)

rmse = np.sqrt(mean_squared_error(y_test_regr, y_pred_regr))
r2 = r2_score(y_test_regr, y_pred_regr)
print("RMSE:", rmse, "R2:", r2)

active_pred = y_pred_regr > 6
actual_active = y_test_regr > 6

##Regression using Random forest
model_rf_reg = RandomForestRegressor(n_estimators=300, random_state=42)
model_rf_reg.fit(x_train_regr,y_train_regr)
y_pred_rf_regr = model_rf_reg.predict(x_test_regr)

rmse_rf = np.sqrt(mean_squared_error(y_test_regr, y_pred_rf_regr))
r2_rf = r2_score(y_test_regr, y_pred_rf_regr)
print("RMSE:", rmse_rf, "R2:", r2_rf)
