#Cleaning and filtering the dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df = pd.read_csv('data/raw/egfr_ic50.tsv', sep='\t', header=None,
                 names=["Chembl", "SMILES", "IC50", "UNIT"])
assert df.groupby("Chembl")["SMILES"].nunique.max()

df_clean  = df.dropna(subset=["IC50"])                        # 1000 → 979 rows
df_median = df_clean.groupby(["Chembl","SMILES"])["IC50"].median().reset_index()   # 979 → 780

df_median["pIC50"]  = -np.log10(df_median["IC50"] * 1e-9)     # label as a number
df_median["active"] = df_median["pIC50"] > 6                  # label as yes/no
df_median.to_csv("data/processed/egfr_processed.csv", index=False)
plt.hist(df_median["pIC50"], bins = 30)
plt.xlabel("pIC50 score")
plt.ylabel("Distribution")
plt.title("pIC50 Score distribution")
plt.axvline(6, color = "red")
plt.savefig("results/figures/pIC50_distribution.png", dpi = 150)


