#Cleaning and filtering the dataset
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df = pd.read_csv('data/raw/egfr_ic50.tsv', sep='\t', header=None,
                 names=["Chembl", "SMILES", "IC50", "UNIT"])
assert df.groupby("Chembl")["SMILES"].nunique().max() == 1, "Filter the data so each Chembl id has only 1 Smiles"

df_clean  = df.dropna(subset=["IC50"])                        # 1000 → 979 rows
df_median = df_clean.groupby(["Chembl","SMILES"])["IC50"].median().reset_index()   # 979 → 780

df_median["pIC50"]  = -np.log10(df_median["IC50"] * 1e-9)     # label as a number
df_median["active"] = df_median["pIC50"] > 6                  # label as yes/no

df_median["Length_of_molecule"] = df_median["SMILES"].apply(len)
df_median["n_count"] = df_median["SMILES"].apply(lambda s: s.count("N") + s.count("n"))
df_median.to_csv("data/processed/egfr_processed.csv", index=False)
print(df_median.loc[df_median["n_count"] == df_median["n_count"].max()])
print(df_median["active"].value_counts())
actives = df_median.loc[df_median["active"]]        
not_active = df_median.loc[~df_median["active"]]

plt.hist(actives["pIC50"], bins=30, alpha=0.6, label="active")
plt.hist(not_active["pIC50"], bins=30, alpha=0.6, label="inactive")

plt.xlabel("pIC50")
plt.ylabel("Number of compounds")

plt.title("pIC50 distribution")
plt.axvline(6, color = "red")
plt.legend()

plt.savefig("results/figures/pIC50_distribution.png", dpi = 150)
plt.show()
plt.close()