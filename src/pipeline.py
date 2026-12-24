#Cleaning and filtering the dataset
from rdkit import Chem 
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFingerprintGenerator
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
# print(df_median.loc[df_median["n_count"] == df_median["n_count"].max()])
# print(df_median["active"].value_counts())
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
plt.close()


df_median["mol"] = df_median["SMILES"].apply(Chem.MolFromSmiles)


print(f"The shape of current df is {df_median.shape[0]} rows and {df_median.shape[1]} columns")


df_median["mol_wt"] = df_median["mol"].apply(Descriptors.MolWt)
df_median["log_p"] = df_median["mol"].apply(Descriptors.MolLogP)
df_median["h_bond_donors"] = df_median["mol"].apply(Descriptors.NumHDonors)
df_median["h_bond_acceptors"] = df_median["mol"].apply(Descriptors.NumHAcceptors)


df_median.drop(columns="mol").to_csv("data/processed/egfr_processed.csv", index=False)

gen = rdFingerprintGenerator.GetMorganGenerator(radius = 2, fpSize=2048)
matrix_stack = np.stack(df_median["mol"].apply(gen.GetFingerprintAsNumPy))

bits = pd.DataFrame(matrix_stack)
new_df = pd.concat([df_median,bits], axis = 1)


activ = new_df.loc[new_df["active"]]
n_activ = new_df.loc[~new_df["active"]]
print(activ.shape)
print(n_activ.shape)