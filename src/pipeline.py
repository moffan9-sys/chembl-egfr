# Build the modelling dataset from the raw ChEMBL download.
#
# Run from the repo root:  python src/pipeline.py
# In:  data/raw/egfr_ic50.tsv          1000 rows straight from ChEMBL
# Out: data/processed/egfr_processed.csv   780 unique compounds, ready to model
#      results/figures/pIC50_distribution.png
#
# model.py reads the CSV this writes, so run this first after a fresh clone.

#Cleaning and filtering the dataset
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import rdFingerprintGenerator
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt




# header=None because the raw export has no header row; names= supplies them.
df = pd.read_csv('data/raw/egfr_ic50.tsv', sep='\t', header=None,
                 names=["Chembl", "SMILES", "IC50", "UNIT"])
# Guard against a silent data problem: one ChEMBL id must map to one structure.
# If this ever fails, the groupby below would merge two different molecules.
assert df.groupby("Chembl")["SMILES"].nunique().max() == 1, "Filter the data so each Chembl id has only 1 Smiles"

df_clean  = df.dropna(subset=["IC50"])                        # 1000 → 979 rows
# The same compound is often measured several times. The median is used rather
# than the mean because assay outliers are common and would drag a mean around.
df_median = df_clean.groupby(["Chembl","SMILES"])["IC50"].median().reset_index()   # 979 → 780

# IC50 arrives in nM; 1e-9 converts to molar before the log.
# The minus sign flips the scale so that HIGHER pIC50 = MORE potent.
# One whole pIC50 unit is a tenfold difference in concentration.
df_median["pIC50"]  = -np.log10(df_median["IC50"] * 1e-9)     # label as a number
# 6 == 1000 nM. A conventional cutoff, but an arbitrary line through a
# continuous quantity: see the regression section of model.py.
df_median["active"] = df_median["pIC50"] > 6                  # label as yes/no

# Two cheap text-based features, kept from the Python practice block.
# Neither is used by the model: fingerprints replaced them.
df_median["Length_of_molecule"] = df_median["SMILES"].apply(len)
df_median["n_count"] = df_median["SMILES"].apply(lambda s: s.count("N") + s.count("n"))
# print(df_median.loc[df_median["n_count"] == df_median["n_count"].max()])
# print(df_median["active"].value_counts())
# ~ inverts a boolean Series, so these two are complements: 340 / 440.
actives = df_median.loc[df_median["active"]]
not_active = df_median.loc[~df_median["active"]]

# Two overlaid histograms with the cutoff drawn on, to show that the classes
# are one continuous distribution cut in half, not two separate populations.
plt.hist(actives["pIC50"], bins=30, alpha=0.6, label="active")
plt.hist(not_active["pIC50"], bins=30, alpha=0.6, label="inactive")

plt.xlabel("pIC50")
plt.ylabel("Number of compounds")

plt.title("pIC50 distribution")
plt.axvline(6, color = "red")                                 # the activity cutoff
plt.legend()

plt.savefig("results/figures/pIC50_distribution.png", dpi = 150)
plt.close()


# Parse SMILES text into RDKit Mol objects; everything chemical needs these.
# All 780 parse successfully, checked on 24 Dec.
df_median["mol"] = df_median["SMILES"].apply(Chem.MolFromSmiles)


print(f"The shape of current df is {df_median.shape[0]} rows and {df_median.shape[1]} columns")


# Lipinski-style descriptors. Honest read from 24 Dec: the active and inactive
# distributions overlap almost completely, so these measure drug-likeness,
# not EGFR binding. Kept for the record, not used as model features.
df_median["mol_wt"] = df_median["mol"].apply(Descriptors.MolWt)
df_median["log_p"] = df_median["mol"].apply(Descriptors.MolLogP)
df_median["h_bond_donors"] = df_median["mol"].apply(Descriptors.NumHDonors)
df_median["h_bond_acceptors"] = df_median["mol"].apply(Descriptors.NumHAcceptors)


# The mol column holds RDKit objects, which cannot be written to CSV, so it is
# dropped here. model.py rebuilds it from the SMILES column.
df_median.drop(columns="mol").to_csv("data/processed/egfr_processed.csv", index=False)

# Morgan fingerprints: 780 x 2048 bits. Built again in model.py from the saved
# CSV, so nothing here needs to be written to disk.
gen = rdFingerprintGenerator.GetMorganGenerator(radius = 2, fpSize=2048)
matrix_stack = np.stack(df_median["mol"].apply(gen.GetFingerprintAsNumPy))

bits = pd.DataFrame(matrix_stack)
new_df = pd.concat([df_median,bits], axis = 1)


activ = new_df.loc[new_df["active"]]
n_activ = new_df.loc[~new_df["active"]]
print(activ.shape)
print(n_activ.shape)
