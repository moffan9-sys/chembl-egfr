
import pandas as pd
import numpy as np

df = pd.read_csv('data/raw/egfr_ic50.tsv', sep='\t', header=None,
                 names=["Chembl", "SMILES", "IC50", "UNIT"])

df_clean  = df.dropna(subset=["IC50"])                        # 1000 → 979 rows
df_median = df_clean.groupby("Chembl")["IC50"].median().reset_index()   # 979 → 780

df_median["pIC50"]  = -np.log10(df_median["IC50"] * 1e-9)     # label as a number
df_median["active"] = df_median["pIC50"] > 6                  # label as yes/no


print(df_median["active"].value_counts())