import numpy as np
import pandas as pd
from pathlib import Path

dfs = []
for f in sorted(Path("data/parquet").glob("*.parquet")):
    d = pd.read_parquet(f)
    d["day"] = f.stem.split("-")[0]
    dfs.append(d)
df = pd.concat(dfs, ignore_index=True)
print("1) raw:", df.shape)

# إصلاح رموز التسميات
df["Label"] = df["Label"].str.replace(r"[^\x20-\x7E]+", "-", regex=True)

# قيم لانهائية وناقصة
df = df.replace([np.inf, -np.inf], np.nan)
n = len(df)
df = df.dropna()
print("2) dropped NaN/inf rows:", n - len(df))

# تكرارات
n = len(df)
df = df.drop_duplicates()
print("3) dropped duplicates:", n - len(df))

# أعمدة ثابتة
feats = [c for c in df.columns if c not in ("Label", "day")]
const = [c for c in feats if df[c].nunique() <= 1]
df = df.drop(columns=const)
print("4) constant cols dropped:", const)

print("final:", df.shape)
print(df["Label"].value_counts())

df.to_parquet("data/clean.parquet", index=False)