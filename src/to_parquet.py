import pandas as pd
from pathlib import Path

raw = Path("data/raw")
out = Path("data/parquet")
out.mkdir(parents=True, exist_ok=True)

for f in sorted(raw.glob("*.csv")):
    df = pd.read_csv(f, encoding="latin1", low_memory=False)
    df.columns = df.columns.str.strip()
    fc = df.select_dtypes("float64").columns
    df[fc] = df[fc].astype("float32")
    df.to_parquet(out / (f.stem + ".parquet"), index=False)
    print(f.name, df.shape)
    print("   ", df["Label"].value_counts().to_dict())

print("Done")