import pandas as pd

df = pd.read_csv("../../data/raw/data_twitter.csv")

print(f"Total data: {len(df)}")
print(f"\nDistribusi label:")
print(df["rate"].value_counts())

print(f"\nContoh per label:")
for label in df["rate"].unique():
    contoh = df[df["rate"] == label]["chat"].iloc[0]
    print(f"\n[{label}]")
    print(f"  {contoh[:100]}")