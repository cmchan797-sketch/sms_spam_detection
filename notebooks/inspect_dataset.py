import pandas as pd
data = pd.read_csv(
    "dataset/spam.csv",
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)
print("Dataset shape:", data.shape)
print("\nFirst five rows:")
print(data.head())
print("\nLabel counts:")
print(data["label"].value_counts())
print("\nMissing values:")
print(data.isnull().sum())