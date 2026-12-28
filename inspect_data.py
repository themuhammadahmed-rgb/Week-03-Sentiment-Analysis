import pandas as pd

df = pd.read_csv("data/train.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns)

print("\nMissing values:")
print(df.isnull().sum())

print("\nSentiment distribution:")
print(df["label"].value_counts())

print("\nSentiment percentages:")
print(df["label"].value_counts(normalize=True) * 100)

print("\nUnique sentiment labels:")
print(df["label"].unique())