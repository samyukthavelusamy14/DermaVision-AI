
import pandas as pd

cases = pd.read_csv("dataset/metadata/scin_cases.csv")
labels = pd.read_csv("dataset/metadata/scin_labels.csv")

print("\n========== SCIN CASES ==========")
print("Total rows:", len(cases))
print("Columns:", list(cases.columns))
print("\nFirst 5 rows:")
print(cases.head().to_string())

print("\n========== SCIN LABELS ==========")
print("Total rows:", len(labels))
print("Columns:", list(labels.columns))
print("\nFirst 5 rows:")
print(labels.head().to_string())

print("\n========== MISSING VALUES ==========")
print(labels.isnull().sum())
