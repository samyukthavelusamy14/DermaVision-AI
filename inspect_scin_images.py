
import pandas as pd
import ast

# Load SCIN metadata
cases = pd.read_csv(
    "dataset/metadata/scin_cases.csv",
    dtype={"case_id": str}
)

labels = pd.read_csv(
    "dataset/metadata/scin_labels.csv",
    dtype={"case_id": str}
)

# Connect images and labels using case_id
df = pd.merge(cases, labels, on="case_id")

image_columns = [
    "image_1_path",
    "image_2_path",
    "image_3_path"
]

print("\n===== SCIN IMAGE INFORMATION =====")

for column in image_columns:
    print(column, ":", df[column].notna().sum())

print("\nTotal cases:", len(df))
print(
    "Total image paths:",
    df[image_columns].notna().sum().sum()
)

print("\n===== SAMPLE IMAGE PATHS =====")

for column in image_columns:
    samples = df[column].dropna().head(3)
    for path in samples:
        print(path)

print("\n===== ACNE AND PIGMENTATION CASES =====")

for _, row in df.iterrows():
    value = row["weighted_skin_condition_label"]

    try:
        condition_labels = ast.literal_eval(value)
        if not isinstance(condition_labels, dict):
            continue

        relevant = [
            name for name in condition_labels
            if any(word in name.lower() for word in [
                "acne",
                "hyperpigmentation",
                "melasma"
            ])
        ]

        if relevant:
            print("\nCase ID:", row["case_id"])
            print("Labels:", relevant)

            for column in image_columns:
                path = row[column]
                if pd.notna(path):
                    print("Image:", path)

    except (ValueError, SyntaxError, TypeError):
        continue
