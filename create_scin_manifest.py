
import pandas as pd
import ast
from pathlib import Path

cases = pd.read_csv(
    "dataset/metadata/scin_cases.csv",
    dtype={"case_id": str}
)

labels = pd.read_csv(
    "dataset/metadata/scin_labels.csv",
    dtype={"case_id": str}
)

df = pd.merge(cases, labels, on="case_id")

image_columns = [
    "image_1_path",
    "image_2_path",
    "image_3_path"
]

manifest = []

for _, row in df.iterrows():

    try:
        conditions = ast.literal_eval(
            str(row["weighted_skin_condition_label"])
        )

        if not isinstance(conditions, dict):
            continue

        condition_names = set(conditions.keys())

        if condition_names == {"Acne"}:
            category = "acne"

        elif condition_names == {
            "Post-Inflammatory hyperpigmentation"
        }:
            category = "pigmentation"

        else:
            continue

        for column in image_columns:
            image_path = row[column]

            if pd.notna(image_path):
                manifest.append({
                    "case_id": row["case_id"],
                    "image_path": image_path,
                    "class_name": category
                })

    except (ValueError, SyntaxError, TypeError):
        continue

result = pd.DataFrame(manifest)

Path("dataset/metadata").mkdir(
    parents=True, exist_ok=True
)

result.to_csv(
    "dataset/metadata/scin_selected_manifest.csv",
    index=False
)

print("\n===== MANIFEST CREATED =====")
print("Total selected image paths:", len(result))

if not result.empty:
    print("\nImages per class:")
    print(result["class_name"].value_counts())

    print("\nUnique cases per class:")
    print(
        result.groupby("class_name")["case_id"].nunique()
    )

print("\nSaved to:")
print("dataset/metadata/scin_selected_manifest.csv")
