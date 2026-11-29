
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

targets = [
    "Acne",
    "Post-Inflammatory hyperpigmentation"
]

records = []

for _, row in df.iterrows():

    try:
        conditions = ast.literal_eval(
            str(row["weighted_skin_condition_label"])
        )

        if not isinstance(conditions, dict):
            continue

        matched = [
            target for target in targets
            if target in conditions
        ]

        if not matched:
            continue

        for column in image_columns:

            image_path = row[column]

            if pd.notna(image_path):

                records.append({
                    "case_id": row["case_id"],
                    "image_path": image_path,
                    "acne": int("Acne" in conditions),
                    "pigmentation": int(
                        "Post-Inflammatory hyperpigmentation"
                        in conditions
                    ),
                    "all_labels": "; ".join(
                        conditions.keys()
                    )
                })

    except (ValueError, SyntaxError, TypeError):
        continue

result = pd.DataFrame(records)

result = result.drop_duplicates(
    subset=["image_path"]
)

output = Path("dataset/metadata")
output.mkdir(parents=True, exist_ok=True)

result.to_csv(
    output / "scin_candidate_manifest.csv",
    index=False
)

print("\n===== CANDIDATE MANIFEST =====")
print("Total unique image paths:", len(result))
print("Unique cases:", result["case_id"].nunique())

print("\nAcne-positive images:",
      result["acne"].sum())

print("Pigmentation-positive images:",
      result["pigmentation"].sum())

print("\nUnique cases by target:")
print(
    result.groupby(
        ["acne", "pigmentation"]
    )["case_id"].nunique()
)

print("\nSaved: dataset/metadata/scin_candidate_manifest.csv")
