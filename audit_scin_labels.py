
import pandas as pd
import ast

cases = pd.read_csv(
    "dataset/metadata/scin_cases.csv",
    dtype={"case_id": str}
)

labels = pd.read_csv(
    "dataset/metadata/scin_labels.csv",
    dtype={"case_id": str}
)

df = pd.merge(cases, labels, on="case_id")

targets = [
    "Acne",
    "Post-Inflammatory hyperpigmentation"
]

image_columns = [
    "image_1_path",
    "image_2_path",
    "image_3_path"
]

results = {name: [] for name in targets}

for _, row in df.iterrows():
    try:
        conditions = ast.literal_eval(
            str(row["weighted_skin_condition_label"])
        )

        if not isinstance(conditions, dict):
            continue

        for target in targets:
            if target in conditions:
                images = [
                    row[col] for col in image_columns
                    if pd.notna(row[col])
                ]

                results[target].append({
                    "case_id": row["case_id"],
                    "images": images,
                    "all_labels": list(conditions.keys())
                })

    except (ValueError, SyntaxError, TypeError):
        continue

for target, records in results.items():
    print("\n==============================")
    print("CONDITION:", target)
    print("Unique cases:", len(records))
    print(
        "Image paths:",
        sum(len(r["images"]) for r in records)
    )

    print("\nFirst 5 cases:")

    for record in records[:5]:
        print("Case:", record["case_id"])
        print("Labels:", record["all_labels"])
        print("Images:", len(record["images"]))
