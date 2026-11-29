
import pandas as pd
import ast

file_path = "dataset/metadata/scin_labels.csv"

df = pd.read_csv(file_path)

label_counts = {}

for value in df["weighted_skin_condition_label"]:
    try:
        labels = ast.literal_eval(value)

        if isinstance(labels, dict):
            for condition in labels:
                label_counts[condition] = (
                    label_counts.get(condition, 0) + 1
                )
    except (ValueError, SyntaxError, TypeError):
        continue

print("\n===== SCIN SKIN CONDITION COUNTS =====")

for condition, count in sorted(
    label_counts.items(),
    key=lambda item: item[1],
    reverse=True
):
    print(f"{condition}: {count}")

print("\n===== RELEVANT CONDITIONS =====")

for condition, count in label_counts.items():
    if any(word in condition.lower() for word in [
        "acne", "pigment", "melasma", "hyperpigmentation"
    ]):
        print(f"{condition}: {count}")

print("\nTotal unique condition labels:", len(label_counts))
