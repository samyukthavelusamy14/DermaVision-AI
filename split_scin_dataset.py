
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import shutil

# Read downloaded image information
df = pd.read_csv(
    "dataset/metadata/scin_download_manifest.csv"
)

# Keep successfully downloaded images
df = df[df["local_path"].notna() & (df["local_path"] != "")].copy()

# Assign a primary category only for single-target cases.
# Cases with both targets are kept separate for review.
df["class_name"] = "other"

df.loc[
    (df["acne"] == 1) & (df["pigmentation"] == 0),
    "class_name"
] = "acne"

df.loc[
    (df["acne"] == 0) & (df["pigmentation"] == 1),
    "class_name"
] = "pigmentation"

# Exclude cases with both labels from this simple
# single-class training experiment.
df = df[df["class_name"].isin(["acne", "pigmentation"])].copy()

# Split unique cases, not individual images
cases = df[["case_id", "class_name"]].drop_duplicates()

train_cases, temp_cases = train_test_split(
    cases,
    test_size=0.30,
    random_state=42,
    stratify=cases["class_name"]
)

val_cases, test_cases = train_test_split(
    temp_cases,
    test_size=0.50,
    random_state=42,
    stratify=temp_cases["class_name"]
)

splits = {
    "train": train_cases,
    "validation": val_cases,
    "test": test_cases
}

output_root = Path("dataset/processed")

for split_name, split_data in splits.items():

    split_df = df[
        df["case_id"].isin(split_data["case_id"])
    ]

    for _, row in split_df.iterrows():

        source = Path(row["local_path"])

        destination_folder = (
            output_root / split_name / row["class_name"]
        )

        destination_folder.mkdir(
            parents=True,
            exist_ok=True
        )

        destination = (
            destination_folder /
            f"{row['case_id']}_{source.name}"
        )

        shutil.copy2(source, destination)

    print(
        split_name,
        "cases:", split_data["case_id"].nunique(),
        "images:", len(split_df)
    )

print("\nDataset splitting completed!")
