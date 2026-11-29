
from pathlib import Path
from PIL import Image
import pandas as pd

folder = Path("dataset/raw_images")

total = 0
valid = 0
invalid = []

for image_path in folder.rglob("*"):
    if image_path.is_file():
        total += 1

        try:
            with Image.open(image_path) as img:
                img.verify()
            valid += 1

        except Exception as error:
            invalid.append({
                "file": str(image_path),
                "error": str(error)
            })

print("\n===== IMAGE INSPECTION =====")
print("Total files:", total)
print("Valid images:", valid)
print("Invalid images:", len(invalid))

if invalid:
    pd.DataFrame(invalid).to_csv(
        "dataset/metadata/invalid_images.csv",
        index=False
    )

print("\nInspection completed!")
