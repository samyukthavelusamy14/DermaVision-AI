
import pandas as pd
from pathlib import Path
from google.cloud import storage

# Read selected image manifest
manifest_path = Path(
    "dataset/metadata/scin_candidate_manifest.csv"
)

df = pd.read_csv(manifest_path)

# Create download folder
download_folder = Path("dataset/raw_images")
download_folder.mkdir(parents=True, exist_ok=True)

# Connect anonymously to public SCIN bucket
client = storage.Client.create_anonymous_client()
bucket = client.bucket("dx-scin-public-data")

successful = []
failed = []

print("Starting SCIN image download...")
print("Total images:", len(df))

for index, row in df.iterrows():

    image_path = str(row["image_path"])
    case_id = str(row["case_id"])

    try:
        # Keep each case in its own folder
        case_folder = download_folder / case_id
        case_folder.mkdir(parents=True, exist_ok=True)

        filename = Path(image_path).name
        local_path = case_folder / filename

        blob = bucket.blob(image_path)

        if not local_path.exists():
            blob.download_to_filename(str(local_path))

        if not local_path.exists() or local_path.stat().st_size == 0:
            raise RuntimeError("Downloaded file is empty")

        successful.append(str(local_path))

        print(
            f"[{index + 1}/{len(df)}] Downloaded: {filename}"
        )

    except Exception as error:

        failed.append({
            "image_path": image_path,
            "error": str(error)
        })

        print(
            f"[{index + 1}/{len(df)}] FAILED: {image_path}"
        )
        print("Reason:", error)

# Save updated download report
df["local_path"] = [
    str(download_folder / str(row["case_id"]) /
        Path(str(row["image_path"])).name)
    if str(download_folder / str(row["case_id"]) /
           Path(str(row["image_path"])).name) in successful
    else ""
    for _, row in df.iterrows()
]

df.to_csv(
    "dataset/metadata/scin_download_manifest.csv",
    index=False
)

print("\n===== DOWNLOAD SUMMARY =====")
print("Successful downloads:", len(successful))
print("Failed downloads:", len(failed))

if failed:
    pd.DataFrame(failed).to_csv(
        "dataset/metadata/scin_download_errors.csv",
        index=False
    )

print("\nDownload folder:", download_folder)
print("Updated manifest: dataset/metadata/scin_download_manifest.csv")
