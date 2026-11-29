
from google.cloud import storage

try:
    client = storage.Client.create_anonymous_client()

    bucket = client.bucket("dx-scin-public-data")

    print("Checking SCIN public image bucket...")

    blobs = bucket.list_blobs(max_results=5)

    count = 0

    for blob in blobs:
        print("Found:", blob.name)
        count += 1

    if count == 0:
        print("No files returned. Check access or bucket listing.")

    else:
        print("\nSUCCESS: SCIN bucket is accessible!")

except Exception as e:
    print("ERROR:", e)
