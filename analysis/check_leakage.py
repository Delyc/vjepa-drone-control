import pandas as pd
import hashlib
from pathlib import Path
from itertools import combinations


def file_hash(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    return h.hexdigest()


files = {}
hashes = {}

for split in ["train", "val", "test"]:

    df = pd.read_csv(f"data/{split}_clips.csv")

    files[split] = {
        str(Path(p).resolve()) for p in df["file"]
    }

    hashes[split] = {
        file_hash(p) for p in files[split]
    }

    print(f"\n{split.upper()}")
    print("Clips:", len(df))
    print("Original videos:", len(files[split]))
    print("Unique video hashes:", len(hashes[split]))


print("\n--- LEAKAGE CHECK ---")

for a, b in combinations(files, 2):

    shared_files = files[a] & files[b]
    shared_hashes = hashes[a] & hashes[b]

    print(f"\n{a} vs {b}")
    print("Shared videos:", len(shared_files))
    print("Duplicate content:", len(shared_hashes))

    if shared_files or shared_hashes:
        print("FAILED: Data leakage detected")
    else:
        print("PASSED")