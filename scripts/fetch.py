"""Fetch the two pinned, public repository snapshots without extracting them."""

import argparse
import shutil
import sys
import urllib.request
from hashlib import file_digest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analysis import PINS  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
target = args.directory.resolve()
if target.is_relative_to(root):
    parser.error("Use a data directory outside the repository")
target.mkdir(parents=True, exist_ok=True)
for dataset, (revision, sha) in PINS.items():
    path = target / f"{dataset}.tar.gz"
    if not path.exists():
        url = f"https://codeload.github.com/OpenNeuroDatasets/{dataset}/tar.gz/{revision}"
        partial = path.with_suffix(".partial")
        try:
            with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as file:
                shutil.copyfileobj(response, file)
            with partial.open("rb") as file:
                if file_digest(file, "sha256").hexdigest() != sha:
                    raise ValueError(f"Archive SHA-256 differs: {dataset}")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    with path.open("rb") as file:
        if file_digest(file, "sha256").hexdigest() != sha:
            raise ValueError(f"Existing archive SHA-256 differs: {dataset}")
    print(f"{dataset}: verified")
