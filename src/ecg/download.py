"""Download the parts of PTB-XL that this project uses.

Run with: python -m ecg.download

Only the metadata and the 100 Hz recordings are fetched. Every file is checked against
PhysioNet's published SHA-256 checksums, and files already present are skipped, so an
interrupted download can simply be started again.
"""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from ecg import config

VERSION = "1.0.3"
# The checksum list comes from PhysioNet itself; the files come from PhysioNet's official
# mirror on AWS Open Data, which handles many small downloads much faster.
CHECKSUM_URL = f"https://physionet.org/files/ptb-xl/{VERSION}/SHA256SUMS.txt"
MIRROR_URL = f"https://physionet-open.s3.amazonaws.com/ptb-xl/{VERSION}"

METADATA_FILES = ("ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt")
WORKERS = 32
ATTEMPTS = 3

# One HTTP session per thread, so connections are reused between files.
_local = threading.local()


def wanted_files(checksum_text: str) -> dict[str, str]:
    """Map each file we need to its expected checksum."""
    wanted = {}
    for line in checksum_text.splitlines():
        checksum, name = line.split(maxsplit=1)
        if name in METADATA_FILES or name.startswith("records100/"):
            wanted[name] = checksum
    return wanted


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(name: str, checksum: str, target_dir: Path) -> None:
    """Download one file unless a correct copy is already there."""
    path = target_dir / name
    if path.exists() and sha256(path) == checksum:
        return
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            response = _local.session.get(f"{MIRROR_URL}/{name}", timeout=60)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != checksum:
                raise ValueError(f"checksum mismatch for {name}")
        except (requests.RequestException, ValueError):
            if attempt == ATTEMPTS:
                raise
        else:
            path.write_bytes(response.content)
            return


def main() -> None:
    response = requests.get(CHECKSUM_URL, timeout=60)
    response.raise_for_status()
    files = wanted_files(response.text)
    print(f"Checking {len(files)} files in {config.PTBXL_DIR}")
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = pool.map(lambda item: fetch(*item, config.PTBXL_DIR), files.items())
        for done, _ in enumerate(jobs, start=1):
            if done % 5000 == 0 or done == len(files):
                print(f"  {done}/{len(files)}", flush=True)
    print("All files present and verified.")


if __name__ == "__main__":
    main()
