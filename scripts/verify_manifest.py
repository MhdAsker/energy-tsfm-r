"""Verify every local dataset declared in the frozen Phase 1 manifest."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    manifest = json.loads(Path("data/manifests/phase1.json").read_text(encoding="utf-8"))
    for dataset in manifest["datasets"]:
        path = Path(dataset["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != dataset["sha256"]:
            raise RuntimeError(f"checksum mismatch for {path}")
        rows = len(pd.read_parquet(path))
        if rows != dataset["rows"]:
            raise RuntimeError(f"row-count mismatch for {path}: {rows}")
        print(f"verified {path}: {rows:,} rows, sha256={digest}")


if __name__ == "__main__":
    main()
