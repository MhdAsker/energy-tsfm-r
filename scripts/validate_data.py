from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from energy_tsfm_r.data.validation import validate_market_panel


def main() -> None:
    path = Path("data/processed/market_panel.parquet")
    result = validate_market_panel(pd.read_parquet(path))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
