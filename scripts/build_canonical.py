"""Create the canonical ID-AEP observation table from the frozen verified panel."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> None:
    panel = pd.read_parquet("data/processed/market_panel.parquet")
    count = len(panel)
    canonical = pd.DataFrame(
        {
            "delivery_start_utc": pd.to_datetime(panel["delivery_start"], utc=True),
            "delivery_end_utc": pd.to_datetime(panel["delivery_end"], utc=True),
            "forecast_issue_time_utc": pd.to_datetime(panel["forecast_issued_at"], utc=True),
            # The public archive does not expose original within-day publication timestamps.
            "source_publication_time_utc": pd.Series(
                pd.NaT, index=range(count), dtype="datetime64[ns, UTC]"
            ),
            "available_at_utc": pd.to_datetime(panel["target_observed_at"], utc=True),
            "retrieved_at_utc": pd.Timestamp("2026-12-25T16:48:57.882233Z"),
            "forecast_vintage": "latest_public_archive_at_retrieval",
            "revision_id": pd.Series(pd.NA, index=range(count), dtype="string"),
            "source": "Netztransparenz ID-AEP UTC CSV",
            "availability_confidence": "conservatively_reconstructed",
            "is_forecast": False,
            "is_realized": True,
            "idaep_eur_mwh": panel["actual_price"].astype(float),
        }
    )
    target = Path("data/processed/idaep_observations.parquet")
    canonical.to_parquet(target, index=False)
    print(f"wrote {len(canonical):,} rows to {target}")


if __name__ == "__main__":
    main()
