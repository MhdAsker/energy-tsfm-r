"""Reproducible, credential-safe source acquisition entry point."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
from pathlib import Path

from energy_tsfm_r.data.sources.entsoe import download_xml
from energy_tsfm_r.data.sources.netztransparenz import download_idaep
from energy_tsfm_r.data.sources.open_meteo import download_ifs_run


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="source", required=True)
    idaep = sub.add_parser("idaep")
    idaep.add_argument("start", type=date.fromisoformat)
    idaep.add_argument("end", type=date.fromisoformat)
    weather = sub.add_parser("weather-run")
    weather.add_argument("initialization", type=datetime.fromisoformat)
    entsoe = sub.add_parser("entsoe-day-ahead")
    entsoe.add_argument("period_start", help="YYYYMMDDHHMM in UTC")
    entsoe.add_argument("period_end", help="YYYYMMDDHHMM in UTC")
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    if args.source == "idaep":
        receipt = download_idaep(args.start, args.end, args.output)
    elif args.source == "weather-run":
        initialization = args.initialization.replace(tzinfo=args.initialization.tzinfo or UTC)
        receipt = download_ifs_run(initialization, args.output)
    else:
        receipt = download_xml(
            {
                "documentType": "A44",
                "contract_MarketAgreement.Type": "A01",
                "in_Domain": "10Y1001A1001A82H",
                "out_Domain": "10Y1001A1001A82H",
                "periodStart": args.period_start,
                "periodEnd": args.period_end,
            },
            args.output,
            source="entsoe_day_ahead_price",
        )
    print({k: v for k, v in receipt.items() if "token" not in k.lower()})


if __name__ == "__main__":
    main()
