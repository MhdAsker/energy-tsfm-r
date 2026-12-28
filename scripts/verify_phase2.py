"""Verify the frozen matrix, time alignment, matched origins and native forecast artifacts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from run_phase2 import CONFIG, ROOT, json_file

from energy_tsfm_r.evaluation.phase2 import QCOLS


def main() -> None:
    import yaml

    cfg = yaml.safe_load(CONFIG.read_text())
    frozen = json.loads((ROOT / "frozen.json").read_text())
    digest = hashlib.sha256(CONFIG.read_bytes()).hexdigest()
    if frozen["config_sha256"] != digest:
        raise ValueError("configuration differs from selection")
    expected = set(cfg["experiments"])
    expected |= {f"{model}-selected" for model, fs in frozen["features"].items() if fs != "F4"}
    records = []
    ref = {}
    seen = set()
    for path in sorted((ROOT / "evaluation").glob(f"*-{digest[:8]}/forecasts.parquet")):
        frame = pd.read_parquet(path)
        row = frame.iloc[0]
        key = (row.experiment, int(row.lead_minutes))
        if key in seen:
            raise ValueError(f"duplicate experiment and lead {key}")
        seen.add(key)
        assert frame.delivery.is_unique and frame.issue.is_monotonic_increasing
        assert (frame.issue.dt.year == 2026).all()
        assert (frame.last_release <= frame.issue).all()
        assert (frame.delivery - frame.issue == pd.Timedelta(minutes=key[1])).all()
        assert (
            (frame.delivery - frame.last_delivery) / pd.Timedelta(minutes=15)
            == frame.effective_steps
        ).all()
        assert (frame.effective_steps * 15 > frame.lead_minutes).all()
        assert np.isfinite(frame[["point", "actual", "auction"]].to_numpy()).all()
        comparable = frame[["issue", "delivery", "actual", "auction"]]
        pd.testing.assert_frame_equal(comparable, ref.setdefault(key[1], comparable))
        if row.model in cfg["models"]:
            finite = [q for q in QCOLS if row.model != "bolt" or q not in ("q0.05", "q0.95")]
            assert np.isfinite(frame[finite]).all().all()
            np.testing.assert_array_equal(frame.point, frame["q0.5"])
        for side in (path, path.with_name("config.json"), path.with_name("execution.json")):
            records.append(
                {
                    "path": side.relative_to(ROOT).as_posix(),
                    "bytes": side.stat().st_size,
                    "sha256": hashlib.sha256(side.read_bytes()).hexdigest(),
                }
            )
    missing = {(k, h) for k in expected for h in cfg["horizons"]} - seen
    if missing:
        raise ValueError(f"missing frozen cells: {sorted(missing)}")
    for path in (
        ROOT / "text-forecast.parquet",
        ROOT / "representations-chronos3.parquet",
        ROOT / "representations-chronos2.parquet",
        ROOT / "layer-audit.json",
        ROOT / "scores.csv",
        ROOT / "paired.csv",
        ROOT / "regimes.csv",
        ROOT / "compute.csv",
        ROOT / "full-primary-baselines.csv",
        *sorted((ROOT / "figures").glob("*.svg")),
    ):
        records.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    source_files = [CONFIG, *Path("scripts").glob("*phase2*.py")]
    source_files += [
        Path("src/energy_tsfm_r/data/features/forecasting.py"),
        Path("src/energy_tsfm_r/evaluation/phase2.py"),
        *Path("src/energy_tsfm_r/models").glob("*.py"),
    ]
    json_file(
        ROOT / "manifest.json",
        {
            "experiment_cells": len(seen),
            "matched_origins": {k: len(v) for k, v in ref.items()},
            "source_sha256": {
                p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files
            },
            "files": records,
        },
    )
    print(f"Verified {len(seen)} frozen experiment cells and {len(records)} artifact files.")


if __name__ == "__main__":
    main()
