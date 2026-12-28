"""Audit the historical sample designs and 2026 product waterfall."""

import numpy as np
import pandas as pd
import yaml
from phase3_data import Corpus
from phase4_memory import ROOT as PHASE4
from phase5_signals import ROOT as PHASE5
from phase5a_zero_shot import CONFIG, ROOT
from run_phase2 import json_file, save_frame

from energy_tsfm_r.data.features.forecasting import DA, WEATHER


def audit():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text())
    c = Corpus()
    m = c.market.market
    phase2 = pd.read_parquet("artifacts/phase2/all-forecasts.parquet").query(
        "experiment == 'E02' and lead_minutes == 60"
    )
    episodes = pd.read_parquet(PHASE4 / "episodes.parquet")
    p5 = pd.read_parquet(PHASE5 / "origins.parquet")
    year = m.time.tz_convert("Europe/Berlin").year == 2026
    positions = np.flatnonzero(year)
    data = m.origins(positions, cfg["lead_minutes"])
    data["delivery_index"] = positions
    data["actual"] = m.y[positions]
    data["has_recorded_auction"] = m.data[DA].iloc[positions].notna().to_numpy()
    data["weather_count"] = sum(
        np.isfinite(m.visible(field, positions, pd.DatetimeIndex(data.issue))).astype(int)
        for field in WEATHER
    )
    data["after_frozen_cutoff"] = data.issue >= cfg["evaluation_cutoff"]
    data["warm_history"] = positions - data.effective_steps.to_numpy() >= 1343
    data["prior_release_ok"] = m.release[positions] > pd.DatetimeIndex(data.issue)
    data["reason"] = np.select(
        [
            ~data.after_frozen_cutoff,
            ~data.has_recorded_auction,
            data.auction.isna(),
            ~data.warm_history,
            ~data.prior_release_ok,
        ],
        [
            "issue_before_2026_freeze",
            "missing_day_ahead_record",
            "day_ahead_not_yet_visible",
            "insufficient_released_history",
            "invalid_outcome_clock",
        ],
        default="eligible",
    )
    data["eligible"] = data.reason.eq("eligible")
    data["primary_221"] = data.delivery.isin(phase2.delivery)
    data["probe_618"] = data.delivery.isin(episodes.loc[episodes.census_probe, "delivery"])
    data["phase5_3297"] = data.delivery.isin(p5.loc[p5.gate_evaluation, "delivery"])
    data["month"] = data.delivery.dt.tz_convert("Europe/Berlin").dt.strftime("%Y-%m")
    data["day"] = data.delivery.dt.tz_convert("Europe/Berlin").dt.strftime("%Y-%m-%d")
    data["local_hour"] = data.delivery.dt.tz_convert("Europe/Berlin").dt.hour
    census = c.rows("evaluation")
    np.testing.assert_array_equal(
        census.delivery.to_numpy(), data.loc[data.eligible, "delivery"].to_numpy()
    )
    pos0 = m.time.searchsorted(c.test_cutoff)
    expected = data.eligible & ((positions - pos0) % c.phase2["evaluation_stride"] == 0)
    np.testing.assert_array_equal(expected, data.primary_221)
    permitted_probe = data.eligible & (positions % 53 == 0) & (positions + 4 <= len(m.time))
    np.testing.assert_array_equal(permitted_probe, data.probe_618)
    merge = data.merge(
        census[["delivery", "spread_volatility", "wind_speed_ms"]],
        on="delivery",
        how="left",
        validate="one_to_one",
    )
    reference = p5.loc[p5.gate_validation]
    highs = reference[["spread_volatility", "wind_speed_ms"]].quantile(0.90)
    months = data.groupby(["month", "reason"]).size().unstack(fill_value=0)
    members = data.groupby("month")[["primary_221", "probe_618", "phase5_3297"]].sum()
    months.join(members).assign(genuine=months.sum(axis=1)).to_csv(ROOT / "coverage-monthly.csv")
    table, distribution = [], []
    for name in ("eligible", "primary_221", "probe_618", "phase5_3297"):
        sample = merge.loc[merge[name]].copy()
        price, spread = sample.actual, sample.actual - sample.auction
        dates = sample.delivery.dt.tz_convert("Europe/Berlin")
        table.append(
            {
                "sample": name,
                "n": len(sample),
                "represented_days": sample.day.nunique(),
                "first_delivery_utc": sample.delivery.min(),
                "last_delivery_utc": sample.delivery.max(),
                "first_issue_utc": sample.issue.min(),
                "last_issue_utc": sample.issue.max(),
                "winter_n": int(dates.dt.month.isin([12, 1, 2]).sum()),
                "spring_n": int(dates.dt.month.isin([3, 4, 5]).sum()),
                "summer_n": int(dates.dt.month.isin([6, 7, 8]).sum()),
                "autumn_n": int(dates.dt.month.isin([9, 10, 11]).sum()),
                "mean": price.mean(),
                "median": price.median(),
                "std": price.std(),
                "p05": price.quantile(0.05),
                "p95": price.quantile(0.95),
                "p99": price.quantile(0.99),
                "minimum": price.min(),
                "maximum": price.max(),
                "negative_pct": 100 * price.lt(0).mean(),
                "spike_200_pct": 100 * price.ge(200).mean(),
                "large_abs_spread_100_pct": 100 * spread.abs().ge(100).mean(),
                "spread_abs_mean": spread.abs().mean(),
                "high_volatility_pct": 100
                * sample.spread_volatility.gt(highs.spread_volatility).mean(),
                "high_wind_pct": 100 * sample.wind_speed_ms.gt(highs.wind_speed_ms).mean(),
                "weather_missing_pct": 100 * sample.weather_count.lt(len(WEATHER)).mean(),
            }
        )
        for hour in range(24):
            distribution.append(
                {"sample": name, "local_hour": hour, "n": int(sample.local_hour.eq(hour).sum())}
            )
    pd.DataFrame(table).to_csv(ROOT / "sample-profiles.csv", index=False)
    pd.DataFrame(distribution).to_csv(ROOT / "sample-clock.csv", index=False)
    save_frame(ROOT / "eligibility.parquet", data)
    counts = data.reason.value_counts().to_dict()
    json_file(
        ROOT / "coverage.json",
        {
            "genuine_available_2026_local": len(data),
            "eligible": int(data.eligible.sum()),
            "eligibility_waterfall": counts,
            "overlap_primary_probe": int((data.primary_221 & data.probe_618).sum()),
            "known_auction_before_frozen_cutoff": int(
                (~data.after_frozen_cutoff & data.auction.notna()).sum()
            ),
            "eligible_without_complete_weather": int(
                (data.eligible & data.weather_count.lt(len(WEATHER))).sum()
            ),
            "available_first": data.delivery.min().isoformat(),
            "available_last": data.delivery.max().isoformat(),
            "all_calendar_quarters_2026": 35040,
            "cache_identity": c.identity,
        },
    )
    print(pd.DataFrame(table).to_string(index=False), flush=True)


if __name__ == "__main__":
    audit()
