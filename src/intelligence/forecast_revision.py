"""Time-aligned evidence from explicitly initialized weather forecast runs."""

import numpy as np
import pandas as pd

VARIABLES = (
    "wind_speed_100m",
    "wind_direction_100m",
    "temperature_2m",
    "shortwave_radiation",
    "cloud_cover",
)
VALUE_FIELDS = ("available_at", "initialization_time", "lead_hours", *VARIABLES)


def angular_change(new, old):
    """Signed shortest turn in degrees, including wraparound at north."""
    return (new - old + 180) % 360 - 180


def percentage_change(new, old, minimum):
    return 100 * (new - old) / np.where(np.abs(old) >= minimum, np.abs(old), np.nan)


class ForecastArchive:
    def __init__(self, rows):
        self.data = rows.copy()
        for field in ("valid_hour", "initialization_time", "available_at"):
            self.data[field] = pd.to_datetime(self.data[field], utc=True).astype(
                "datetime64[ns, UTC]"
            )
        keys = ["location", "valid_hour", "initialization_time"]
        if self.data.duplicated(keys).any():
            raise ValueError("one version is required per site, run and forecast hour")
        if (self.data.available_at < self.data.initialization_time).any():
            raise ValueError("weather availability precedes initialization")
        self.sites = tuple(sorted(self.data.location.unique()))

    @staticmethod
    def select(site, cut, valid):
        target = pd.DataFrame(
            {
                "cut": pd.DatetimeIndex(cut).as_unit("ns"),
                "valid_hour": pd.DatetimeIndex(valid).as_unit("ns"),
            }
        )
        target["order"] = target.index
        eligible = target.dropna(subset=["cut", "valid_hour"]).sort_values("cut")
        vintage = pd.merge_asof(
            eligible,
            site,
            left_on="cut",
            right_on="available_at",
            by="valid_hour",
            direction="backward",
        )
        if (vintage.available_at > vintage.cut).any():
            raise ValueError("weather join exposed a future vintage")
        return vintage.set_index("order")[list(VALUE_FIELDS)].reindex(target.index)

    def evidence(self, origins, forward_hours=3):
        """Return each track with its original availability and valid-time provenance."""
        hours = pd.DatetimeIndex(origins.delivery).floor("h")
        issue = pd.DatetimeIndex(origins.issue)
        anchor_clock = origins.auction_release.where(origins.auction_release <= origins.issue)
        records = []
        for name, site in self.data.groupby("location", sort=True):
            limited = site[["valid_hour", *VALUE_FIELDS]].sort_values("available_at")
            current = self.select(limited, issue, hours)
            earlier = self.select(
                limited, current.available_at - pd.Timedelta(nanoseconds=1), hours
            )
            auction = self.select(limited, anchor_clock, hours)
            yesterday = self.select(
                limited, issue - pd.Timedelta(hours=24), hours - pd.Timedelta(hours=24)
            )
            lookups = site.set_index(["initialization_time", "valid_hour"])
            parts = [
                origins[["episode_id", "issue", "delivery"]]
                .reset_index(drop=True)
                .assign(
                    location=name,
                    valid_hour=hours,
                    geographic_latitude=site.grid_latitude.iloc[0],
                    geographic_longitude=site.grid_longitude.iloc[0],
                ),
                current.add_prefix("new_"),
                earlier.add_prefix("old_"),
                auction.add_prefix("auction_"),
                yesterday.add_prefix("yesterday_"),
            ]
            for hour in range(1, forward_hours + 1):
                index = pd.MultiIndex.from_arrays(
                    [current.initialization_time, hours + pd.Timedelta(hours=hour)]
                )
                later = lookups[list(VARIABLES)].reindex(index).reset_index(drop=True)
                parts.append(later.add_prefix(f"run_plus{hour}_"))
            records.append(pd.concat(parts, axis=1))
        out = pd.concat(records, ignore_index=True)
        for kind in ("new", "old", "auction", "yesterday"):
            track = f"{kind}_available_at"
            if (out[track] > out.issue).any():
                raise ValueError(f"{kind} contains weather released after issue")
        known = out.old_initialization_time.notna()
        if not (
            out.loc[known, "old_initialization_time"] < out.loc[known, "new_initialization_time"]
        ).all():
            raise ValueError("the prior vintage must have a different initialization")
        for variable in VARIABLES:
            for name in ("old", "auction", "yesterday"):
                new, before = out[f"new_{variable}"], out[f"{name}_{variable}"]
                out[f"change_{name}_{variable}"] = (
                    angular_change(new, before)
                    if variable == "wind_direction_100m"
                    else new - before
                )
        for variable, floor in (("wind_speed_100m", 1), ("shortwave_radiation", 25)):
            out[f"revision_pct_{variable}"] = percentage_change(
                out[f"new_{variable}"], out[f"old_{variable}"], floor
            )
        return out
