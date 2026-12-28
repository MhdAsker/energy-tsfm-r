# Data dictionary

## Market panel

| Field | Type / unit | Meaning and eligibility |
|---|---|---|
| `delivery_start`, `delivery_end` | UTC timestamp | 15-minute physical product; canonical aliases are `*_utc` in new tables |
| `forecast_issued_at` | UTC timestamp | delivery start minus 60 minutes |
| `forecast_id` | string | stable product-level forecast identifier |
| `actual_price` | EUR/MWh | genuine Netztransparenz ID-AEP label |
| `target_observed_at` | UTC timestamp | conservative start of Berlin D+2 |
| `observable_price_eur_mwh` | EUR/MWh | latest same-local-clock ID-AEP released by issuance |
| `observable_price_eur_mwh_available_at` | UTC timestamp | release clock for the lagged ID-AEP |
| `day_ahead_price_eur_mwh` | EUR/MWh | SDAC sequence-1 anchor expanded only within its native hourly/quarter-hour product |
| `day_ahead_price_eur_mwh_available_at` | UTC timestamp | conservative auction eligibility |
| `previous_auction_price` | EUR/MWh | previous local delivery day's comparable clock |
| `wind_speed_ms` | m/s | four-site mean of archived IFS 100 m wind forecast |
| `temperature_c` | °C | four-site mean IFS 2 m temperature forecast |
| `shortwave_radiation_wm2` | W/m² | four-site mean IFS forecast |
| `cloud_cover_pct` | percent | four-site mean IFS forecast |
| `weather_initialized_at` | UTC timestamp | IFS model initialization |
| `weather_available_at` | UTC timestamp | initialization plus eight hours |
| `valid_hour` | UTC timestamp | weather valid hour covering the product |

For each weather feature, `<feature>_available_at` repeats its eligibility clock. Null means
unavailable; it must not be imputed from future observations. `spread_eur_mwh` is derived as
`actual_price - day_ahead_price_eur_mwh` only for training/evaluation after label maturity.

## Weather runs

`location`, `grid_latitude`, `grid_longitude`, `weather_model`, `initialization_time`,
`valid_hour`, `lead_hours`, `available_at`, `retrieved_at`, and the five physical forecast
variables identify every genuine archived model value. Four sites are equally weighted; this
is not a capacity-weighted German aggregate.

## Provenance and availability confidence

Allowed classifications are `verified_point_in_time`, `conservatively_reconstructed`,
`unverified_historical_availability`, `research_use_only`, and `unavailable`. Only the first
two may enter principal experiments, and the second must be exposed in sensitivity analysis.

## Documents

The empty Phase 1 schema includes `document_id`, `source_publication_time_utc`,
`available_at_utc`, `source_url`, `title`, `text_or_excerpt`, `region`, `market_component`,
`revision_id`, `source`, and `license_constraints`. Full text is stored only when terms permit.

