# Historical market memory

`artifacts/phase4/episodes.parquet` has one record per selected DE-LU delivery and 60-minute issue. The canonical identifier is `de-idaep-YYYYMMDDTHHMMZ`. The table also includes validation and evaluation query rows so all joins use the same coordinate system. `index_candidate` marks the systematic archive stride of 13 products. A row selected for multiple purposes appears once.

| Fields | Meaning |
|---|---|
| `episode_id`, `issue`, `delivery`, `delivery_index` | Stable identity and UTC clocks |
| `last_release`, `target_release`, `memory_release`, `context_start`, `continuation_end` | Latest input, first target, last required target and window boundaries |
| `history_key`, `end_index` | Links to deduplicated released history and upstream timeline |
| `auction`, `auction_path_*`, `known_auction_path` | Issue-visible auction anchor and trajectory |
| `delayed`, `effective_steps`, `spread_volatility` | Known delayed price, effective horizon and historical volatility |
| Weather and ramps | Vintage-aware IFS wind, shortwave radiation, temperature, cloud and renewable weather proxies |
| Calendar, regime columns, `completeness` | Time features, Phase 3 descriptors and observed fraction of fundamental features |
| `actual`, `spread`, `continuation_price`, `continuation_spread` | Quarantined labels and four-quarter continuation |
| `q*`, `forecast_fit_cutoff`, `chronological_residual` | Rolling historical A06 forecasts, eligibility of their fit, and realized error |

`features.npz` uses row order for `latent` and `adapted` and `history_key` for `price` and `spread`. Each raw window can supply the trailing 24, 96, 288, 672 or 1,344 observations. Spread uses the auction values visible by the raw window’s target-release clock. Missing values are retained in storage and handled within the representation. `memory.json` pins the upstream cache, Phase 4 config, counts and artifact sizes. Historical model packages are under `historical-models/`.

The upstream data audit did not establish issue-valid vintages for actual generation, demand, residual load or interconnector capacity, or for operational wind and solar generation forecasts. The memory retains weather proxies and marks missing inputs. It does not derive unavailable capacity by subtracting fabricated fields or reinterpret an installed capacity as an outage size.
