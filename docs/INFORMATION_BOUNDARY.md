# Information boundary

## Canonical clocks

Every applicable observation preserves:

- `delivery_start_utc`, `delivery_end_utc`;
- `forecast_issue_time_utc` (primary: delivery minus 60 minutes);
- `source_publication_time_utc`, if observed;
- `available_at_utc`, the operative eligibility clock;
- `retrieved_at_utc`, which proves acquisition but not historical availability;
- `forecast_vintage`, `revision_id`, `source`, `availability_confidence`;
- `is_forecast`, `is_realized`.

The inclusion rule is `available_at_utc <= forecast_issue_time_utc`. Missing publication
evidence cannot be replaced with delivery time or retrieval time.

## Source rules

- ID-AEP: provider says D+1 but the public export lacks within-day timestamps. Release is the
  start of Berlin D+2. The target for a product can never be its own feature.
- Day-ahead: the current panel conservatively admits the auction from the start of the Berlin
  delivery day. This is safe for a one-hour issue but less precise than an original receipt.
- Weather: availability is initialization plus eight hours. Valid time may be in the future;
  the model run itself must already be available.
- ENTSO-E forecasts: latest retrospective response is not a historical vintage. Excluded from
  principal experiments until original revisions are evidenced.
- Documents: each revision has publication and availability; later corrections cannot replace
  an earlier historical view before their release.

## Point-in-time join

`point_in_time_join` groups by the event/product key and chooses the last revision whose
availability is no later than issuance. It then asserts the boundary again. Ordinary delivery-
timestamp merges are forbidden for mutable forecasts.

## Retrieval boundary

An episode contains context ending at `c`, continuation ending at `h`, and
`continuation_available_at_utc`, the maximum release time of its required continuation. It is
eligible only if the latter is no later than the query issuance. When a live query context is
provided, historical continuations must also end before that context starts. Retrieval indices,
normalization and similarity weights are rebuilt from the eligible training prefix only.

## DST and products

Storage and joins use UTC. Local calendar features use `Europe/Berlin`, preserving the two
distinct fall-back products. Spring transition days have 92 and fall transition days 100
quarter-hours. Product duration is checked from UTC endpoints. Negative prices remain valid;
missing products remain missing.

## Fit and update boundary

At a fit cutoff, a row is trainable only when its target availability is strictly before the
cutoff. The 14-day embargo protects long retrieval contexts and model-selection feedback.
Online updates, calibration and document/numerical memory obey the same rule as forecasting.

