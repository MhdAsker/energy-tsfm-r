# Phase 8 source register

The local collector keeps payload fingerprints, the first receipt of each new version, source URLs, and publication and initialization clocks where exposed. A clock given by the publisher never makes a newly acquired record available earlier than its receipt. Capture and forecast metadata stay on the local machine. Public outputs contain the schema, source-level counts, and aggregate verification.

| Feed | Collection and evidence rule | Operational position |
|---|---|---|
| ENTSO-E DE-LU day-ahead A44 | Authenticated SDAC A01 series. Accept EUR/MWh at PT15M, retain supported curve semantics, and use the local receipt clock. | Preferred when available. This machine had no API credential during verification. |
| SMARD DE-LU quarter-hour wholesale prices | Bundesnetzagentur series 4169. Archive the public quarter-hour response with the actual receipt time. Fail closed if simultaneous eligible ENTSO-E and SMARD values disagree. | Verified fallback. All 1,012 matched local ENTSO-E values checked before the prospective period agreed to €0.00000001/MWh. |
| Netztransparenz ID-AEP | Request the publisher's UTC CSV. Keep realized prices in the outcome database. Use the later of Berlin D+2 and first capture, and retain later revisions separately. | Public endpoint and complete UTC parsing verified on the engineering source probe. |
| ENTSO-E load and renewable forecasts | Collect A65/A01 load and A69/A01 solar and wind forecasts. Preserve variable, effective period, source clock and receipt. Preserve PT15M, PT30M and PT60M periods as reported. | Adapters implemented. Authenticated availability and market scope require an authorized token test. |
| Open-Meteo ECMWF IFS Single Runs | Explicit 00 UTC model cycles, same four sites as the original numerical recipe. Archive wind speed and direction, temperature, radiation and cloud cover. Availability is the later of acquisition and initialization plus eight hours. | Public live capture verified. The feed is deterministic. A point-in-time ensemble feed has not been qualified. |
| DWD CAP | Official public ZIP. Preserve warning category, effective window, region, severity, sent clock, updates and cancellations. | Public feed verified. Warnings are evidence and do not imply price direction. |
| SMARD RSS | Keep publication clock, link and headline metadata. | Public feed verified. Editorial headlines are discovery records. |
| Webware REMIT IIP | Poll the first two public electricity index pages. Structured DE-LU outage or transmission reports require an explicit event interval and publication clock. Nominal capacity is separate from MW unavailable. | Public index and metadata verified. Coverage is limited to the captured window and index scope. |
| TSO, plant, interconnector, gas and LNG, industrial demand, and regulatory sources | Ingest explicitly authorized structured notices through the local provider inbox. Qualified origins include named German TSOs, ENTSO-E, EEX, operators, government, EU and permitted gas sources. | Local schema and eligibility tests are available. No complete authenticated feed for these categories is established on this machine. |

[SMARD quarter-hour prices](https://www.smard.de/page/home/topic-article/5892/218078/15-minuten-grosshandelspreise-verfuegbar) · [SMARD data-use terms](https://www.smard.de/en/datennutzung) · [Netztransparenz ID-AEP](https://www.netztransparenz.de/de-de/Regelenergie/Ausgleichsenergiepreis/Index-Ausgleichsenergiepreis) · [ENTSO-E REST guide](https://transparency.entsoe.eu/content/static_content/download?path=%2FStatic+content%2Fweb+api%2FRestfulAPI_IG.pdf#page=8) · [Open-Meteo Single Runs](https://open-meteo.com/en/docs/single-runs-api) · [DWD CAP directory](https://opendata.dwd.de/weather/alerts/cap/COMMUNEUNION_EVENT_STAT/)

## Permission and health

Use the feeds under their access and attribution terms. Retain raw receipts, wholesale prices and third-party notices locally. The SMARD wholesale-price redistribution qualification is described separately in the publisher's data-use notice. The repository publishes aggregate experimental scores only.

Set `ENTSOE_API_TOKEN` or `ENTSOE_API_KEY` in the service process environment when authorized. Missing credentials and provider errors are recorded explicitly. Poll error logs contain status and endpoint, without token-bearing request parameters. The service retries transient failures and records source-group outages after three failed polling cycles.

## Operator inbox

Place a UTF-8 JSON array in `artifacts/phase8/live/operator-inbox/`. Entries need `id`, a stable deduplication `event`, `variable`, official HTTPS `url`, timezone-aware `published`, `start` and `end`, `region` of `DE-LU` or `Europe`, and `fact`. Optional fields are `value`, `unit`, `uncertainty`, `withdrawn` and `supersedes`. Eligible categories are plant availability, nuclear constraints, interconnector constraints, gas and LNG supply, industrial demand, regulatory events, and relevant renewable events. Preserve the same event identity for updates or overlapping reports. Enter only records whose facts and license have been verified against the publisher's version. The imported availability is always bounded below by the local receipt. The inbox parser does not fetch arbitrary URLs.
