# Phase 5B external information sources

The collector captured three public feeds on 26 December 2026. The capture registered 103 distinct record versions in the prospective ledger. The historical corpus has 24 publication-verified documents, including six operational events and 18 editorial records. All six operational notices concern Rostock generation in 2023.

| Source | Capture and access | Historical evidence and permitted research use |
|---|---|---|
| Bundesnetzagentur SMARD German and English RSS | Public endpoints, 23 distinct versions in the capture | The archive has 18 verified publication records. Store the headline, clock, and link. Keep articles subject to their own terms. Market recaps provide editorial context. [SMARD RSS](https://www.smard.de/en/rss-feed) |
| Webware REMIT IIP | Public index and individual version records, 40 distinct versions across markets in the capture | Six timestamped original versions cover separate German plant events. Retain the structured operational facts and source link. Refer readers to the publisher for full notices. [Published notices](https://inside-information.de/en/view-published-information/) |
| DWD CAP | Official public Open Data ZIP, 40 admissible versions in the capture | The rolling feed establishes prospective availability from capture. The collector stores public alert metadata and raw receipts with attribution. This experiment has no certified historical CAP warning archive. [DWD terms](https://kunden.dwd.de/agrobereg/ext_copyright.jsp), [CAP products](https://www.dwd.de/DE/leistungen/opendata/help/warnungen/dwd_warnings_products_overview_en_pdf.pdf?__blob=publicationFile&v=3#page=2), [CAP feed](https://opendata.dwd.de/weather/alerts/cap/COMMUNEUNION_EVENT_STAT/Z_CAP_C_EDZW_LATEST_PVW_STATUS_PREMIUMEVENT_COMMUNEUNION_DE.zip) |
| ECMWF IFS through Open-Meteo Single Runs | Explicitly initialized weather forecasts already in the project archive | Four sites, 338 initialized cycles, 162,240 hourly site-run rows. The terms describe CC BY 4.0 data, a rate-limited non-commercial free API, and paid commercial plans. [Single Runs API](https://open-meteo.com/en/docs/single-runs-api), [Open-Meteo terms](https://open-meteo.com/en/terms) |

The three live integrations had no API charge for the recorded public requests. The collector logs availability, source, clock, restrictions, and raw receipts. Public access establishes access to individual resources. Redistribution and commercial use depend on the publisher’s terms.

## Additional routes investigated

- EEX describes a historical UMM record on its transparency portal. The public historical backing query returned HTTP 403. The commercial REST offering has plan-specific terms. An authorized historical export could improve outage coverage. [EEX transparency portal](https://www.eex-transparency.com/power/de/umms), [EEX REST subscription](https://webshop.eex-group.com/data-type/eex-transparency-data-power-rest-api-rt)
- ENTSO-E provides authorized account and file-library routes. This experiment had no verified historical export or registered API credential for that route. [ENTSO-E File Library](https://transparencyplatform.zendesk.com/hc/en-us/articles/35960137882129-File-Library-Guide)
- GDELT can discover articles. The index discovery clock establishes neither the original publisher payload nor its release-time version. [GDELT DOC API](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/)
- German TSOs, interconnector and plant operators, the federal government, the European Commission, industrial demand, gas and carbon announcements remain possible sources. Dedicated adapters need explicit release clocks, version access, and source-specific licensing. The current feeds establish no historical coverage claim for those categories.

## Collection

From the repository root, `.venv/Scripts/python scripts/phase5b_news.py --observe` performs a new capture. Add `--cycles N` for repeated polling with a 900-second minimum. The run writes a local version ledger and separate raw snapshots under `artifacts/phase5b/prospective/`. The phase recorded one capture. A continuously running collector requires a running process or external scheduler.
