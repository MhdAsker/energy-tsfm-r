# Operate the Phase 8 shadow study

Run commands from the repository root with the existing Phase 6 environment and verified private local artifacts. The dedicated ledger is under `artifacts/phase8/live/`. Use one continuously supervised worker for that directory.

## Start and stop

```powershell
.venv\Scripts\python.exe scripts/run_phase8.py verify
.venv\Scripts\python.exe scripts/run_phase8.py collect --once
.venv\Scripts\python.exe -u scripts/run_phase8.py start
```

The last command starts the scheduled collectors and forecast worker. Start before **31 December 2026 at 18:00 Berlin** for a chance to capture and prepare the first daily text briefing. Genuine issues begin at 00:00 UTC on 1 January 2027. Set an authorized ENTSO-E token in the worker environment if available. SMARD supports the validated day-ahead fallback. For a test with no issue worker, run `scripts/run_phase8.py collect --once`.

Use **Ctrl+C** for a clean shutdown. The process stops admitting new work and waits for bounded in-flight collection calls. On a continuously available host, use the same command with the repository as its working directory and a restart-on-failure supervisor. On Windows, Task Scheduler can start the venv executable at logon or boot, use this repository as **Start in**, restart the task on failure, and avoid launching a second instance. Set the worker's environment securely. On any host keep UTC synchronized and store the ledgers on a persistent local filesystem. The study treats offline intervals as missed issues and records them on restart.

The regular ID-AEP poll looks back 18 calendar days. For a longer collection failure, use `scripts/run_phase8.py recover-labels --days 45`. Recovered labels retain their actual later acquisition clocks. Forecast issues remain untouched.

## Monitor

```powershell
.venv\Scripts\python.exe scripts/run_phase8.py status
.venv\Scripts\python.exe scripts/phase8_dashboard.py --port 8768
.venv\Scripts\python.exe scripts/phase8_score.py
```

The [loopback observatory](http://127.0.0.1:8768/) shows issue status, available source records, latest and prior forecast vintages, the exact Chronos statements, historical neighbors and matured scores. Mode controls distinguish genuine prospectively recorded issues and pre-2027 dry runs. The separate [ECS-10 replay](http://127.0.0.1:8767/) runs via `scripts/phase7_dashboard.py`. Rotating service logs and structured alerts are local. Source groups emit a warning after three failed polling cycles. Missed issues and worker resource samples are persisted. Monitor the process, host uptime, disk space, credential availability and time synchronization. The service does not send notifications to external accounts.

If sufficient operational evidence accumulates, review `status` and run `scripts/run_phase8.py qualify-news`. This creates a separate, forward-only registration with the counted matched issues and distinct events. If it is unavailable or unqualified the T6 and B5-plus-news arms remain inactive.

Confirmatory inference is available only through `scripts/phase8_score.py --full-period` after the final issue and release. Daily monitoring summaries are preliminary. Never add late products to the forecast ledger as if they were issued on time.

## Local schema

| Database | Table | Contract |
|---|---|---|
| `evidence.sqlite` | `receipts`, `versions`, `polls` | Content-addressed receipt bytes, ordered source versions with availability and effective-time indexes, and source poll health |
| `outcomes.sqlite` | `receipts`, `versions`, `polls` | Separate realized ID-AEP versions and acquisition receipts under Berlin D+2 maturity |
| `forecasts.sqlite` | `issues` | One durable issue disposition per UTC quarter, actual record time, digest chain, experiment identity and immutable forecast payload |
| `forecasts.sqlite` | `runtime_events` | Append-only error, outage and compute observations |

The forecast record includes the auction anchor, provenance references, weather vintages, regimes, exact statement fields, conditional retrieval ranks and release times, branch status, point and seven ordered quantiles, and measured timing. SQL triggers reject row updates and deletes. The digest chain verifies the local append sequence. Keep SQLite WAL files with consistent backups or use the SQLite online backup API.

The native and A06 model paths use 288 historical quarters. The frozen Phase 5A retrieval index also excludes overlap with its longer archived reference window. Both start times are recorded, and the historical-neighbor continuation must end before the retrieval window starts.

## Engineering reproduction

```powershell
.venv\Scripts\python.exe scripts/phase8_dry_run.py --diagnostics
.venv\Scripts\python.exe -m pytest -ra
```

Engineering issues use pre-2027 source snapshots and the separate mode-bound `artifacts/phase8/dry/` ledger. The dry run verifies repeat issue recovery, actual-label maturity and native and numerical inference. Its periods and mechanism controls are unrelated to the 2027 confirmatory scoring. Recreate an engineering run in a fresh directory using `--root` if needed.
