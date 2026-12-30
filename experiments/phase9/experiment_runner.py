"""Freeze input manifests, run numerical references, then run all native text arms."""

import argparse
import hashlib
import json
import stat
import subprocess
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from narrative_generation import ROOT, Study  # noqa: E402
from phase3_data import pool  # noqa: E402
from phase5b_prepare import verify_baseline  # noqa: E402
from phase6_native import NativeEngine, settings  # noqa: E402
from phase7_forecast import KEY, run_native  # noqa: E402
from phase7_inputs import MODES, WEATHER, digest, save  # noqa: E402
from phase7_numeric import (  # noqa: E402
    archive_days,
    as_reference,
    frozen_h60,
    historical_market,
    regressors,
    same_neighbor,
)
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from text_strategies import render, schedule  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

from energy_tsfm_r.evaluation.phase2 import QCOLS  # noqa: E402

METHOD = Path(__file__).parent
D1_MODEL = Path("artifacts/phase7/d1-adapter.joblib")
IDENTITIES = (
    Path("artifacts/phase5a/dense-forecasts.parquet"),
    Path("artifacts/phase5b/native-interface.json"),
    D1_MODEL,
    Path("artifacts/phase7/d1-adapter.json"),
    Path("results/phase8/registration.json"),
    Path("artifacts/phase5b/eligible-origins.parquet"),
    Path("artifacts/phase5b/weather-evidence.parquet"),
    Path("scripts/phase6_weather.py"),
    Path("scripts/phase6_native.py"),
    Path("scripts/phase7_forecast.py"),
    Path("scripts/phase7_numeric.py"),
    Path("docs/PROSPECTIVE_EVALUATION_PROTOCOL.md"),
)


def json_file(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def materialize(archive):
    import yaml

    settings_ = yaml.safe_load(
        Path("configs/experiments/phase_9/ecs12.yaml").read_text(encoding="utf-8")
    )
    if digest(archive) != settings_["bundle_sha256"]:
        raise ValueError("ECS-12 bundle digest mismatch")
    target = ROOT.resolve()
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        names = source.namelist()
        if source.testzip() is not None or len(names) != len(set(names)):
            raise ValueError("Corrupt or ambiguous archive")
        for item in source.infolist():
            path = Path(item.filename)
            if (
                path.parts[0] != "ecs12_d1"
                or ".." in path.parts
                or not (target / path).resolve().is_relative_to(target)
                or stat.S_ISLNK(item.external_attr >> 16)
            ):
                raise ValueError("Unsafe archive member")
        source.extractall(target)
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "ecs12_d1/code/materialize.py"),
            "--repo",
            ".",
            "--out",
            str(ROOT / "materialized"),
            "--context-length",
            "288",
        ],
        check=True,
    )


def freeze(study):
    manifest = {
        "parent": study.cfg["reference_commit"],
        "bundle": study.cfg["bundle_sha256"],
        "frozen_phase5a": verify_baseline(),
        "forecast_inputs": {
            str(p): digest(p)
            for p in [
                *study.files,
                *IDENTITIES,
                METHOD / "text_strategies.py",
                METHOD / "narrative_generation.py",
                Path(__file__),
            ]
        },
        "modes": list(MODES),
        "primary": study.cfg["primary"],
        "arms": schedule(),
    }
    return manifest


def d1_adapter(study, engine):
    frozen = joblib.load(D1_MODEL)
    lock = json.loads(IDENTITIES[3].read_text())
    if lock["training_cutoff"] != study.cfg["training_end_utc"].replace("Z", "+00:00"):
        raise ValueError("D1 adapter was not frozen before 2026")
    rows = study.features[study.features["mode"].eq(MODES[0])]
    day = rows.drop_duplicates("case_id")
    history = np.stack([study.historical_values(r) for r in day.itertuples()])
    with torch.inference_mode():
        latent = pool(engine.pipe, history)
    lookup = {case: i for i, case in enumerate(day.case_id)}
    x = regressors(
        rows.delivery_start_utc.dt.tz_convert("Europe/Berlin"),
        rows[[f"{name}_4site_mean" for name in WEATHER]],
        rows.last_observable_idaep_eur_mwh,
        frozen["pca"].transform(latent)[rows.case_id.map(lookup).to_numpy()],
    )
    estimate = frozen["model"].predict(x)
    return as_reference(
        rows.forecast_id, estimate[:, None] + frozen["calibration"], "B03", estimate
    )


def phase6_weather_reference(study):
    cols = ("wind_speed_100m", "shortwave_radiation", "temperature_2m", "cloud_cover")
    names = ("wind_speed_ms", "shortwave_radiation_wm2", "temperature_c", "cloud_cover_pct")
    old = pd.read_parquet(
        IDENTITIES[5],
        columns=["episode_id", "delivery", "auction", "actual", "target_release"],
        filters=[("target_release", "<", pd.Timestamp(study.cfg["training_end_utc"]))],
    )
    if not old.target_release.lt(study.cfg["training_end_utc"]).all():
        raise ValueError("Numerical weather training crossed the cutoff")
    old_w = pd.read_parquet(
        IDENTITIES[6], columns=["episode_id", "location", *(f"new_{key}" for key in cols)]
    )
    old_w = old_w[old_w.episode_id.isin(old.episode_id)]
    new = study.features[study.features.spread_forecast_eligible]
    new_w = study.weather[study.weather.forecast_id.isin(new.forecast_id)]

    def design(stamps, da, weather):
        hrs, dow = stamps.dt.hour, stamps.dt.day_of_week
        return np.column_stack(
            (
                da,
                np.sin(hrs * np.pi / 12),
                np.cos(hrs * np.pi / 12),
                np.sin(dow * 2 * np.pi / 7),
                np.cos(dow * 2 * np.pi / 7),
                weather,
            )
        )

    prior = old_w.pivot(index="episode_id", columns="location", values=[f"new_{x}" for x in cols])
    cur = new_w.pivot(index="forecast_id", columns="site", values=list(names))
    if list(prior.columns.get_level_values(1)) != list(cur.columns.get_level_values(1)):
        raise ValueError("Weather sites differ from the frozen recipe")
    xx = design(old.delivery, old.auction, prior.reindex(old.episode_id).to_numpy())
    x = design(
        new.delivery_start_utc, new.day_ahead_price_eur_mwh, cur.reindex(new.forecast_id).to_numpy()
    )
    fit = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=64),
    )
    fit.fit(xx, old.actual - old.auction)
    joblib.dump(fit, study.root / "phase6-weather-reconstructed.joblib")
    estimate = fit.predict(x) + new.day_ahead_price_eur_mwh.to_numpy()
    return as_reference(new.forecast_id, np.full((len(new), 7), np.nan), "B04", estimate), len(old)


def analogues(study):
    m = historical_market(study)
    hourly = same_neighbor(study, m, archive_days(m))
    folder = study.root / "retrieval"
    info = pd.read_parquet(folder / "analogue-information.parquet")
    info = study.features[["forecast_id", "local_hour", "day_ahead_price_eur_mwh"]].merge(
        info, on="forecast_id", validate="one_to_one"
    )
    info["band"] = info.local_hour // 6
    subset = info.sort_values("local_hour").drop_duplicates(["analogue_block", "band"])
    clean = info.drop(columns=QCOLS).merge(
        subset[["analogue_block", "band", "local_hour", *QCOLS]].rename(
            columns={"local_hour": "reference_hour"}
        ),
        on=["analogue_block", "band"],
        validate="many_to_one",
    )
    q = clean[QCOLS].to_numpy() + clean.day_ahead_price_eur_mwh.fillna(0).to_numpy()[:, None]
    numerical = as_reference(clean.forecast_id, q, "R_same")
    descriptions = {}
    for key, block in subset.groupby("analogue_block"):
        target = "spread" if key.endswith(":spread") else "price"
        lines = []
        for band, group in block.groupby("band"):
            q = ", ".join(f"{value:.2f}" for value in group[QCOLS].iloc[0].to_numpy())
            hour = int(group.local_hour.iloc[0])
            lines.append(f"{6 * band:02d}–{6 * band + 6:02d} Berlin uses hour {hour:02d}: {q}")
        descriptions[key] = (
            f"Historical {target} scenarios in EUR/MWh at quantiles 5, 10, 25, 50, 75, 90, 95%. "
            + "; ".join(lines)
            + "."
        )
    save(clean, folder / "matched-information.parquet")
    json_file(folder / "matched-text.json", descriptions)
    return hourly, numerical


def baselines(study, engine):
    f = study.features
    native = run_native(engine, study, [(b, ()) for _, b in f.groupby(KEY, sort=False)])
    native["strategy"] = "B02"
    hourly, r_same = analogues(study)
    d1 = d1_adapter(study, engine)
    weather, training = phase6_weather_reference(study)
    ids = set(d1.forecast_id)
    old = pd.concat(frozen_h60(study), ignore_index=True)
    mapping = {"DA": "B01", "A06": "B03", "R_frozen": "B05", "B8": "B06"}
    original = old[old.strategy.isin(mapping)].copy()
    original["strategy"] = original.strategy.map(mapping)
    # The best available D1 adapter is already weather-conditioned.
    # B04 and B06 explicitly alias it rather than creating new D1 models.
    frozen = pd.concat(
        [
            original,
            native,
            d1,
            d1.assign(strategy="B04"),
            d1.assign(strategy="B06"),
            weather,
            hourly[hourly.forecast_id.isin(ids)].assign(strategy="B05"),
            r_same,
        ],
        ignore_index=True,
    )
    fields = ["point", *QCOLS]
    control = (
        d1.set_index("forecast_id")[fields].add(
            hourly.set_index("forecast_id").loc[d1.forecast_id, fields]
        )
        * 0.5
    )
    control["strategy"] = "C_control"
    control = pd.concat(
        [control.reset_index(), old[old.strategy.eq("B5")].assign(strategy="C_control")],
        ignore_index=True,
    )
    result = pd.concat([frozen, control], ignore_index=True)
    if result.duplicated(["forecast_id", "strategy"]).any():
        raise ValueError("Duplicate reference coverage")
    save(result, study.root / "baselines.parquet")
    json_file(
        study.root / "baseline-lock.json",
        {
            "sha256": digest(study.root / "baselines.parquet"),
            "weather_pre2026_products": training,
            "rows": len(result),
            "D1_aliases": {"B04": "B03", "B06": "B03"},
            "retrieval_hours": digest(study.root / "retrieval/matched-information.parquet"),
            "retrieval_neighbors": digest(study.root / "retrieval/neighbor-ledger.parquet"),
            "retrieval_text": digest(study.root / "retrieval/matched-text.json"),
        },
    )
    print(f"Locked {len(result)} numeric rows before any text experiment.", flush=True)


def prompt_plan(study):
    path = study.root / "retrieval/matched-information.parquet"
    blocks = pd.read_parquet(path, columns=["forecast_id", "analogue_block"])
    frame = study.features.merge(blocks, on="forecast_id", validate="one_to_one")
    descriptions = json.loads((path.parent / "matched-text.json").read_text(encoding="utf-8"))
    groups = {
        f"g{i:02d}": block
        for i, (_, block) in enumerate(frame.groupby([*KEY, "analogue_block"], sort=False))
    }
    ledger, plan = [], {}
    for arm in schedule():
        combos = []
        for gid, block in groups.items():
            row = block.iloc[0]
            brief = render(study, row, arm, descriptions[row.analogue_block])
            encoded = json.dumps([asdict(part) for part in brief.parts], ensure_ascii=False)
            signature = hashlib.sha256(encoded.encode()).hexdigest()
            combos.append((gid, brief, signature))
            ledger.append(
                {
                    "strategy": arm,
                    "group": gid,
                    "mode": row["mode"],
                    "case_id": row.case_id,
                    "analogue_block": row.analogue_block,
                    "status": brief.status,
                    "fact_ids": "|".join(brief.fact_ids),
                    "source_ids": "|".join(brief.source_ids),
                    "text": "\n".join(part.sentence for part in brief.parts),
                    "model_statement": encoded,
                    "statement_sha256": signature,
                    "horizon": study.cfg["path_quarters"][row["mode"]],
                    "last_target": row.latest_observable_target_utc,
                    "cutoff": row.frozen_news_cutoff_utc,
                }
            )
        plan[arm] = combos
    save(pd.DataFrame(ledger), study.root / "prompt-ledger.parquet")
    save(
        pd.concat([b[["forecast_id"]].assign(group=g) for g, b in groups.items()]),
        study.root / "prompt-product-map.parquet",
    )
    return plan, groups


def run(study, stage):
    directory = study.root
    lock_path = directory / "design-lock.json"
    design = freeze(study)
    if lock_path.exists() and json.loads(lock_path.read_text(encoding="utf-8")) != design:
        raise ValueError("Phase 9 forecast recipe changed after registration")
    if not lock_path.exists():
        json_file(lock_path, design)
    engine = NativeEngine(settings())
    lock = directory / "baseline-lock.json"
    if not lock.exists():
        baselines(study, engine)
    numeric = json.loads(lock.read_text(encoding="utf-8"))
    if digest(directory / "baselines.parquet") != numeric["sha256"]:
        raise ValueError("Frozen numerical references changed")
    if stage == "baselines":
        return
    plan, groups = prompt_plan(study)
    native = directory / "text"
    native.mkdir(exist_ok=True)
    ref = pd.read_parquet(directory / "baselines.parquet").query("strategy == 'B02'")
    ref = ref.set_index("forecast_id")
    output_lock = native / "completed.json"
    completed = json.loads(output_lock.read_text(encoding="utf-8")) if output_lock.exists() else {}
    reused = {}
    for arm, combos in plan.items():
        path = native / f"{arm}.parquet"
        if path.exists() and completed.get(arm, {}).get("sha256") == digest(path):
            cached = pd.read_parquet(path).set_index("forecast_id")
            for gid, brief, key in combos:
                if brief.parts:
                    reused[gid, key] = cached.loc[groups[gid].forecast_id].reset_index()
            print(f"{arm} verified from cache", flush=True)
            continue
        begin = perf_counter()
        results, pending = [], []
        for gid, brief, key in combos:
            block = groups[gid]
            if not brief.parts:
                values = ref.loc[block.forecast_id].reset_index()
                results.append(values.assign(status="abstained", text_words=0))
            elif (gid, key) in reused:
                results.append(reused[gid, key])
            else:
                pending.append((gid, brief, key))
        if pending:
            predicted = run_native(
                engine, study, [(groups[gid], brief.parts) for gid, brief, _ in pending]
            ).set_index("forecast_id")
            for gid, _, key in pending:
                frame = predicted.loc[groups[gid].forecast_id].reset_index().assign(status="active")
                reused[gid, key] = frame
                results.append(frame)
        out = pd.concat(results, ignore_index=True)
        if len(out) != len(study.features) or not out.forecast_id.is_unique:
            raise ValueError("Incomplete native forecast coverage")
        save(out.assign(strategy=arm), path)
        completed[arm] = {
            "sha256": digest(path),
            "paths": len(pending),
            "elapsed": perf_counter() - begin,
        }
        json_file(output_lock, completed)
        print(f"{arm}: {len(pending)} new paths in {completed[arm]['elapsed']:.1f} s", flush=True)
    json_file(
        directory / "forecast-lock.json",
        {
            "baseline_sha256": numeric["sha256"],
            "completed_sha256": digest(output_lock),
            "prompts_sha256": digest(directory / "prompt-ledger.parquet"),
            "product_map_sha256": digest(directory / "prompt-product-map.parquet"),
            "design_sha256": digest(lock_path),
            "arms": len(completed),
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("materialize", "audit", "baselines", "all"))
    cli.add_argument("--archive", type=Path)
    args = cli.parse_args()
    if args.stage == "materialize":
        if args.archive is None:
            cli.error("--archive is required")
        materialize(args.archive)
    else:
        study = Study()
        if args.stage == "audit":
            print(f"Verified {len(study.features)} issue clocks and {len(study.sources)} sources.")
        else:
            with threadpool_limits(limits=1):
                run(study, args.stage)
