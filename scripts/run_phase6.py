"""Staged, resumable empirical experiment. Diagnostics remain off the issue ledger."""

import argparse
import hashlib
import json
from dataclasses import asdict
from importlib.metadata import version
from time import perf_counter

import numpy as np
import pandas as pd
from huggingface_hub.errors import LocalEntryNotFoundError
from phase3_data import Corpus
from phase5a_zero_shot import ROOT as PHASE5A
from phase6_llm import LocalTranslator
from phase6_native import CONFIG, PHASE5B, ROOT, NativeEngine, context_frame, settings
from run_phase2 import json_file, save_frame

from energy_tsfm_r.evaluation.phase2 import QCOLS, Q
from energy_tsfm_r.models.text_steered_chronos import utc_naive
from intelligence.contextual_steering import (
    Arm,
    candidate_arms,
    diagnostic_arms,
    make_statements,
    render,
)

ISSUE_KEYS = [
    "episode_id",
    "issue",
    "delivery",
    "auction",
    "partition",
    "phase6_cohort",
    "revision_supported",
    "rapid_wind_revision",
    "rapid_solar_revision",
    "effective_steps",
]
CACHED = {
    "phase5b": "T05",
    "economic": "T06",
    "directional": "T07",
    "analogue_original": "T08",
}


class Study:
    def __init__(self):
        self.cfg = settings()
        self.origins = pd.read_parquet(ROOT / "origins.parquet")
        self.evidence = pd.read_parquet(ROOT / "source-evidence.parquet").set_index("episode_id")
        self.matched = {
            part: pd.read_parquet(PHASE5B / f"forecasts-{part}.parquet")
            for part in ("development", "validation", "evaluation")
        }
        self.corpus = Corpus()
        self.engine = NativeEngine(self.cfg)
        self.tokenizer = self.engine.tokenizer
        self.llm = None
        self.llm_unavailable = False
        self.core = candidate_arms()
        self.diagnostic = diagnostic_arms()
        manifest = {
            "registration": json.loads((ROOT / "registration.json").read_text()),
            "config": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
            "origins": hashlib.sha256((ROOT / "origins.parquet").read_bytes()).hexdigest(),
            "chronos_package": version("chronos-forecasting"),
            "chronos_checkpoint": self.corpus.spec,
            "native_text_version": self.engine.version,
            "core_arms": {k: asdict(v) for k, v in self.core.items()},
            "diagnostic_arms": {k: asdict(v) for k, v in self.diagnostic.items()},
        }
        key = ROOT / "native-run.json"
        if key.exists() and json.loads(key.read_text()) != manifest:
            raise ValueError("Phase 6 registration changed. Retain the prior artifacts.")
        json_file(key, manifest)

    def llm_rows(self, texts, histories):
        if self.llm is None and not self.llm_unavailable:
            try:
                self.llm = LocalTranslator(self.cfg)
            except LocalEntryNotFoundError:
                self.llm_unavailable = True
        if self.llm is None:
            return [{"sign": None, "translator_model": "local_snapshot_unavailable"} for _ in texts]
        return self.llm.choose(texts, histories)

    def historical_forecast(self, rows, cached, part, name, arm):
        if cached is None:
            return rows, []
        forecasts = self.matched[part]
        forecasts = forecasts[forecasts.arm.eq(cached)].set_index("episode_id")
        known = rows[rows.episode_id.isin(forecasts.index)][ISSUE_KEYS].copy()
        if known.empty:
            return rows, []
        prior = forecasts.loc[known.episode_id]
        known[["point", *QCOLS]] = prior[["point", *QCOLS]].to_numpy()
        known["arm"], known["family"] = name, arm.family
        known["translator"], known["narrative_style"] = arm.translator, arm.narrative
        known["source_layer"], known["offline"] = arm.source, arm.offline
        used = ~prior.translation_missing.to_numpy()
        known["translated"], known["abstention_reason"] = used, np.where(used, "", "legacy_missing")
        known["contextual_text"] = [
            render(self.evidence.loc[key].to_dict(), arm) for key in known.episode_id
        ]
        known["forecast_seconds"] = prior.seconds.to_numpy()
        known["encoder_seconds"], known["translation_seconds"] = np.nan, np.nan
        known["token_count"] = self.count_tokens(known.contextual_text)
        known["native_token_count"] = known.token_count
        known["legacy_arm"] = cached
        known["hypothesis_sign"] = [
            self.evidence.loc[k, "spread_hypothesis"] if name == "directional" else 0
            for k in known.episode_id
        ]
        return rows.loc[~rows.episode_id.isin(known.episode_id)], [known]

    def count_tokens(self, statements):
        encoded = self.tokenizer(list(statements), add_special_tokens=False)["input_ids"]
        return [len(row) for row in encoded]

    def run_arm(self, rows, part, name, arm):
        role = "offline" if arm.offline else "empirical"
        directory = ROOT / "batches" / part / role / name
        directory.mkdir(parents=True, exist_ok=True)
        rows, outputs = self.historical_forecast(rows, CACHED.get(name), part, name, arm)
        self.engine.encoder.cached = {}
        started = perf_counter()
        for start in range(0, len(rows), self.cfg["batch_size"]):
            batch = rows.iloc[start : start + self.cfg["batch_size"]]
            location = directory / f"{start:04}"
            saved = location.with_suffix(".parquet")
            if saved.exists():
                found = pd.read_parquet(saved)
                np.testing.assert_array_equal(found.episode_id, batch.episode_id)
                outputs.append(found)
                continue
            request = self.corpus.market.market.request(
                batch.delivery_index.to_numpy(),
                60,
                self.cfg["context_quarters"],
                "spread",
                "F0",
                Q,
                f"phase6-{name}",
            )
            ids = batch.episode_id.tolist()
            cutoffs = dict(zip(ids, map(utc_naive, request.origins.last_delivery), strict=True))
            np.testing.assert_array_equal(
                list(cutoffs.values()), list(map(utc_naive, batch.last_delivery))
            )
            context = context_frame(ids, cutoffs.values(), request.history)
            evidence = self.evidence.loc[ids].to_dict("records")
            trans_start = perf_counter()
            narratives = [render(row, arm, self.tokenizer) for row in evidence]
            model_choice = (
                self.llm_rows(narratives, request.history)
                if (arm.translator == "S3")
                else [{} for _ in ids]
            )
            translated = [
                make_statements(
                    origin,
                    source,
                    sentence,
                    arm,
                    self.cfg["prediction_quarters"],
                    self.engine.version,
                    selected.get("sign"),
                )
                for origin, source, sentence, selected in zip(
                    batch.itertuples(), evidence, narratives, model_choice, strict=True
                )
            ]
            trans_seconds = (perf_counter() - trans_start) / len(ids)
            parts = {key: item[0] for key, item in zip(ids, translated, strict=True)}
            path, native, elapsed, encoder_seconds, rss = self.engine.predict(
                context,
                cutoffs,
                parts,
                self.cfg["prediction_quarters"],
                self.cfg["context_quarters"],
            )
            native.save(location.with_suffix(".json"))
            if arm.translator == "S3":
                json_file(
                    location.with_suffix(".llm.json"), dict(zip(ids, model_choice, strict=True))
                )
            points = batch[ISSUE_KEYS].assign(
                item_id=ids,
                timestamp=batch.delivery.dt.tz_localize(None),
                arm=name,
                family=arm.family,
                translator=arm.translator,
                narrative_style=arm.narrative,
                source_layer=arm.source,
                contextual_text=narratives,
                offline=arm.offline,
                translated=[bool(x) for x in parts.values()],
                abstention_reason=[x[1] for x in translated],
                translation_seconds=trans_seconds,
                forecast_seconds=elapsed / len(ids),
                encoder_seconds=encoder_seconds / len(ids),
                rss_bytes=rss,
                token_count=self.count_tokens(narratives),
                native_token_count=self.count_tokens(
                    [" ".join(x.sentence for x in statements) for statements in parts.values()]
                ),
                hypothesis_sign=[x[2] for x in translated],
                legacy_arm="",
            )
            points = points.merge(
                path, on=["item_id", "timestamp"], validate="one_to_one", how="left"
            )
            if points[QCOLS].isna().any().any():
                raise ValueError("Forecast does not cover the delivery quarter")
            points[QCOLS] = points[QCOLS].add(points.auction, axis="index")
            points["point"] = points["q0.5"]
            save_frame(location.with_suffix(".trajectory.parquet"), path)
            save_frame(saved, points.drop(columns=["item_id", "timestamp"]))
            outputs.append(points.drop(columns=["item_id", "timestamp"]))
        result = pd.concat(outputs, ignore_index=True)
        print(
            f"{part} {name}: {len(result)} points ({result.translated.sum()} statements), "
            f"{perf_counter() - started:.1f} s",
            flush=True,
        )
        return result

    def benchmarks(self, rows, partition):
        old = self.matched[partition]
        dense = pd.read_parquet(PHASE5A / "dense-forecasts.parquet").set_index("episode_id")
        groups = []
        for name, old_arm, dense_arm in (
            ("DA", "T00", "B0"),
            ("A06", "A06", "B4"),
            ("B5", "B5", "B5"),
            ("B8", None, "B8"),
            ("XGBoost", None, "B2"),
            ("analogue_numeric", None, "analogue_fixed"),
            ("residual_numeric", None, "R10_residual"),
        ):
            cols = [dense_arm + "_" + q for q in QCOLS]
            frame = rows[ISSUE_KEYS].copy()
            if set(cols) <= set(dense.columns):
                frame[QCOLS] = dense.reindex(rows.episode_id)[cols].to_numpy()
            else:
                frame[QCOLS] = np.nan
            if old_arm is not None:
                lookup = old[old.arm.eq(old_arm)].set_index("episode_id").reindex(rows.episode_id)
                frame[QCOLS] = np.where(frame[QCOLS].notna(), frame[QCOLS], lookup[QCOLS])
            frame["point"] = rows.auction.to_numpy() if name == "DA" else frame["q0.5"]
            frozen_point = f"{dense_arm}_point"
            if frozen_point in dense:
                cached_point = dense[frozen_point].reindex(frame.episode_id).to_numpy()
                frame["point"] = np.where(np.isfinite(cached_point), cached_point, frame.point)
            if name == "analogue_numeric":
                median = self.evidence.loc[rows.episode_id, "analogue_median"].to_numpy()
                frame["point"] = frame.point.fillna(
                    pd.Series(median + rows.auction.to_numpy(), index=frame.index)
                )
            frame = frame.dropna(subset=["point"]).assign(
                arm=name, family="reference", translator="S0", narrative_style="N0", offline=False
            )
            groups.append(frame)
        return pd.concat(groups, ignore_index=True)

    def lock_evaluation(self, combined):
        valid = combined[(combined.phase6_cohort == "representative") & ~combined.offline]
        values = valid.pivot(index="episode_id", columns="arm", values="point")
        truth = self.origins.set_index("episode_id").actual.reindex(values.index)
        mae = values.sub(truth, axis=0).abs().mean()
        vocab = min(("vocab_quarter", "vocab_duration"), key=mae.get)
        analogue = min(
            (
                "analogue_original",
                "analogue_compact",
                "analogue_detailed",
                "analogue_uncertain",
                "analogue_waypoint",
            ),
            key=mae.get,
        )
        eligible = [vocab, analogue, "compact", "uncertainty", "constrained"]
        candidates = [
            (
                float((values.A06 + weight * (values[arm] - values.S0) - truth).abs().mean()),
                weight,
                arm,
            )
            for arm in eligible
            for weight in self.cfg["adapted_weight_grid"]
        ]
        validation_mae, weight, adapted_arm = min(candidates)
        expanded = [
            k for k in sorted(eligible, key=mae.get) if (values[k] - values.S0).abs().gt(1e-4).any()
        ][: self.cfg["maximum_promoted_for_expansion"]]
        lock = {
            "validation_n": len(values),
            "validation_mae": mae.dropna().to_dict(),
            "vocabulary": vocab,
            "analogue": analogue,
            "expansion": expanded,
            "adapted": {"arm": adapted_arm, "weight": weight, "validation_mae": validation_mae},
            "locked_before_scoring_2026": True,
            "uses_2027_targets": False,
        }
        p = ROOT / "validation-lock.json"
        if p.exists() and json.loads(p.read_text()) != lock:
            raise ValueError("Saved 2025 selection differs from the rerun")
        json_file(p, lock)
        return lock

    def stage(self, part):
        rows = self.origins[self.origins.partition.eq(part)]
        if part == "evaluation":
            self.evaluate_retrospective(rows, part)
            return
        panel = rows[rows.phase6_panel]
        pieces = [
            self.benchmarks(panel, part),
            self.run_arm(panel, part, "S0", Arm("reference", "N0", "S0", "none")),
        ]
        arms = (
            self.core
            if part == "validation"
            else {
                name: self.core[name]
                for name in ("compact", "phase5b", "vocab_duration", "constrained")
            }
        )
        pieces.extend(self.run_arm(panel, part, name, arm) for name, arm in arms.items())
        output = pd.concat(pieces, ignore_index=True)
        save_frame(ROOT / f"forecasts-{part}.parquet", output)
        if part == "validation":
            self.lock_evaluation(output)

    def run_diagnostics(self):
        part = "validation"
        subset = self.origins[self.origins.phase6_diagnostic]
        baseline = self.run_arm(
            subset, part, "diagnostic_S0", Arm("robustness", "N0", "S0", "none", offline=True)
        )
        outputs = [baseline]
        outputs.extend(
            self.run_arm(subset, part, name, arm) for name, arm in self.diagnostic.items()
        )
        save_frame(
            ROOT / "offline-diagnostic-forecasts.parquet", pd.concat(outputs, ignore_index=True)
        )

    def evaluate_retrospective(self, rows, part):
        lock = json.loads((ROOT / "validation-lock.json").read_text())
        original = rows[~rows.phase6_cohort.eq("expansion")]
        audit_ids = self.matched[part].loc[self.matched[part].arm.eq("T07"), "episode_id"]
        audit = original[original.episode_id.isin(audit_ids)]
        combined = [
            self.benchmarks(rows, part),
            self.run_arm(rows, part, "S0", Arm("reference", "N0", "S0", "none")),
        ]
        full = {
            "phase5b",
            lock["vocabulary"],
            lock["analogue"],
            lock["adapted"]["arm"],
            "constrained",
            "compact",
            "uncertainty",
            *lock["expansion"],
        }
        for name in sorted(full):
            subset = rows if name in lock["expansion"] else original
            combined.append(self.run_arm(subset, part, name, self.core[name]))
        for name in ("factual", "economic", "directional", "llm", "analogue_original"):
            if name not in full:
                subset = original if name == "analogue_original" else audit
                combined.append(self.run_arm(subset, part, name, self.core[name]))
        save_frame(ROOT / "forecasts-evaluation.parquet", pd.concat(combined, ignore_index=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("development", "validation", "diagnostics", "evaluation", "all"),
        default="all",
    )
    args = parser.parse_args()
    if not (ROOT / "synthetic" / "mechanism-scores.csv").exists():
        raise ValueError("Complete the synthetic mechanism stage first")
    study = Study()
    for part in ("development", "validation", "diagnostics", "evaluation"):
        if args.stage in ("all", part):
            if part == "diagnostics":
                study.run_diagnostics()
            else:
                study.stage(part)


if __name__ == "__main__":
    main()
