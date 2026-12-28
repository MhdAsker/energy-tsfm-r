"""Staged, resumable native Chronos-3 weather and analogue experiments."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml
from huggingface_hub import snapshot_download
from phase3_data import Corpus
from phase5_signals import ROOT as PHASE5
from phase5a_zero_shot import ROOT as PHASE5A
from phase5b_prepare import CONFIG, ROOT, verify_baseline
from run_phase2 import json_file, save_frame

from energy_tsfm_r.evaluation.phase2 import QCOLS, Q
from energy_tsfm_r.models.chronos import Chronos
from energy_tsfm_r.models.text_steered_chronos import NativeTextForecaster
from intelligence.market_narrator import NUMERICAL_FIELDS, weather_language

NATIVE = ("T02", "T03", "T03L", "T04", "T05", "T06", "T07", "T08", "T12", "T13")
LANGUAGE = ("T04", "T05", "T06", "T07", "T08")
COMPARE = ("T00", "T01", "A06", "B5", "B8")


class Study:
    def __init__(self):
        baseline_sha = verify_baseline()
        self.cfg = yaml.safe_load(CONFIG.read_text())
        self.sample = pd.read_parquet(ROOT / "experiment-sample.parquet")
        self.narrative = pd.read_parquet(ROOT / "narratives.parquet").set_index("episode_id")
        self.corpus = Corpus()
        torch.set_num_threads(self.cfg["torch_threads"])
        self.native = None
        self.model = None
        self.cache = ROOT / "experiments"
        self.cache.mkdir(exist_ok=True)
        paths = (CONFIG, ROOT / "experiment-sample.parquet", ROOT / "narratives.parquet")
        digest = hashlib.sha256()
        for path in paths:
            digest.update(path.read_bytes())
        identity = {
            "experiment_sha256": digest.hexdigest(),
            "phase5a_sha256": baseline_sha,
            "checkpoint": self.corpus.spec,
            "device": self.corpus.device,
            "torch_version": torch.__version__,
            "translator": self.cfg["translator"],
        }
        lock = self.cache / "run.json"
        if lock.exists() and json.loads(lock.read_text()) != identity:
            raise ValueError("Phase 5B cache has different input or forecast settings")
        json_file(lock, identity)

    def get_native(self):
        if self.native is None:
            self.model = Chronos(self.corpus.spec, self.corpus.device)
            encoder = snapshot_download(
                self.cfg["encoder_repo"],
                revision=self.cfg["encoder_revision"],
                local_files_only=True,
            )
            self.native = NativeTextForecaster(
                self.model, encoder, self.cfg["prediction_quarters"], Q
            )
            json_file(
                ROOT / "native-interface.json",
                {
                    "model": self.corpus.spec,
                    "text_version": self.native.native.text_version,
                    "text_encoder_model": self.cfg["encoder_repo"],
                    "text_encoder_revision": self.cfg["encoder_revision"],
                    "interface": "Chronos3Pipeline.predict_df(..., text=ForecastTexts)",
                    "target": "ID-AEP minus day-ahead, EUR/MWh; direct native inference",
                    "encoder_snapshot_bytes": sum(
                        x.stat().st_size for x in Path(encoder).iterdir() if x.is_file()
                    ),
                },
            )
        return self.native

    def baseline(self, frame):
        sample = frame.drop(columns=["actual", "target_release"]).copy()
        anchor = frame.auction.to_numpy()
        phase5a = (
            pd.read_parquet(
                PHASE5A / "dense-forecasts.parquet",
                columns=[
                    "delivery",
                    *[f"{a}_{q}" for a in ("B0", "B4", "B5", "B8") for q in QCOLS],
                    "B8_point",
                    "B5_point",
                    "B4_point",
                ],
            )
            .set_index("delivery")
            .reindex(frame.delivery)
        )
        earlier = pd.read_parquet(
            PHASE5 / "origins.parquet", columns=["delivery", *QCOLS]
        ).set_index("delivery")
        a06 = earlier.reindex(frame.delivery)[QCOLS].to_numpy()
        ap = np.where(np.isfinite(phase5a["B4_q0.5"]), phase5a["B4_q0.5"], a06[:, 3])
        a06 = np.where(
            np.isfinite(phase5a[["B4_" + q for q in QCOLS]]),
            phase5a[["B4_" + q for q in QCOLS]],
            a06,
        )
        a = pd.read_parquet(PHASE5 / "origins.parquet", columns=["delivery"])
        with np.load(PHASE5 / "signals.npz") as signals:
            prior = pd.DataFrame(signals["analog_quantiles"][:, 0], index=a.delivery, columns=QCOLS)
        estimate = prior.reindex(frame.delivery)[QCOLS].to_numpy()
        b5 = np.where(
            np.isfinite(phase5a[["B5_" + q for q in QCOLS]]),
            phase5a[["B5_" + q for q in QCOLS]],
            (estimate + a06) / 2,
        )
        observed_anchor = phase5a[["B0_" + q for q in QCOLS]].to_numpy()
        baseline = [
            ("T00", anchor, observed_anchor),
            ("T01", anchor, observed_anchor),
            ("A06", ap, a06),
            ("B5", b5[:, 3], b5),
            ("B8", phase5a.B8_point.to_numpy(), phase5a[["B8_" + q for q in QCOLS]].to_numpy()),
        ]
        return pd.concat(
            [
                sample.assign(
                    arm=arm,
                    point=point,
                    translation_missing=False,
                    seconds=0.0,
                    **dict(zip(QCOLS, quantiles.T, strict=True)),
                )
                for arm, point, quantiles in baseline
                if np.isfinite(point).all()
            ],
            ignore_index=True,
        )

    def language(self, batch, arm):
        arr = self.narrative.loc[batch.episode_id]
        key = {
            "T04": "narrative_factual",
            "T05": "narrative_revision",
            "T06": "narrative_informed",
            "T07": "narrative_directional",
            "T08": "analogue_text",
        }
        if arm in key:
            return arr[key[arm]].to_dict()
        if arm == "T12":
            return {
                row.episode_id: (
                    "This delivery is identified by its quarter-hour slot on the settlement clock. "
                    f"The scheduled weekday is {row.delivery.day_name()}. "
                    "The schedule identifies the slot."
                )
                for row in batch.itertuples()
            }
        if arm == "T13":
            return {
                row.Index: weather_language(row.donor_vector)[0]["T05"]
                for row in arr.itertuples()
                if pd.notna(row.donor_issue)
            }
        return None

    def numerical(self, batch, arm):
        if arm not in {"T03", "T03L"}:
            return None
        vector = np.stack(self.narrative.loc[batch.episode_id, "numerical_vector"])
        vector = vector / np.array([10, 10, 100, 10, 10, 100])
        if arm == "T03L":
            return [dict(zip(NUMERICAL_FIELDS[:3], row[:3], strict=True)) for row in vector]
        return [dict(zip(NUMERICAL_FIELDS, row, strict=True)) for row in vector]

    def run_arm(self, frame, arm, partition):
        directory = self.cache / partition / arm
        directory.mkdir(parents=True, exist_ok=True)
        frames = []
        began = perf_counter()
        for start in range(0, len(frame), self.cfg["batch_size"]):
            batch = frame.iloc[start : start + self.cfg["batch_size"]]
            checkpoint = directory / f"{start:04}.parquet"
            if checkpoint.exists():
                found = pd.read_parquet(checkpoint)
                np.testing.assert_array_equal(found.episode_id, batch.episode_id)
                frames.append(found)
                continue
            request = self.corpus.market.market.request(
                batch.delivery_index.to_numpy(),
                60,
                self.cfg["context_quarters"],
                "spread",
                "F0",
                Q,
                f"phase5b-{arm}",
            )
            native = self.get_native()
            language = self.language(batch, arm)
            numeric = self.numerical(batch, arm)
            stamp = perf_counter()
            quantiles, missing = native.apply(
                request,
                batch.episode_id.tolist(),
                sentences=language,
                numerical=numeric,
                cache=directory / f"{start:04}.json",
            )
            data = batch.drop(columns=["actual", "target_release"]).assign(
                arm=arm,
                point=quantiles[:, 3],
                translation_missing=batch.episode_id.isin(missing),
                seconds=(perf_counter() - stamp) / len(batch),
                **dict(zip(QCOLS, quantiles.T, strict=True)),
            )
            save_frame(checkpoint, data)
            frames.append(data)
        print(
            f"{partition} {arm}: {len(frame)} products, {perf_counter() - began:.1f} s", flush=True
        )
        return pd.concat(frames, ignore_index=True)

    def run_partition(self, partition, lock=None):
        frame = self.sample[self.sample.partition.eq(partition)]
        if lock is None:
            jobs = {k: frame for k in NATIVE}
        else:
            full = {"T02", "T03", "T05", "T08", "T12", "T13", *lock["promoted_native_arms"]}
            audit = (
                frame[frame["sample"].eq("representative")]
                .groupby(frame.loc[frame["sample"].eq("representative"), "delivery"].dt.month)
                .head(4)
            )
            jobs = {k: frame if k in full else audit for k in NATIVE}
        results = pd.concat(
            [self.baseline(frame), *[self.run_arm(rows, k, partition) for k, rows in jobs.items()]],
            ignore_index=True,
        )
        save_frame(ROOT / f"forecasts-{partition}.parquet", results)
        return results

    def lock_evaluation(self, validation):
        truth = self.sample.set_index("episode_id").actual
        general = validation[validation["sample"].eq("representative")]
        points = general.pivot(index="episode_id", columns="arm", values="point")
        y = truth.loc[points.index]
        loss = points.sub(y, axis=0).abs().mean().sort_values()
        top = loss[loss.index.isin(LANGUAGE)].index[:2].tolist()
        candidates = []
        for arm in top:
            for weight in (0.0, 0.10, 0.25, 0.50):
                prediction = points.T01 + weight * (points[arm] - points.T02)
                candidates.append(
                    {
                        "arm": arm,
                        "weight": weight,
                        "validation_mae": float((prediction - y).abs().mean()),
                    }
                )
        best = min(candidates, key=lambda x: (x["validation_mae"], x["weight"]))
        frozen = {
            "promoted_native_arms": top,
            "validation_representative_n": len(points),
            "validation_mae": loss.dropna().to_dict(),
            "fixed_correction": best,
            "correction_trials": candidates,
            "external_information": "coverage-limited",
            "selection_uses_2026": False,
        }
        path = ROOT / "frozen.json"
        if path.exists() and json.loads(path.read_text()) != frozen:
            raise ValueError("2025 selection no longer reproduces the saved lock")
        json_file(path, frozen)
        return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=["development", "validation", "evaluation", "all"], default="all"
    )
    args = parser.parse_args()
    study = Study()
    if args.stage in {"development", "all"}:
        study.run_partition("development")
    if args.stage in {"validation", "all"}:
        study.lock_evaluation(study.run_partition("validation"))
    if args.stage in {"evaluation", "all"}:
        locked = json.loads((ROOT / "frozen.json").read_text())
        study.run_partition("evaluation", locked)


if __name__ == "__main__":
    main()
