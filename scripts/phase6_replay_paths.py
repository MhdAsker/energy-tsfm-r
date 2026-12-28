"""Reproduce full native curves for the future research terminal's initial issue set."""

import json

import numpy as np
import pandas as pd
from phase3_data import Corpus
from phase6_native import ROOT, NativeEngine, context_frame, settings
from run_phase2 import save_frame

from energy_tsfm_r.evaluation.phase2 import Q
from energy_tsfm_r.models.text_steered_chronos import utc_naive
from intelligence.contextual_steering import Arm, candidate_arms, make_statements, render


def main():
    root = ROOT / "dashboard-curves"
    root.mkdir(exist_ok=True)
    sample = pd.read_parquet(ROOT / "origins.parquet")
    evidence = pd.read_parquet(ROOT / "source-evidence.parquet").set_index("episode_id")
    scored = pd.read_parquet(ROOT / "empirical-scoring.parquet")
    prepared = scored.query("partition == 'evaluation' and arm == 'directional'")
    monthly = prepared.sort_values("issue").groupby(prepared.delivery.dt.month).head(1)
    genuine = prepared.sort_values("incremental_usefulness")
    cases = pd.concat([genuine.head(1), genuine.tail(1)]).drop_duplicates("episode_id")
    cases = cases[["episode_id", "issue", "delivery"]].assign(
        case=["largest_harm", "largest_gain"][: len(cases)]
    )
    save_frame(root / "retrospective-case-ids.parquet", cases)
    ids_selected = set(monthly.episode_id) | set(cases.episode_id)
    subset = sample[sample.episode_id.isin(ids_selected)].sort_values("issue")
    cfg = settings()
    corpus = Corpus()
    native = NativeEngine(cfg)
    ids = subset.episode_id.tolist()
    cutoffs = dict(zip(ids, map(utc_naive, subset.last_delivery), strict=True))
    length = cfg["prediction_quarters"]
    request = corpus.market.market.request(
        subset.delivery_index.to_numpy(),
        60,
        cfg["context_quarters"],
        "spread",
        "F0",
        Q,
        "phase6-replay",
    )
    context = context_frame(ids, cutoffs.values(), request.history)
    lookup = {str(r.episode_id): r for r in subset.itertuples()}
    all_curves = []
    lock = json.loads((ROOT / "validation-lock.json").read_text())
    available = candidate_arms()
    arms = {"S0": Arm("reference", "N0", "S0", "none")}
    arms.update(
        {
            name: available[name]
            for name in (
                "factual",
                "phase5b",
                "economic",
                "directional",
                "analogue_original",
                lock["vocabulary"],
            )
        }
    )
    for label, arm in arms.items():
        file = root / f"{label}.parquet"
        if file.exists():
            path = pd.read_parquet(file)
            assert set(path.episode_id) == set(ids)
            all_curves.append(path)
            continue
        sentences = {}
        for key in ids:
            row, source = lookup[key], evidence.loc[key].to_dict()
            text = render(source, arm)
            sentences[key] = make_statements(row, source, text, arm, length, native.version)[0]
        curves, text, *_ = native.predict(
            context, cutoffs, sentences, length, cfg["context_quarters"]
        )
        text.save(root / f"{label}.json")
        curves = curves.rename(columns={"item_id": "episode_id", "timestamp": "valid_time"})
        curves["valid_time"] = curves.valid_time.dt.tz_localize("UTC")
        curves = curves.merge(
            subset[["episode_id", "issue", "delivery", "auction"]],
            on="episode_id",
            validate="many_to_one",
        )
        curves["arm"] = label
        results = scored[scored.arm.eq(label) & scored.episode_id.isin(ids)].set_index("episode_id")
        checked = curves[curves.valid_time.eq(curves.delivery)].set_index("episode_id")
        common = list(results.index.intersection(checked.index))
        if common:
            np.testing.assert_allclose(
                (checked["q0.5"] + checked.auction).loc[common],
                results.point.loc[common],
                rtol=3e-4,
                atol=0.005,
            )
        save_frame(file, curves)
        all_curves.append(curves)
        print(f"dashboard trajectories {label}: {len(ids)} matched issues", flush=True)
    save_frame(ROOT / "dashboard-trajectories.parquet", pd.concat(all_curves, ignore_index=True))


if __name__ == "__main__":
    main()
