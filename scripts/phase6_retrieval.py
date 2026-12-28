"""Reproduce the exact historical neighbors behind the numerical and text arms."""

import numpy as np
import pandas as pd
from phase5_signals import ROOT as PHASE5
from phase5a_dense import Dense, batch_distance
from phase6_native import ROOT
from run_phase2 import json_file, save_frame
from threadpoolctl import threadpool_limits

from energy_tsfm_r.retrieval.numerical import weighted_quantiles, weights


def main():
    study = Dense()
    origins = pd.read_parquet(ROOT / "origins.parquet")
    evidence = pd.read_parquet(ROOT / "source-evidence.parquet").set_index("episode_id")
    legacy = pd.Index(
        pd.read_parquet(PHASE5 / "origins.parquet", columns=["episode_id"]).episode_id
    )
    latest = pd.Index(study.rows.episode_id)
    old_pos = legacy.get_indexer(origins.episode_id)
    new_pos = latest.get_indexer(origins.episode_id)
    arrays = study.study.arrays
    traces, estimates = [], []
    for i, query in enumerate(origins.itertuples()):
        archived, current = old_pos[i], new_pos[i]
        if archived >= 0:
            mask = arrays["ranks"][archived, 0] >= 0
            picked = arrays["ranks"][archived, 0, mask]
            distance = arrays["distances"][archived, 0, mask]
            mass = weights(distance, 0.25)
        else:
            if current < 0:
                raise ValueError("Registered issue is missing from the frozen retrieval indices")
            index = study.archive_n + current
            pool = study.idx.eligible(index)
            distance = batch_distance(study.vectors["adapted"], [index], pool)[0]
            picked, distance = study.idx.ranked(pool, distance, 36, 50)
            mass = weights(distance, 0.25)
        archive = study.archive.iloc[picked]
        assert (archive.memory_release <= query.issue).all()
        assert (archive.continuation_end < query.context_start).all()
        values = archive.spread.to_numpy()
        quant = weighted_quantiles(values, mass)
        prior = evidence.loc[query.episode_id, ["analogue_low", "analogue_median", "analogue_high"]]
        np.testing.assert_allclose(quant[[0, 3, 6]], prior.to_numpy(dtype=float), atol=0.005)
        residual = archive.chronological_residual.to_numpy()
        available = np.isfinite(residual)
        traces.append(
            pd.DataFrame(
                {
                    "episode_id": query.episode_id,
                    "issue": query.issue,
                    "rank": np.arange(1, len(picked) + 1),
                    "neighbor_id": archive.episode_id,
                    "neighbor_delivery": archive.delivery,
                    "neighbor_continuation_end": archive.continuation_end,
                    "release": archive.memory_release,
                    "weight": mass,
                    "distance": distance,
                    "released_neighbor_spread": values,
                    "historical_actual_minus_a06": residual,
                }
            )
        )
        estimates.append(
            {
                "episode_id": query.episode_id,
                "same_neighbor_residual": 0.10 * (mass @ np.nan_to_num(residual)),
                "residual_supported_weight": mass[available].sum(),
                "neighbors": len(picked),
                "temperature": 0.25,
            }
        )
    trace = pd.concat(traces, ignore_index=True)
    result = pd.DataFrame(estimates)
    save_frame(ROOT / "retrieval-neighbor-evidence.parquet", trace)
    save_frame(ROOT / "same-neighbor-residual.parquet", result)
    json_file(
        ROOT / "retrieval-parity.json",
        {
            "queries": len(result),
            "neighbor_references": len(trace),
            "saved_weighted_quantiles_reproduced": True,
            "residual_strength": 0.1,
            "missing_residual_policy": "Zero contribution at the original weight",
            "mean_residual_supported_weight": float(result.residual_supported_weight.mean()),
        },
    )
    print(
        f"Verified {len(trace)} same-neighbor records on {len(result)} registered queries.",
        flush=True,
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
