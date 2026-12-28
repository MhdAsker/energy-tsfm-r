"""Probe paired native context embeddings with the existing frozen A06 head."""

import math

import numpy as np
import pandas as pd
import torch
from chronos.chronos3.text import ItemTranslation, Statement
from chronos.chronos3.text.encoding import _build_item_text
from phase3_data import ROOT as PHASE3
from phase3_data import Corpus, pool
from phase6_native import ROOT, NativeEngine, settings
from run_phase2 import json_file, save_frame

from energy_tsfm_r.models.adaptation import load_head
from energy_tsfm_r.models.text_steered_chronos import delivery_step, utc_naive
from energy_tsfm_r.training.adaptation import predict
from intelligence.contextual_steering import Arm, make_statements, render


@torch.inference_mode()
def context_latent(native, history, origin, statements, horizon):
    """Pool only target context patches, following the A06 extraction shape."""
    model = native.pipe.model
    patches = math.ceil(horizon / native.pipe.model_output_patch_size)
    if statements:
        item = ItemTranslation(utc_naive(origin.last_delivery), tuple(statements))
        organized = _build_item_text(
            item,
            columns=["target"],
            n_targets=1,
            context_length=len(history),
            prediction_length=horizon,
        )
        indicators = organized.position_rows.astype(np.float32)
        series = np.vstack((history, indicators[:, : len(history)]))
        future = np.vstack((np.full(horizon, np.nan, np.float32), indicators[:, len(history) :]))
        group = torch.zeros(len(series), dtype=torch.long)
        text = native.encoder([organized])
        hidden, form = model.encode(
            context=torch.from_numpy(series),
            group_ids=group,
            future_covariates=torch.from_numpy(future),
            num_output_patches=patches,
            text=text,
        )
    else:
        hidden, form = model.encode(
            context=torch.from_numpy(history[None, :]), num_output_patches=patches
        )
    by_row = hidden[0, -form.inputs_embeds.shape[1] :]
    context_tokens = by_row[: -(patches + 1)]
    return context_tokens.float().mean(dim=0).cpu().numpy()


def analogue_position(row, evidence, horizon):
    low, med, high = map(evidence.get, ("analogue_low", "analogue_median", "analogue_high"))
    if abs(med) < 0.12 * (high - low):
        return ()
    point = med + row.auction
    step = delivery_step(row.last_delivery, row.delivery, horizon)
    return (
        Statement(
            f"Conditional historical price scenario, a waypoint near "
            f"{point:.1f} EUR/MWh at step {step}.",
            "waypoint",
            "target",
            ((step, step),),
            value_hints=(float(point),),
        ),
    )


def main():
    if not (ROOT / "validation-lock.json").exists():
        raise ValueError("Lock the 2025 choices before the latent retrospective probe")
    cfg = settings()
    corpus = Corpus()
    native = NativeEngine({**cfg, "torch_threads": 2})
    sample = pd.read_parquet(ROOT / "origins.parquet")
    evidence = pd.read_parquet(ROOT / "source-evidence.parquet").set_index("episode_id")
    validation = sample[sample.phase6_diagnostic]
    evaluation = sample.query("partition == 'evaluation' and phase6_cohort == 'representative'")
    evaluation = evaluation.iloc[np.linspace(0, len(evaluation) - 1, 16).round().astype(int)]
    outcomes = []
    records = []
    for label, rows, scope, head_folder in (
        ("validation", validation, "development", "selection"),
        ("evaluation", evaluation, "evaluation", "models"),
    ):
        base, features = corpus.load(scope)
        chosen = pd.Index(base.delivery_index).get_indexer(rows.delivery_index)
        assert (chosen >= 0).all()
        base = base.iloc[chosen]
        arrays = {key: value[chosen] for key, value in features.items()}
        history = corpus.market.history(base.end_index.to_numpy(), spread=False).astype(np.float32)
        pooled = pool(native.pipe, history)
        np.testing.assert_allclose(pooled, arrays["latent"], atol=8e-5, rtol=2e-4)
        package = PHASE3 / head_folder / "A06" / "head.pt"
        head, _ = load_head(package)
        assert sum(x.numel() for x in head.parameters()) == 42_855
        data = evidence.loc[rows.episode_id].to_dict("records")
        window = cfg["prediction_quarters"]
        shifts = {"same_window_no_text": [], "weather_target_text": [], "analogue_target_text": []}
        for origin, vector, info in zip(rows.itertuples(), history, data, strict=True):
            weather = Arm("latent_probe", "N10", "S2")
            statements, reason, _ = make_statements(
                origin, info, render(info, weather), weather, window, native.version
            )
            historic = analogue_position(origin, info, window)
            for name, items in (
                ("same_window_no_text", ()),
                ("weather_target_text", statements),
                ("analogue_target_text", historic),
            ):
                shifts[name].append(context_latent(native, vector, origin, items, window))
                if name != "same_window_no_text":
                    records.append(
                        {
                            "episode_id": origin.episode_id,
                            "partition": label,
                            "arm": name,
                            "statement_emitted": bool(items),
                            "abstention_reason": reason
                            if name == "weather_target_text"
                            else ("" if items else "analogue_median_small_relative_to_spread"),
                            "native_sentences": [s.sentence for s in items],
                        }
                    )
        values, _ = predict(package, base, arrays)
        ref = np.stack(shifts["same_window_no_text"])
        for name, latents in {"A06_exact": pooled, **shifts}.items():
            latents = np.stack(latents)
            result, _ = predict(package, base, {**arrays, "latent": latents})
            dist = np.linalg.norm(latents - ref, axis=1)
            outcomes.append(
                rows[["episode_id", "issue", "delivery"]].assign(
                    arm=name,
                    partition=label,
                    point=result[:, 3],
                    exact_a06=values[:, 3],
                    latent_l2_from_same_window_no_text=dist,
                )
            )
        print(f"A06 latent {label}: {len(rows)} matched products and fixed head", flush=True)
    table = pd.concat(outcomes, ignore_index=True)
    save_frame(ROOT / "adapted-latent-forecasts.parquet", table)
    save_frame(ROOT / "adapted-latent-statements.parquet", pd.DataFrame(records))
    combined = table.merge(
        sample[["episode_id", "actual"]], on="episode_id", validate="many_to_one"
    )
    combined["absolute_error"] = (combined.point - combined.actual).abs()
    combined.groupby(["partition", "arm"]).agg(
        n=("episode_id", "size"),
        mae=("absolute_error", "mean"),
        mean_latent_change=("latent_l2_from_same_window_no_text", "mean"),
    ).to_csv(ROOT / "adapted-latent-audit.csv")
    json_file(
        ROOT / "adapted-latent-audit.json",
        {
            "native_weights_updated": False,
            "external_head_parameters": 42855,
            "native_public_embed_accepts_text": False,
            "internal_text_probe": True,
            "native_context_matches_a06_cache": True,
            "controlled_reference": "same_window_no_text",
            "interpretation": "Price context holds the A06 head input semantics constant. "
            "A directional "
            "spread hypothesis maps to a same-sign scenario for price at fixed auction.",
        },
    )


if __name__ == "__main__":
    main()
