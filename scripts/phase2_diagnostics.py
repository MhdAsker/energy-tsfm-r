"""Run public embedding and native text-conditioning diagnostics on 2024–2025 data."""

from __future__ import annotations

import argparse
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_phase2 import ROOT, Study, json_file, save_frame
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import adjusted_rand_score, r2_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from energy_tsfm_r.data.features.forecasting import DA
from energy_tsfm_r.models.chronos import Chronos
from energy_tsfm_r.models.text_feasibility import forecast_text_conditions

FIGURES = ROOT / "figures"
ENCODER = "Qwen/Qwen3-Embedding-0.6B"
ENCODER_REV = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


def save_fig(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


def embeddings(study: Study) -> None:
    market = study.market
    pos = np.flatnonzero((market.time >= "2024-07-01") & (market.time < "2025-12-29"))[173::149]
    pos = pos[np.isfinite(market.origins(pos, 60).auction)]
    use_training = market.time[pos] < pd.Timestamp("2025-01-01", tz="UTC")
    records = []
    for name in ("chronos3", "chronos2"):
        model = Chronos(study.cfg["models"][name], study.device)
        vectors, metadata, numeric = [], [], []
        token_shape, normalization_shape, repeat_max = None, None, None
        for begin in range(0, len(pos), 12):
            batch = pos[begin : begin + 12]
            req = market.request(batch, 60, 288, "direct", "F0", study.levels, "embedding")
            values, normalization = model.representations(req)
            if begin == 0:
                token_shape = list(values.shape[1:])
                normalization_shape = list(normalization.shape[1:])
                repeated, _ = model.representations(req)
                repeat_max = float(np.max(np.abs(values - repeated)))
            vectors.append(values[:, 0, :-2].mean(axis=1))
            hist = req.history
            numeric.append(
                np.stack(
                    [
                        hist[:, -1],
                        hist.mean(axis=1),
                        hist.std(axis=1),
                        np.median(hist, axis=1),
                        np.mean(hist < 0, axis=1),
                        hist[:, -96:].mean(axis=1),
                        np.mean(np.abs(np.diff(hist, axis=1)), axis=1),
                    ],
                    axis=1,
                )
            )
            ids = req.origins.assign(
                actual=market.y[batch],
                volatility=market.stats["volatility"][
                    batch - req.origins.effective_steps.to_numpy()
                ],
                wind=market.visible("wind_speed_ms", batch, pd.DatetimeIndex(req.origins.issue)),
            )
            metadata.append(ids)
        table = pd.concat(metadata, ignore_index=True)
        x = np.concatenate(vectors)
        z = np.concatenate(numeric)
        table["split"] = np.where(use_training, "development", "validation")
        table["representation"] = x.tolist()
        save_frame(ROOT / f"representations-{name}.parquet", table)
        train, val = use_training, ~use_training
        normalized = StandardScaler().fit(x[train]).transform(x)
        numerical = StandardScaler().fit(z[train]).transform(z)
        diagnostics = {}
        for response in ("auction", "volatility", "wind"):
            y = table[response].to_numpy()
            yt, yv = train & np.isfinite(y), val & np.isfinite(y)
            diagnostics[response] = {
                key: float(
                    r2_score(y[yv], Ridge(alpha=100).fit(features[yt], y[yt]).predict(features[yv]))
                )
                for key, features in [("embedding", normalized), ("numerical", numerical)]
            }
        projection = PCA(n_components=2).fit(normalized[train]).transform(normalized)
        pca_plot(projection[val], table.loc[val, "volatility"], name, "PCA")
        if name == "chronos3":
            from umap import UMAP

            reducer = UMAP(n_neighbors=15, random_state=42, n_jobs=1).fit(normalized[train])
            pca_plot(reducer.transform(normalized[val]), table.loc[val, "auction"], name, "UMAP")
        clusters = KMeans(n_clusters=4, n_init=10, random_state=42).fit(projection[train])
        labels = clusters.predict(projection[val])
        numeric_labels = (
            KMeans(n_clusters=4, n_init=10, random_state=42)
            .fit(numerical[train])
            .predict(numerical[val])
        )
        sim = cosine_similarity(normalized[val])
        fig, ax = plt.subplots(figsize=(6, 5))
        heat = ax.imshow(sim, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
        fig.colorbar(heat, ax=ax, label="Cosine similarity")
        ax.set(
            title=f"{name} validation embeddings",
            xlabel="Chronological origin",
            ylabel="Chronological origin",
        )
        save_fig(fig, f"similarity-{name}")
        pca_plot(projection[val], labels, name, "Cluster", label="Cluster ID")
        records.append(
            {
                "model": name,
                "rows": len(table),
                "development": int(train.sum()),
                "validation": int(val.sum()),
                "token_shape": token_shape,
                "normalization_shape": normalization_shape,
                "repeat_max_abs": repeat_max,
                "pca_cluster_silhouette": float(silhouette_score(projection[val], labels)),
                "numerical_cluster_adjusted_rand": float(
                    adjusted_rand_score(labels, numeric_labels)
                ),
                "heldout_r2": diagnostics,
            }
        )
        print(records[-1], flush=True)
        json_file(ROOT / "representations.json", {"models": records})


def pca_plot(projection, color, name, method, label="EUR/MWh") -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    points = ax.scatter(*projection.T, c=color, cmap="viridis", s=18, alpha=0.8)
    fig.colorbar(points, ax=ax, label=label)
    ax.set(title=f"{name} validation {method}", xlabel="Component 1", ylabel="Component 2")
    save_fig(fig, f"{method.lower()}-{name}")


def text_study(study: Study) -> None:
    from huggingface_hub import snapshot_download

    market = study.market
    pool = study.sample("validation", 60, "select")
    donor = market.visible(DA, pool - 7 * 96, pd.DatetimeIndex(market.origins(pool, 60).issue))
    valid = np.flatnonzero(np.isfinite(donor))
    pick = valid[np.linspace(0, len(valid) - 1, 24, dtype=int)]
    pos = pool[pick]
    request = market.request(pos, 60, 288, "direct", "F0", study.levels, "E12")
    encoder_path = snapshot_download(
        ENCODER,
        revision=ENCODER_REV,
        allow_patterns=["*.json", "*.txt", "*.safetensors"],
    )
    model = Chronos(study.cfg["models"]["chronos3"], study.device)
    rows = []
    started = perf_counter()
    for condition, data, translation in forecast_text_conditions(
        model, request, donor[pick], encoder_path
    ):
        if translation is not None:
            translation.save(ROOT / f"E12-{condition}.json")
        rows.append(
            request.origins.assign(
                condition=condition,
                actual=market.y[pos],
                placebo_anchor=donor[pick],
                point=data["0.5"].to_numpy(),
                **{f"q{q:g}": data[str(q)].to_numpy() for q in study.levels},
            )
        )
        print(f"E12 {condition} {len(data)} rows", flush=True)
    results = pd.concat(rows, ignore_index=True)
    save_frame(ROOT / "text-forecast.parquet", results)
    summary = (
        results.assign(ae=(results.point - results.actual).abs()).groupby("condition").ae.mean()
    )
    pivot = results.pivot(index="delivery", columns="condition", values="point")
    json_file(
        ROOT / "text.json",
        {
            "model": study.cfg["models"]["chronos3"],
            "encoder_revision": ENCODER_REV,
            "rows_per_condition": len(pos),
            "mae": summary.to_dict(),
            "mean_absolute_change_from_no_text": pivot.drop(columns="no_text")
            .subtract(pivot.no_text, axis=0)
            .abs()
            .mean()
            .to_dict(),
            "elapsed_seconds": perf_counter() - started,
        },
    )


def inspect_layers(study: Study) -> None:
    """Audit the visible tensors in a small real forecast with temporary forward hooks."""
    data = {}
    pos = study.sample("validation", 60, "select")[6:8]
    request = study.market.request(pos, 60, 288, "direct", "F2", study.levels, "layer-audit")
    for kind in ("chronos3", "chronos2"):
        model = Chronos(study.cfg["models"][kind], study.device)
        network = model.pipeline.model
        layers = {
            "native_head": network.output_patch_embedding,
            "patch_projection": network.input_patch_embedding,
            "first_encoder_block": network.encoder.block[0],
        }
        captured = {key: [] for key in layers}

        def capture(key, destination):
            def callback(module, inputs, output):
                tensor = getattr(output, "hidden_states", output)
                if isinstance(tensor, tuple):
                    tensor = tensor[0]
                destination.append(
                    {
                        "input_shape": list(inputs[0].shape),
                        "output_shape": list(tensor.shape),
                        "finite": bool(torch.isfinite(tensor).all()),
                    }
                )

            return callback

        handles = [
            module.register_forward_hook(capture(key, captured[key]))
            for key, module in layers.items()
        ]
        try:
            forecast = model.predict(request)
        finally:
            for handle in handles:
                handle.remove()
        embeddings, _ = model.representations(request)
        joint = np.stack([request.history, request.past[DA]], axis=1).astype(np.float32)
        with torch.inference_mode():
            joint_quantiles, _ = model.pipeline.predict_quantiles(
                joint,
                prediction_length=4,
                quantile_levels=[0.1, 0.5, 0.9],
                cross_learning=False,
            )
        attention = None
        if kind == "chronos2":
            with torch.inference_mode():
                context = torch.tensor(
                    request.history[:1], dtype=torch.float32, device=model.device
                )
                result = network(context=context, num_output_patches=1, output_attentions=True)
                attention = {
                    "time": list(result.enc_time_self_attn_weights[0].shape),
                    "group": list(result.enc_group_self_attn_weights[0].shape),
                }
        data[kind] = {
            "checkpoint": study.cfg["models"][kind],
            "forecast_shape": list(forecast.quantiles.shape),
            "multivariate_embed_shape": list(embeddings.shape),
            "joint_target_quantile_shapes": [list(q.shape) for q in joint_quantiles],
            "forecast_issue_times": request.origins.issue.astype(str).tolist(),
            "trainable_parameters": sum(p.numel() for p in network.parameters() if p.requires_grad),
            "named_submodule_hooks": captured,
            "first_layer_attention_shapes": attention,
        }
    json_file(ROOT / "layer-audit.json", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic", choices=("embeddings", "text", "layers"))
    args = parser.parse_args()
    {"embeddings": embeddings, "text": text_study, "layers": inspect_layers}[args.diagnostic](
        Study("auto")
    )
