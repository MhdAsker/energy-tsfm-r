"""Chronological head fitting with resumable optimizer and scheduler state."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from energy_tsfm_r.data.features.adaptation import regime_parameters, regime_values
from energy_tsfm_r.data.features.forecasting import WEATHER
from energy_tsfm_r.evaluation.phase2 import Q
from energy_tsfm_r.models.adaptation import (
    PRICE_SCALE,
    EnergyHead,
    fit_scaler,
    forecast_loss,
    load_head,
    transform,
)

HISTORY = ("delayed", "daily", "weekly", "lag_2d", "lag_7d", "lag_14d", "volatility", "change")
CALENDAR = ("hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "holiday")
AUCTION = (
    "auction",
    "spread_volatility",
    "auction_delta_-4",
    "auction_delta_-1",
    "auction_delta_1",
    "auction_delta_4",
    "auction_path_-8",
    "auction_path_8",
    "auction_path_16",
    "spread_lag_2d",
    "spread_lag_7d",
    "spread_lag_14d",
)
WIND = ("wind_speed_ms", "wind_speed_ms_ramp")
SUN = ("shortwave_radiation_wm2", "shortwave_radiation_wm2_ramp")
WEATHER_FEATURES = (*WEATHER, WIND[1], SUN[1])
ALL_FEATURES = (*HISTORY, *CALENDAR, *AUCTION, *WEATHER_FEATURES)


def spec(
    *,
    source="latent",
    columns=ALL_FEATURES,
    width=64,
    objective="pinball",
    form="spread",
    residual=False,
) -> dict:
    return {
        "source": source,
        "columns": ["effective_steps", *columns],
        "width": width,
        "objective": objective,
        "form": form,
        "residual": residual,
    }


def design(rows, arrays, recipe, regime):
    features = rows.assign(**regime_values(rows, regime))
    cols = list(recipe["columns"])
    matrix = features[cols].to_numpy(dtype=np.float32)
    if recipe["source"] == "nothing":
        dim = 0
    else:
        latent = arrays[recipe["source"]]
        dim = latent.shape[1]
        matrix = np.concatenate((latent, matrix), axis=1)
    return matrix, dim


def selected_arrays(arrays, selector):
    return {name: x[selector] for name, x in arrays.items()}


def save_package(path, obj):
    temporary = path.with_suffix(".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def fit(
    folder: Path,
    train: pd.DataFrame,
    arrays: dict,
    recipe: dict,
    cfg: dict,
    metadata: dict,
    *,
    device: str,
    lr: float,
    valid=None,
    epochs: int | None = None,
):
    cutoff = pd.Timestamp(metadata["cutoff"])
    if train.empty or not ((train.target_release < cutoff) & (train.issue < cutoff)).all():
        raise ValueError("adapter training requires matured labels before its fit cutoff")
    folder.mkdir(parents=True, exist_ok=True)
    identifier = {**metadata, "recipe": recipe, "lr": lr, "epochs": epochs, "n": len(train)}
    package = folder / "head.pt"
    if package.exists():
        _, cached = load_head(package, device)
        if cached["identity"] != identifier:
            raise ValueError(f"{folder} checkpoint configuration changed")
        return cached

    seed = cfg["seed"]
    torch.manual_seed(seed)
    regime = regime_parameters(train)
    x, dim = design(train, arrays, recipe, regime)
    mean, std = fit_scaler(x)
    x = transform(x, mean, std, dim)
    spread = recipe["form"] == "spread"
    target = train.actual.to_numpy() - (train.auction.to_numpy() if spread else 0)
    lo, hi = train.actual.quantile([0.01, 0.99])
    weights = np.where((train.actual < lo) | (train.actual > hi), 3, 1)
    prior = arrays["prior"] / PRICE_SCALE
    tensors = [
        torch.as_tensor(z, dtype=torch.float32, device=device)
        for z in (x, target / PRICE_SCALE, prior, weights)
    ]
    del x
    if valid is not None:
        val_rows, val_arrays = valid
        x_val, _ = design(val_rows, val_arrays, recipe, regime)
        x_val = torch.from_numpy(transform(x_val, mean, std, dim)).to(device)
        y_val = val_rows.actual.to_numpy()
        add = val_rows.auction.to_numpy() if spread else 0
        prior_val = torch.as_tensor(val_arrays["prior"] / PRICE_SCALE, device=device)
    architecture = {
        "latent_dim": dim,
        "feature_dim": tensors[0].shape[1] - dim,
        "width": recipe["width"],
        "dropout": cfg["dropout"],
        "residual": recipe["residual"],
    }
    head = EnergyHead(**architecture).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=cfg["weight_decay"])
    count_epochs = epochs if epochs is not None else cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, count_epochs, lr * 0.1)
    levels = torch.tensor(Q, device=device)
    loader_set = TensorDataset(torch.arange(len(train)))
    last = folder / "resume.pt"
    best_loss, best_epoch, start_epoch = float("inf"), 0, 0
    best = None
    logs = []
    elapsed_before = 0.0
    max_gradient = 0.0
    if last.exists():
        state = torch.load(last, map_location=device, weights_only=True)
        if state["identity"] != identifier:
            raise ValueError("resume metadata differs")
        head.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, best_epoch = state["epoch"], state["best_epoch"]
        best, best_loss, logs = state["best"], state["best_loss"], state["history"]
        elapsed_before = state["fit_seconds"]
        max_gradient = state.get("max_grad_norm", 0.0)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    amp = device == "cuda" and torch.cuda.is_bf16_supported()
    for epoch in range(start_epoch, count_epochs):
        torch.manual_seed(seed + epoch)
        rng = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(loader_set, batch_size=cfg["batch_size"], shuffle=True, generator=rng)
        head.train()
        total_loss = torch.tensor(0.0, device=device)
        for (indices,) in loader:
            x_batch, y, p, w = [t[indices.to(device)] for t in tensors]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=amp):
                pred = head(x_batch, p)
                loss = forecast_loss(pred, y, w, recipe["objective"], levels)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                head.parameters(), 1.0, error_if_nonfinite=True
            )
            max_gradient = max(max_gradient, float(gradient))
            optimizer.step()
            total_loss += loss.detach() * len(indices)
        scheduler.step()
        row = {
            "epoch": epoch + 1,
            "loss": float(total_loss / len(train)),
            "lr": float(scheduler.get_last_lr()[0]),
        }
        if valid is not None:
            head.eval()
            with torch.inference_mode():
                pred = torch.cat(
                    [
                        head(b, p)
                        for b, p in zip(x_val.split(2048), prior_val.split(2048), strict=True)
                    ]
                ).cpu().numpy() * PRICE_SCALE + np.asarray(add).reshape(-1, 1)
            error = y_val[:, None] - pred
            row["validation_mae"] = float(np.abs(error[:, 3]).mean())
            row["validation_wis"] = float(
                2 * np.maximum(error * Q, error * (np.asarray(Q) - 1)).mean()
            )
            if row["validation_mae"] < best_loss - 0.001:
                best_loss, best_epoch = row["validation_mae"], epoch + 1
                best = {k: v.detach().clone().cpu() for k, v in head.state_dict().items()}
        else:
            best_epoch = epoch + 1
            best = {k: v.detach().clone().cpu() for k, v in head.state_dict().items()}
        logs.append(row)
        save_package(
            last,
            {
                "identity": identifier,
                "epoch": epoch + 1,
                "history": logs,
                "best": best,
                "best_loss": best_loss,
                "best_epoch": best_epoch,
                "model": head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "fit_seconds": perf_counter() - start + elapsed_before,
                "max_grad_norm": max_gradient,
            },
        )
        if valid is not None and epoch + 1 - best_epoch >= cfg["patience"]:
            break
    bundle = {
        "identity": identifier,
        "architecture": architecture,
        "weights": best,
        "feature_mean": mean.tolist(),
        "feature_std": std.tolist(),
        "regime_parameters": regime,
        "best_epoch": best_epoch,
        "history": logs,
        "trainable": sum(p.numel() for p in head.parameters()),
        "max_grad_norm": max_gradient,
        "fit_seconds": perf_counter() - start + elapsed_before,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
    }
    save_package(package, bundle)
    metrics = {k: v for k, v in bundle.items() if k != "weights"}
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(
        f"{folder.name} n={len(train)} epoch={best_epoch} {bundle['fit_seconds']:.1f} s", flush=True
    )
    return bundle


def predict(package, rows, arrays, device="cpu", *, return_encoding=False):
    head, bundle = load_head(package, device)
    recipe = bundle["identity"]["recipe"]
    matrix, dim = design(rows, arrays, recipe, bundle["regime_parameters"])
    x = torch.from_numpy(
        transform(
            matrix,
            np.asarray(bundle["feature_mean"], np.float32),
            np.asarray(bundle["feature_std"], np.float32),
            dim,
        )
    ).to(device)
    prior = torch.as_tensor(arrays["prior"] / PRICE_SCALE, device=device)
    with torch.inference_mode():
        path = (
            torch.cat(
                [head(batch, p) for batch, p in zip(x.split(2048), prior.split(2048), strict=True)]
            )
            .cpu()
            .numpy()
            * PRICE_SCALE
        )
        features = head.feature_encoding(x).cpu().numpy() if return_encoding else None
    if recipe["form"] == "spread":
        path = path + rows.auction.to_numpy()[:, None]
    return path, features


def matched_waiting(data, arrays, mask):
    return data.loc[mask].reset_index(drop=True), selected_arrays(arrays, mask)
