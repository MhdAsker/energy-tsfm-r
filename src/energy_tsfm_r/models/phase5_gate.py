"""Compact masked gates fitted only from chronological component replays."""

import numpy as np
import torch
from torch import nn

from energy_tsfm_r.evaluation.phase2 import Q


class Gate(nn.Module):
    def __init__(self, features, branches, hidden=0):
        super().__init__()
        self.net = (
            nn.Sequential(nn.Linear(features, hidden), nn.Tanh(), nn.Linear(hidden, branches))
            if hidden
            else nn.Linear(features, branches)
        )

    def forward(self, x, mask):
        scores = self.net(x)
        return torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=-1)


def training_rows(frame, *, cutoff):
    eligible = ((frame.issue < cutoff) & (frame.target_release < cutoff)).to_numpy()
    if "forecast_fit_cutoff" in frame and "xgb_fit_cutoff" in frame:
        for field in ("forecast_fit_cutoff", "xgb_fit_cutoff"):
            if not (frame.loc[eligible, field] <= frame.loc[eligible, "issue"]).all():
                raise ValueError(f"{field} violates chronological stacking")
    return eligible


class FittedGate:
    def __init__(self, model, center, scale):
        self.model, self.center, self.scale = model, center, scale

    def input(self, matrix):
        z = np.nan_to_num((matrix - self.center) / self.scale)
        return torch.tensor(z.clip(-7, 7), dtype=torch.float32)

    @torch.no_grad()
    def weights(self, features, mask):
        if not mask.any(axis=-1).all():
            raise ValueError("all branches unavailable")
        return self.model(self.input(features), torch.tensor(mask)).numpy()

    def package(self):
        return {
            "center": self.center,
            "scale": self.scale,
            "state_dict": self.model.state_dict(),
            "parameters": sum(p.numel() for p in self.model.parameters()),
        }


def fit_gate(matrix, forecasts, available, distributions, target, *, settings, cfg):
    if not available.any(axis=-1).all() or len(matrix) < 20:
        raise ValueError("invalid gate training partition")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(1)
    supported = np.isfinite(matrix).any(axis=0)
    center, scale = np.zeros(matrix.shape[1]), np.ones(matrix.shape[1])
    center[supported] = np.nanmedian(matrix[:, supported], axis=0)
    scale[supported] = np.maximum(1e-4, np.nanstd(matrix[:, supported], axis=0))
    model = Gate(matrix.shape[1], forecasts.shape[1], settings["hidden"])
    gate = FittedGate(model, center, scale)
    features = gate.input(matrix)
    in_mask = torch.tensor(available)
    f = torch.tensor(np.nan_to_num(forecasts), dtype=torch.float32)
    y = torch.tensor(target, dtype=torch.float32)
    q = torch.tensor(np.nan_to_num(distributions), dtype=torch.float32)
    levels = torch.tensor(Q, dtype=torch.float32)
    optim = torch.optim.AdamW(model.parameters(), lr=cfg["gate_lr"], weight_decay=cfg["gate_l2"])
    for _ in range(cfg["epochs"]):
        w = model(features, in_mask)
        point = (f * w).sum(dim=-1)
        loss = (point - y).abs().mean()
        if settings["loss"] == "huber":
            loss = nn.functional.huber_loss(point, y, delta=16)
        elif settings["loss"] in ("quantile", "wis"):
            residual = y[:, None] - (w[..., None] * q).sum(dim=1)
            qs = torch.maximum(levels * residual, (levels - 1) * residual).mean()
            loss = qs if settings["loss"] == "quantile" else loss * 0.25 + 2 * qs * 0.75
        if settings["smooth"]:
            loss = loss + settings["smooth"] * (w[1:] - w[:-1]).abs().sum(dim=-1).mean()
        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 8)
        optim.step()
    model.eval()
    return gate
