"""Small monotone external heads for frozen time-series representations."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from energy_tsfm_r.evaluation.phase2 import Q

PRICE_SCALE = 50.0
MEDIAN = Q.index(0.5)


class EnergyHead(nn.Module):
    """Encode an optional market block and predict ordered price or spread quantiles."""

    def __init__(
        self, latent_dim: int, feature_dim: int, width: int, dropout: float, residual: bool = False
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.residual = residual
        encoded = min(32, feature_dim) if width and feature_dim > 4 else feature_dim
        self.market_encoder = (
            nn.Sequential(nn.Linear(feature_dim, encoded), nn.LayerNorm(encoded), nn.GELU())
            if encoded < feature_dim
            else nn.Identity()
        )
        total = latent_dim + encoded
        if width:
            self.input = nn.Sequential(nn.LayerNorm(total), nn.Linear(total, width), nn.GELU())
            self.block = nn.Sequential(
                nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout)
            )
        else:
            self.input = nn.Identity()
            self.block = None
        self.out = nn.Linear(width or total, len(Q))
        nn.init.normal_(self.out.weight, std=0.005)
        nn.init.zeros_(self.out.bias)
        if not residual:
            with torch.no_grad():
                self.out.bias[:MEDIAN].fill_(-1.5)
                self.out.bias[MEDIAN + 1 :].fill_(-1.5)

    def feature_encoding(self, x: torch.Tensor) -> torch.Tensor:
        return self.market_encoder(x[:, self.latent_dim :])

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        h = self.input(torch.cat((x[:, : self.latent_dim], self.feature_encoding(x)), dim=1))
        if self.block is not None:
            h = h + self.block(h)
        raw = self.out(h).float()
        center = raw[:, MEDIAN : MEDIAN + 1]
        if self.residual:
            center = center + prior[:, MEDIAN : MEDIAN + 1]
            gaps = torch.diff(prior, dim=1).clamp_min(1e-4)
            modifiers = torch.cat((raw[:, :MEDIAN], raw[:, MEDIAN + 1 :]), dim=1)
            gaps = gaps * modifiers.clamp(-4, 4).exp()
        else:
            gaps = F.softplus(torch.cat((raw[:, :MEDIAN], raw[:, MEDIAN + 1 :]), dim=1))
        lower = center - gaps[:, :MEDIAN].flip((1,)).cumsum(dim=1).flip((1,))
        upper = center + gaps[:, MEDIAN:].cumsum(dim=1)
        return torch.cat((lower, center, upper), dim=1)


def forecast_loss(prediction, target, weights, objective: str, levels: torch.Tensor):
    error = target - prediction[:, MEDIAN]
    residual = target[:, None] - prediction
    pinball = torch.maximum(levels * residual, (levels - 1) * residual).mean(dim=1)
    if objective == "tail":
        return (weights * pinball).sum() / weights.sum()
    if objective == "bias":
        return pinball.mean() + 0.1 * error.mean().square()
    if objective == "pinball":
        return pinball.mean()
    point = {
        "mae": lambda: error.abs().mean(),
        "huber": lambda: F.huber_loss(prediction[:, MEDIAN], target, delta=0.5),
        "mse": lambda: error.square().mean(),
    }[objective]()
    return 0.5 * (point + pinball.mean())


def fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    finite = np.isfinite(x)
    n = finite.sum(axis=0).clip(min=1)
    safe = np.where(finite, x, 0)
    mean = safe.sum(axis=0, dtype=np.float64) / n
    spread = np.sqrt(np.where(finite, (x - mean) ** 2, 0).sum(axis=0) / n)
    spread = np.where(spread > 1e-5, spread, 1)
    return mean.astype(np.float32), spread.astype(np.float32)


def transform(x: np.ndarray, mean: np.ndarray, spread: np.ndarray, latent_dim: int) -> np.ndarray:
    missing = ~np.isfinite(x)
    scaled = np.where(missing, 0, (x - mean) / spread).clip(-12, 12)
    return np.concatenate((scaled, missing[:, latent_dim:]), axis=1, dtype=np.float32)


def load_head(path, device="cpu"):
    """Load a portable, adapter-only package and its fitted feature statistics."""
    bundle = torch.load(path, map_location=device, weights_only=True)
    model = EnergyHead(**bundle["architecture"]).to(device)
    model.load_state_dict(bundle["weights"])
    return model.eval(), bundle
