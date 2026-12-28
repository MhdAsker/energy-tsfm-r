import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from energy_tsfm_r.data.features.adaptation import (  # noqa: E402
    AdaptationMarket,
    cache_key,
    regime_parameters,
    regime_values,
    training_mask,
)
from energy_tsfm_r.data.features.forecasting import DA, WEATHER, Market  # noqa: E402
from energy_tsfm_r.data.sources.netztransparenz import conservative_availability  # noqa: E402
from energy_tsfm_r.evaluation.phase2 import Q  # noqa: E402
from energy_tsfm_r.models.adaptation import EnergyHead, forecast_loss, load_head  # noqa: E402


@pytest.fixture
def panel():
    time = pd.Series(pd.date_range("2024-12-10", periods=35 * 96, freq="15min", tz="UTC"))
    availability = time - pd.Timedelta(hours=3)
    frame = pd.DataFrame(
        {
            "delivery_start": time,
            "target_observed_at": conservative_availability(time),
            "actual_price": 30 + 40 * np.sin(np.arange(len(time)) / 30),
            DA: 30.0,
            f"{DA}_available_at": availability,
            "weather_available_at": availability,
        }
    )
    for field in WEATHER:
        frame[field] = 4.0
        frame[f"{field}_available_at"] = availability
    return frame


def test_frozen_encoder_head_gradients_and_round_trip(tmp_path):
    torch.manual_seed(4)
    frozen = torch.nn.Linear(8, 12).eval().requires_grad_(False)
    anchor = {k: v.detach().clone() for k, v in frozen.state_dict().items()}
    arch = dict(latent_dim=12, feature_dim=4, width=8, dropout=0.1, residual=False)
    head = EnergyHead(**arch)
    x = torch.cat((frozen(torch.ones(7, 8)), torch.ones(7, 4)), dim=1)
    prior = torch.zeros(7, 7)
    opt = torch.optim.AdamW(head.parameters())
    prediction = head(x, prior)
    forecast_loss(prediction, torch.ones(7), torch.ones(7), "pinball", torch.tensor(Q)).backward()
    assert frozen.weight.grad is None
    assert head.out.weight.grad.abs().max().item() > 0
    opt.step()
    assert all(torch.equal(v, frozen.state_dict()[k]) for k, v in anchor.items())
    package = tmp_path / "weights.pt"
    torch.save({"architecture": arch, "weights": head.state_dict()}, package)
    restored, _ = load_head(package)
    torch.testing.assert_close(restored(x, prior), head.eval()(x, prior), rtol=0, atol=0)


@pytest.mark.parametrize("residual", [True, False])
def test_seven_quantiles_are_ordered(residual):
    head = EnergyHead(12, 4, 8, 0, residual=residual)
    q = head(torch.randn(16, 16), torch.randn(16, 7).sort(dim=1).values)
    assert q.shape == (16, 7)
    assert torch.isfinite(q).all() and (q.diff(dim=1) >= 0).all()


def test_release_windows_and_regimes_survive_future_price_perturbation(panel):
    idx = np.array([2027, 2047, 2085])
    m = AdaptationMarket(Market(panel.copy(), "test"), 288, 60)
    before = m.table(idx)
    cut = before.issue.max()
    panel.loc[panel.target_observed_at > cut, "actual_price"] += 50000
    panel.at[idx[-1], "wind_speed_ms"] = 900
    panel.at[idx[-1], "wind_speed_ms_available_at"] = panel.delivery_start.iloc[idx[-1]]
    n = AdaptationMarket(Market(panel, "test"), 288, 60)
    after = n.table(idx)
    assert (after.last_release <= after.issue).all()
    assert (after.auction_release <= after.issue).all()
    assert (after.delivery - after.issue == pd.Timedelta(hours=1)).all()
    assert (after.target_release > after.issue).all()
    assert (after.effective_steps > 96).all()
    assert np.isnan(after.wind_speed_ms.iat[-1])
    fit = regime_parameters(before)
    np.testing.assert_array_equal(
        m.history(before.end_index.to_numpy(), spread=False),
        n.history(after.end_index.to_numpy(), spread=False),
    )
    for col in ("spread_volatility", "volatility_score", "negative_price_risk"):
        first = before.assign(**regime_values(before, fit))[col]
        second = after.assign(**regime_values(after, fit))[col]
        pd.testing.assert_series_equal(first, second)


def test_fit_boundary_and_cache_invalidation():
    cut = pd.Timestamp("2025-01-15T00:00Z")
    frame = pd.DataFrame(
        {
            "issue": [cut - pd.Timedelta(days=20), cut - pd.Timedelta(days=20), cut],
            "delivery": [cut - pd.Timedelta(days=19)] * 3,
            "target_release": [
                cut - pd.Timedelta(seconds=1),
                cut,
                cut - pd.Timedelta(seconds=1),
            ],
        }
    )
    assert training_mask(frame, cut, pd.Timedelta(days=14)).tolist() == [True, False, False]
    original = {"revision": "abc", "context": 288, "manifest": "data", "features": "v1"}
    assert cache_key(original) == cache_key(dict(reversed(list(original.items()))))
    for field in original:
        assert cache_key(original) != cache_key({**original, field: "changed"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable in this PyTorch build")
def test_adapter_cuda_matches_cpu_fp32():
    model = EnergyHead(4, 4, 16, 0.0).eval()
    x, p = torch.randn(3, 8), torch.zeros(3, 7)
    expected = model(x, p)
    out = model.to("cuda")(x.to("cuda"), p.to("cuda")).cpu()
    torch.testing.assert_close(expected, out, atol=1e-5, rtol=1e-5)
