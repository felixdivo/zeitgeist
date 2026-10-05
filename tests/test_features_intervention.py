"""``zeitgeist.features.intervention.SAEFeatureInterventionHook``: the feature-clamping hook.

It subclasses the shared reconstruction hook (``zeitgeist.saes.capture.SAEReconstructionHook``), so its
test drives both over the stub SAE and NaN-carrying hidden state defined in ``test_saes_capture.py``.
"""

import torch
from conftest import FakeAdapter
from test_saes_capture import TOKENS, _hidden_with_nan_row, _run, _StubSAE

from zeitgeist.features.intervention import SAEFeatureInterventionHook
from zeitgeist.saes.capture import SAEReconstructionHook


def test_intervention_clamps_only_the_latest_context_patch():
    """The subclass must differ from the base hook on exactly one token per series."""
    sae = _StubSAE()
    n_special, feature, value = 2, 3, 9.0
    hidden = _hidden_with_nan_row()

    base = _run(SAEReconstructionHook(FakeAdapter(), "encoder_block_0", sae, n_special=n_special), hidden)
    clamped = _run(
        SAEFeatureInterventionHook(FakeAdapter(), "encoder_block_0", sae, feature, value, n_special=n_special),
        hidden,
    )

    # Compare finite positions only: isclose(nan, nan) is False, so the passed-through NaN
    # row would otherwise register as a difference.
    both_finite = torch.isfinite(base) & torch.isfinite(clamped)
    differs = (~torch.isclose(base, clamped) & both_finite).any(dim=-1)  # (BATCH, TOKENS)
    # Exactly one changed token per series, and it is the last reconstructed (non-special) one.
    assert differs.sum(dim=1).tolist() == [1, 1, 1]
    assert differs[:, TOKENS - n_special - 1].all()
    # Structural tokens stay untouched even under intervention.
    torch.testing.assert_close(clamped[:, TOKENS - n_special :, :], hidden[:, TOKENS - n_special :, :])


def test_plot_comparison_closes_both_figures(tmp_path, monkeypatch):
    """Both PDFs are written and neither figure is left open behind them."""
    import matplotlib.pyplot as plt

    from zeitgeist.features import intervention

    monkeypatch.setattr(intervention, "plot_quantile_forecasts", lambda *_a, **_k: (plt.figure(), None))
    cfg = type("Cfg", (), {"output_path": tmp_path})()
    before = set(plt.get_fignums())
    intervention.plot_comparison(cfg, [], [], [0], [])
    assert set(plt.get_fignums()) == before
    assert sorted(p.name for p in tmp_path.glob("*.pdf")) == [
        "baseline_top_crps_change_forecasts.pdf",
        "intervention_top_crps_change_forecasts.pdf",
    ]
