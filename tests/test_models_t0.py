"""``T0Adapter``: its load-time config guard and the NaN-row fallbacks on the predict and capture paths."""

import unittest

import torch

from zeitgeist.models import (
    T0Adapter,
)


class TestT0Config(unittest.TestCase):
    def test_t0_alpha_is_refused_at_load(self) -> None:
        """t0-alpha shares T0Adapter's HF-id prefix but not its architecture or quantile levels."""
        adapter = T0Adapter.__new__(T0Adapter)
        adapter.model = _StubT0AlphaConfigHolder()
        adapter.model_id = "theforecastingcompany/t0-alpha"
        with self.assertRaises(RuntimeError) as caught:
            adapter._check_config()
        self.assertIn("t0-beta", str(caught.exception))


class TestT0PredictQuantilesNanFallback(unittest.TestCase):
    """One numerically-degenerate row must not lose the rest of the batch.

    See the ``t0.py`` module docstring's "extreme-magnitude series" entry: a real GIFT-Eval
    series with observed values around 1e20 overflows float32 inside ``t0.scaler``'s Welford
    variance computation, producing a NaN that fails ``LocScale.__post_init__`` for the *whole*
    batch ``t0.model.T0Forecaster.predict`` was given, not just that one row. No real weights or
    GPU needed: ``self.model`` is a stub whose ``predict`` raises that same message for any
    multi-row call and for one designated single-row call, and returns a value tagged by its own
    input otherwise, so the fallback's row-by-row behavior is directly observable.
    """

    def test_the_bad_row_alone_comes_back_nan_the_rest_forecast_normally(self) -> None:
        adapter = T0Adapter.__new__(T0Adapter)
        adapter.device = torch.device("cpu")
        stub = _StubT0PredictModel(bad_rows={2})
        adapter.model = stub

        context = torch.stack([torch.full((8,), float(i)) for i in range(4)])
        quantiles, median = adapter.predict_quantiles(context, prediction_length=3, quantile_levels=(0.1, 0.5, 0.9))

        self.assertEqual(tuple(quantiles.shape), (4, 3, 3))
        self.assertEqual(tuple(median.shape), (4, 3))
        for row in (0, 1, 3):
            self.assertTrue(torch.all(quantiles[row] == row).item())
            self.assertTrue(torch.all(median[row] == row).item())
        self.assertTrue(torch.isnan(quantiles[2]).all().item())
        self.assertTrue(torch.isnan(median[2]).all().item())
        # One batched call (fails on the poisoned batch), then one per-series call per row --
        # the fast path is not bypassed for every batch, only retried once it actually fails.
        self.assertEqual(stub.calls, [4, 1, 1, 1, 1])

    def test_an_unrelated_valueerror_is_not_mistaken_for_the_scaler_nan_bug(self) -> None:
        """A real argument-validation error from ``predict`` must keep propagating, not fall back."""
        adapter = T0Adapter.__new__(T0Adapter)
        adapter.device = torch.device("cpu")

        class _StubRaisesUnrelatedError:
            def predict(self, context: torch.Tensor, horizon: int, quantile_levels: list[float]) -> None:
                raise ValueError("horizon must be between 1 and the input width")

        adapter.model = _StubRaisesUnrelatedError()
        with self.assertRaises(ValueError) as caught:
            adapter.predict_quantiles(torch.zeros(2, 8), prediction_length=3)
        self.assertIn("horizon must be between", str(caught.exception))

    def test_a_clean_batch_never_touches_the_fallback_path(self) -> None:
        """The common case: the fast batched call succeeds and no per-series retry ever runs."""
        adapter = T0Adapter.__new__(T0Adapter)
        adapter.device = torch.device("cpu")
        stub = _StubT0PredictModel(bad_rows=set())
        adapter.model = stub

        context = torch.stack([torch.full((8,), float(i)) for i in range(3)])
        quantiles, _median = adapter.predict_quantiles(context, prediction_length=2, quantile_levels=(0.5,))

        self.assertEqual(tuple(quantiles.shape), (3, 2, 1))
        self.assertFalse(torch.isnan(quantiles).any().item())
        self.assertEqual(stub.calls, [3])


class TestT0CaptureNanFallback(unittest.TestCase):
    """The same batch-poisoning bug, on the *capture* path -- which bypasses ``predict`` (see
    the ``t0.py`` module docstring's "Capture bypasses predict" entry) and so needs its own
    fallback, independent of :class:`TestT0PredictQuantilesNanFallback`. Confirmed live: a first
    fix that only guarded ``predict_quantiles`` still crashed one line later, at
    ``adapter.encode(context)``, on the identical poisoned batch.

    ``adapter._prepared_inputs`` is monkeypatched to the identity (bypassing real
    ``t0.data``/``t0.scaler`` machinery -- exercising that against real GIFT-Eval data and real
    weights is what confirmed the root cause in the first place, and needs no repeating in a
    no-GPU unit test), and ``adapter.model`` is a real (tiny) ``nn.Module`` -- one real
    ``nn.Identity`` "layer" wrapped in the same all-or-nothing NaN behavior t0's own scaler has
    for real -- so :class:`zeitgeist.saes.capture.ActivationCapture`'s *real* forward hook fires,
    exactly as it does against the real model.
    """

    def test_the_bad_row_alone_comes_back_nan_the_rest_capture_normally(self) -> None:
        from zeitgeist.saes.capture import ActivationCapture

        adapter = T0Adapter.__new__(T0Adapter)
        adapter.device = torch.device("cpu")
        adapter.last_token_valid_mask = None
        stub_model = _StubT0CaptureModel(bad_rows={2})
        adapter.model = stub_model
        adapter._prepared_inputs = lambda context: context  # bypass real t0.data/scaler machinery

        # One 32-sample (= T0Adapter.patch_size) row per series so each maps to exactly one
        # token, and every value is finite -- like the real bug, the poisoned row is finite,
        # just numerically degenerate; nothing about its shape marks it invalid up front.
        context = torch.stack([torch.full((32,), float(i)) for i in range(4)])

        with ActivationCapture(adapter, keys={"block_0"}, stop_early=True, drop_special_tokens=False) as capture:
            adapter.encode(context)

        captured = torch.cat(capture.captures["block_0"], dim=0)
        self.assertEqual(tuple(captured.shape), (4, 1, 1))
        for row in (0, 1, 3):
            self.assertTrue(torch.all(captured[row] == row).item())
        self.assertTrue(torch.isnan(captured[2]).all().item())
        # One batched call (fails on the poisoned batch), then one per-series call per row --
        # two for row 2, since its own real attempt also fails before the all-NaN substitute
        # retry succeeds -- matching predict_quantiles' own fallback shape plus that one extra.
        self.assertEqual(stub_model.calls, [4, 1, 1, 1, 1, 1])

    def test_a_clean_batch_never_touches_the_fallback_path(self) -> None:
        from zeitgeist.saes.capture import ActivationCapture

        adapter = T0Adapter.__new__(T0Adapter)
        adapter.device = torch.device("cpu")
        adapter.last_token_valid_mask = None
        stub_model = _StubT0CaptureModel(bad_rows=set())
        adapter.model = stub_model
        adapter._prepared_inputs = lambda context: context

        context = torch.stack([torch.full((32,), float(i)) for i in range(3)])
        with ActivationCapture(adapter, keys={"block_0"}, stop_early=True, drop_special_tokens=False) as capture:
            adapter.encode(context)

        captured = torch.cat(capture.captures["block_0"], dim=0)
        self.assertEqual(tuple(captured.shape), (3, 1, 1))
        self.assertFalse(torch.isnan(captured).any().item())
        self.assertEqual(stub_model.calls, [3])


class _StubT0AlphaConfigHolder:
    """t0-alpha's published config: smaller, and only 5 native quantile levels."""

    class config:
        embed_dim = 512
        num_layers = 24
        patch_size = 32
        quantile_levels = (0.1, 0.25, 0.5, 0.75, 0.9)


class _StubT0PredictModel:
    """Fakes ``t0.model.T0Forecaster.predict``'s all-or-nothing NaN behavior.

    Every row of ``context`` here is ``torch.full((width,), float(row_index))``, so a row's own
    identity is recoverable from its first sample -- a real batch obviously isn't laid out this
    way, but :meth:`T0Adapter.predict_quantiles` never looks past forwarding ``context`` and
    reading ``forecast.quantiles``/``.median`` back, so a stub only needs to honor that contract.
    A multi-row call raises the real ``t0.scaler`` NaN message if *any* row it was given is in
    ``bad_rows`` (matching how one poisoned row fails the whole shared computation for real); a
    single-row call raises only for that one row.
    """

    NAN_ERROR = "Loc and scale must not contain NaN values"

    def __init__(self, bad_rows: set[int]) -> None:
        self.bad_rows = bad_rows
        self.calls: list[int] = []  # batch size of every predict() call, in call order

    def predict(self, context: torch.Tensor, horizon: int, quantile_levels: list[float]):
        self.calls.append(context.shape[0])
        row_values = [int(context[i, 0].item()) for i in range(context.shape[0])]
        if any(value in self.bad_rows for value in row_values):
            raise ValueError(self.NAN_ERROR)
        quantiles = torch.stack([torch.full((horizon, len(quantile_levels)), float(value)) for value in row_values])
        median = torch.stack([torch.full((horizon,), float(value)) for value in row_values])
        return _StubT0Forecast(quantiles, median)


class _StubT0Forecast:
    def __init__(self, quantiles: torch.Tensor, median: torch.Tensor) -> None:
        self.quantiles = quantiles
        self.median = median


class _StubT0CaptureModel(torch.nn.Module):
    """Fakes ``t0.model.T0Forecaster``'s forward as far as the capture-path fallback needs:
    the same all-or-nothing NaN behavior a poisoned batch has for real, routed through one
    genuine ``nn.Module`` "layer" so :class:`zeitgeist.saes.capture.ActivationCapture`'s real forward
    hook fires.

    Every row of the (already patch-aligned, one token wide) input here is
    ``torch.full((32,), float(row_index))``, so a row's own identity is recoverable from its
    first sample (same trick as :class:`_StubT0PredictModel`). The one hidden token this stub
    "captures" is literally that per-row value, so a test can assert on it directly; the
    fallback's own all-NaN substitute row for a still-bad series is naturally NaN here too
    (``float("nan")`` propagates through unchanged), so :class:`~zeitgeist.saes.capture.ActivationCapture`'s
    own mask-driven blanking is what the test is actually exercising, not this stub's tagging.
    """

    NAN_ERROR = "Loc and scale must not contain NaN values"

    def __init__(self, bad_rows: set[int]) -> None:
        super().__init__()
        self.transformer = torch.nn.Module()
        self.transformer.layers = torch.nn.ModuleList([torch.nn.Identity()])
        self._amp_dtype = None
        self.bad_rows = bad_rows
        self.calls: list[int] = []  # batch size of every forward call, in call order

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        self.calls.append(context.shape[0])
        for i in range(context.shape[0]):
            value = context[i, 0].item()
            if value == value and int(value) in self.bad_rows:  # value == value excludes NaN
                raise ValueError(self.NAN_ERROR)
        hidden = context[:, :1].unsqueeze(-1)  # (batch, 1 token, 1 feature)
        return self.transformer.layers[0](hidden)
