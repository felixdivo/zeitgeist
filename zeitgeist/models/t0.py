"""t0-beta (``theforecastingcompany/t0-beta``) -- a patched transformer with time/group attention.

Gotchas:

- **Capture bypasses ``predict``.** ``T0Forecaster.predict`` is ``@torch.inference_mode()``,
  which would block input-max's gradients. ``forward`` itself does not scale its input -- that
  scaling happens once, inside ``RolloutManager.predict_step``, before it calls the
  differentiable ``forward``. :meth:`_prepared_inputs` reproduces that one step (``Patcher.pad``
  to align the context to a patch boundary, then ``CausalScaler.scale_input``) and calls
  ``model.forward`` directly, so a capture runs exactly the transformer call a real forecast's
  context pass would.
- **Capture appends one withheld forecast patch rather than none, as a matter of convention, not
  numerical necessity.** ``TimeAwareRotaryEmbedding`` (xpos) centers its scale term on
  ``t.max() // 2``, which shifts with the appended horizon's length, but that center exactly
  cancels between a query's ``scale`` and a key's ``scale**-1`` in every attention logit -- xpos
  is a relative encoding. An initial empirical check (bit-for-bit equality) found context tokens
  differing between horizons and was read as a real dependency; a closer check (absolute
  magnitude, and float64) showed that difference is floating-point rounding, not a real effect:
  measured absolute differences of ~1e-5 (fp32) to ~1e-14 (float64) against activations two to
  four orders of magnitude larger, several orders below float16 storage precision. Capture still
  appends :attr:`CAPTURE_HORIZON` (one patch, the shortest a real
  forecast ever uses) so a captured pass looks like a real inference call, matching the
  convention :mod:`zeitgeist.models.toto2` uses for the same reason -- but unlike Toto-2, this
  is not required for correctness here; ``horizon=0`` would give the same context activations up
  to noise. Hence ``n_special = 1``.
- **Layers are a plain, uniform stack**: ``model.transformer.layers[i]`` alternates
  ``[TIME, TIME, GROUP]`` (``group_every_n = 3``), and every layer -- of either kind -- returns
  a plain ``(rows, patches, d_model)`` tensor with no re-layout, unlike Toto-2's axis-alternating
  decoder. For this repo's univariate, no-covariate series, "rows" is just the batch, so
  :meth:`hidden_from_output`/:meth:`with_hidden` are the identity. A GROUP layer attends each
  row only to other rows sharing its group id; with one row per group (the univariate case)
  that reduces to a per-token affine map, but it still runs as a real transformer block and
  stays hookable like any other.
- Missing samples are handled by ``TimeSeries.from_array`` itself (NaN -> 0 plus
  ``MaskType.MISSING``); nothing has to be filled in beforehand.
- Normalization is causal (per-timestep expanding-window mean/std, then arcsinh) -- like
  TimesFM-3, FlowState and Toto-2, and unlike the Chronos family, so restoring a perturbed
  series' global moments does not leave a preserved patch's statistics untouched (see
  :mod:`zeitgeist.locality.perturbation`).
- **Gradients reach the input but are NaN almost everywhere -- input-max cannot use this
  model.** ``forward`` itself has no ``@torch.no_grad``, so ``hidden.requires_grad`` is ``True``
  and backward runs to completion (measured), which means :mod:`zeitgeist.features.input_max`
  's ``requires_grad`` guard does *not* catch this model the way it catches TimesFM-3/Toto-2.
  The NaN comes from t0-beta's own ``CausalScaler`` (``eps_mode="std_clamp"``): the very first
  observed timestep of every row has variance exactly ``0`` (a single-sample Welford variance),
  so ``variance.sqrt().clamp(min=eps)`` differentiates as ``0 (clamp's gradient, inactive below
  eps) * inf (sqrt'(0))``, i.e. IEEE-754 NaN rather than the mathematically sensible ``0`` --
  confirmed with ``torch.autograd.set_detect_anomaly(True)``, which names ``SqrtBackward0`` as
  the origin. That one NaN then propagates through the scaler's causal running-statistics
  computation to the entire gradient (measured: 0% finite on a fully-observed input). t0-alpha
  does not share this: its
  ``eps_mode="variance_offset"`` computes ``sqrt(variance + eps)``, whose gradient is finite
  everywhere. This is an upstream ``tfc-t0`` bug, not a bug in this adapter. A fix does exist and
  is forward-identical -- ``max(sqrt(v), eps) == sqrt(max(v, eps**2))``, so clamping the
  *variance* before the square root keeps its argument away from 0 without changing a single
  forward value (confirmed: patching ``t0.scaler._compute_causal_stats`` this way reproduces the
  checkpoint's forecast bit-for-bit while making every gradient finite) -- but it means patching
  a third-party package's internals, which this adapter does not do.
- **Master weights stay fp32 always; the forward autocasts to bf16/fp16 by default, picked from
  the GPU's own compute capability.** ``tfc-t0``'s ``T0Forecaster`` never casts its parameters --
  passing ``dtype=torch.float16``/``torch.bfloat16`` to ``from_pretrained`` only sets
  ``model._amp_dtype``, which ``predict()`` uses to wrap its whole rollout in
  ``torch.autocast(dtype=model._amp_dtype)`` (``tfc-t0`` CHANGELOG 0.2.0; the package's own
  example notebook demonstrates it and reports ~0-0.4% median-forecast error difference against
  fp32 on one series). Confirmed directly against ``predict()`` itself (5 short synthetic
  series, this checkpoint, this box's GPUs -- compute capability 7.0): fp16 gives ~0.05%
  relative drift in the median forecast, bf16 ~0.24%, both fully finite, activations peaking
  around 3150-3165 against float16's 65504. bf16 is not preferred here -- Volta (7.0) and Turing
  (7.5) have no bf16 tensor cores, so it would only be emulated and run slower than fp32, the
  same reason :mod:`zeitgeist.models.toto2` avoids it -- so :meth:`_resolve_amp_dtype` picks fp16
  below compute capability 8.0 (Ampere) and bf16 at or above it, unless the caller pins one
  explicitly. This is **the one adapter in this module where ``dtype=None`` does not mean
  "run at :attr:`default_dtype`"** -- it means "auto-pick the best autocast for this GPU" --
  because the weights never leave fp32 either way; :attr:`default_dtype` here only describes
  that fixed parameter dtype, not the compute precision. This adapter's capture path calls
  ``model.forward`` directly rather than ``predict()`` (see above), so it does not benefit from
  ``predict()``'s own autocast wrapping automatically -- :meth:`_forward_for_capture` reads the
  same ``model._amp_dtype`` upstream's own ``predict()`` reads and wraps its forward the same
  way, rather than keeping a second, separately-set flag that could drift out of sync with it.
- Training data is not disclosed on the model card.
- **A rare, extreme-magnitude series makes the whole batch's call raise, not just that one row --
  both :meth:`predict_quantiles` and :meth:`_forward_for_capture` catch this and fall back to a
  per-series retry.** ``t0.scaler.CausalScaler`` accumulates its causal Welford variance in
  float32 (``delta * (masked_x - means)``, cumulative-summed); once an observed value's
  magnitude exceeds roughly ``sqrt(float32.max) ~= 1.8e19``, squaring it inside that product
  overflows to ``inf``, and a later ``inf - inf`` in the same cumulative computation yields
  ``nan`` (confirmed: reproduced against the real GIFT-Eval pretrain corpus -- one series among
  ~414k, observed values ranging up to ~1.4e20 -- and confirmed in isolation that squaring values
  of that magnitude in float32 overflows to ``inf`` and that ``inf - inf`` is exactly the ``nan``
  t0's own ``LocScale.__post_init__`` then refuses). Both ``t0.model.T0Forecaster.predict`` and
  this adapter's own capture path (see "Capture bypasses predict" above -- it calls
  ``CausalScaler.scale_input`` directly, independently of ``predict``, so a forecast-side fix
  alone does not cover it) compute every row of a batch through one shared, unrolled scaler
  call, so this one row's ``nan`` fails the whole batch's ``LocScale`` construction and raises --
  there is no per-row isolation inside `t0` itself for either path. Retrying the whole batch
  changes nothing (deterministic), and unhandled this would abort the entire dump, including
  every fine row already batched with the bad one and every batch still to come (confirmed live:
  a first fix that only guarded :meth:`predict_quantiles` got past forecasting a poisoned batch
  only to crash one line later, at the identical batch's capture call).
  :meth:`predict_quantiles` runs the fast batched path first (correct and fast for the
  overwhelming majority of batches), and only on catching exactly this ``t0.scaler`` ``ValueError``
  falls back to one ``model.predict`` call per series, substituting an all-NaN quantile row for
  whichever individual series still raises the same way. :meth:`_forward_for_capture` mirrors
  this on the capture side: it retries row by row, reusing the same ``model`` forward each
  hook already expects to fire more than once per ``encode`` call (see
  :class:`zeitgeist.saes.capture.ActivationCapture`'s own docstring -- built for a model whose forward
  splits its batch internally, which this fallback now also is, deliberately); for whichever row
  still raises on its own, that row's entry in :attr:`~zeitgeist.models.base.ModelAdapter.last_token_valid_mask`
  is forced false and a harmless all-NaN substitute (a fully causally-safe input -- an
  all-missing row's Welford variance is exactly ``0``, never overflowing) stands in just to make
  the hook fire, so ``ActivationCapture``'s own NaN-blanking turns the resulting placeholder into
  the all-NaN row this repo already treats "no valid capture" as, rather than fabricating
  real-looking numbers for it. A NaN forecast or activation for one numerically-degenerate series
  is an honest "could not process this" (see AGENTS.md: this repo tolerates NaN in time-series
  data as a matter of course), not a bug to hide -- and neither fallback patches ``t0.scaler``
  itself, matching this adapter's boundary-only philosophy (see the gradient-NaN entry above,
  which documents but does not patch the same package for a related reason).
"""

import contextlib
from collections.abc import Sequence
from typing import Any

import torch

from zeitgeist.models.base import DEFAULT_QUANTILE_LEVELS, EarlyStop, ModelAdapter


class T0Adapter(ModelAdapter):
    """t0-beta's transformer stack, hooked per ``model.transformer.layers[i]``."""

    name = "t0"
    display_name = "T0"
    default_model_id = "theforecastingcompany/t0-beta"
    hf_prefix = "theforecastingcompany/t0-"
    default_blocks = (1, 12, 22)
    patch_size = 32
    context_length = 8192  # the published GIFT-Eval run's context window; not a hard model limit
    d_model = 1024
    n_layers = 24
    n_special = 1  # one withheld CAPTURE_HORIZON patch
    normalization = "causal per-timestep mean/std then arcsinh"
    #: The checkpoint's own parameter dtype, always -- see the module docstring. The compute
    #: dtype (what actually runs at less than fp32) is a separate, hardware-dependent decision;
    #: see :meth:`_resolve_amp_dtype`, not this constant.
    default_dtype = torch.float32
    output_patch_size = 32

    #: Horizon used for capture passes: one patch, the shortest a real forecast uses (see the
    #: module docstring -- a convention matching Toto-2's, not a numerical necessity here).
    CAPTURE_HORIZON = patch_size
    #: The 21 levels t0-beta was trained on (t0-alpha, sharing this adapter's HF-id prefix,
    #: only has 5 -- :meth:`_check_config` refuses it).
    native_quantile_levels = (
        0.01,
        0.05,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.4,
        0.45,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
        0.99,
    )

    @classmethod
    def _from_pretrained(cls, model_id: str, *, device, dtype) -> "T0Adapter":
        from t0 import T0Forecaster

        # from_pretrained only records the autocast dtype on model._amp_dtype; it never casts.
        return cls(T0Forecaster.from_pretrained(model_id, dtype=cls._resolve_amp_dtype(device, dtype)), model_id)

    @classmethod
    def _weights_dtype(cls, dtype: torch.dtype | None) -> torch.dtype:
        # The parameters stay fp32 whatever was asked for: ``dtype`` alone drives the autocast.
        return cls.default_dtype

    @staticmethod
    def _resolve_amp_dtype(device: str | torch.device, dtype: torch.dtype | None) -> torch.dtype | None:
        """The ``torch.autocast`` dtype a forward should run at, or ``None`` for plain float32.

        The master weights stay float32 regardless of this choice (see the module docstring).
        ``dtype=torch.float32`` disables autocast outright; ``float16``/``bfloat16`` pins that
        precision on any hardware. ``dtype=None`` auto-picks bf16 on compute capability >= 8.0
        (Ampere+, native bf16 tensor cores) and fp16 below that (Volta/Turing have none, so bf16
        would only be emulated there and run slower than fp32).
        """
        if dtype == torch.float32:
            return None
        if dtype in (torch.float16, torch.bfloat16):
            return dtype
        if dtype is not None:
            raise ValueError(f"t0: unsupported dtype {dtype!r}; use float32, float16, bfloat16, or None")
        device = torch.device(device)
        if device.type != "cuda":
            return None
        major, _ = torch.cuda.get_device_capability(device)
        return torch.bfloat16 if major >= 8 else torch.float16

    def _check_config(self) -> None:
        """Compare the loaded checkpoint's architecture against this class' constants."""
        config = self.model.config
        declared = {
            "embed_dim": self.d_model,
            "num_layers": self.n_layers,
            "patch_size": self.patch_size,
            "quantile_levels": tuple(self.native_quantile_levels),
        }
        actual = {
            "embed_dim": int(config.embed_dim),
            "num_layers": int(config.num_layers),
            "patch_size": int(config.patch_size),
            "quantile_levels": tuple(float(q) for q in config.quantile_levels),
        }
        self._require_config(declared, actual)

    @property
    def _layers(self) -> Sequence[torch.nn.Module]:
        return self.model.transformer.layers

    def n_special_for(self, prediction_length: int) -> int:
        # One pass predicts up to ``max_horizon`` steps, its forecast region being one withheld
        # patch per output patch. Beyond that the rollout's later passes end in shorter tails.
        max_horizon = int(self.model.max_horizon)
        if int(prediction_length) > max_horizon:
            raise NotImplementedError(
                f"{self.name}: prediction_length={prediction_length} exceeds the {max_horizon} steps one pass "
                "predicts; the autoregressive rollout's passes would have different token tails."
            )
        return -(-int(prediction_length) // self.output_patch_size)

    def hidden_from_output(self, output: Any) -> torch.Tensor:
        if output.ndim != 3:
            raise ValueError(f"{self.name}: expected a 3-D layer output, got {tuple(output.shape)}")
        return output

    def with_hidden(self, output: Any, hidden: torch.Tensor) -> Any:
        return hidden

    def _prepared_inputs(self, context: torch.Tensor):
        """The scaled, patch-aligned ``TimeSeries`` a real forecast's context pass would see.

        Mirrors ``RolloutManager.predict_step`` (pad to a patch boundary, then scale) without
        its windowing/rollout machinery, with :attr:`CAPTURE_HORIZON` appended as the withheld
        forecast region -- see the module docstring for why (a convention, not a necessity).
        """
        from t0.data import TimeSeries

        context = self._window(context)
        series = TimeSeries.from_array(context, horizon=self.CAPTURE_HORIZON)
        padded = self.model.patcher.pad(series)
        scaled, _ = self.model.scaler.scale_input(padded)
        return scaled

    #: Substring of the ``ValueError`` ``t0.scaler.LocScale.__post_init__`` raises for a NaN
    #: loc/scale -- see the module docstring's "extreme-magnitude series" entry. Matched on
    #: message rather than a dedicated exception type because upstream raises a plain
    #: ``ValueError`` here (and for unrelated argument-validation failures elsewhere in
    #: ``predict``/the capture path, which must keep propagating instead of triggering either
    #: per-series fallback below).
    _SCALER_NAN_ERROR = "Loc and scale must not contain NaN values"

    def _amp_context(self, amp_dtype: torch.dtype | None):
        # Reads the same model._amp_dtype predict()'s own autocast reads (set by from_pretrained
        # in load()), rather than a second adapter-side flag that could drift out of sync with
        # it. A fresh context manager per call: torch.autocast instances are not meant to be
        # entered more than once, which the per-series fallback below does need to do.
        return (
            torch.autocast(device_type=self.device.type, dtype=amp_dtype)
            if amp_dtype is not None
            else contextlib.nullcontext()
        )

    def _forward_for_capture(self, context: torch.Tensor) -> None:
        amp_dtype = self.model._amp_dtype
        try:
            with self._amp_context(amp_dtype):
                self.model(self._prepared_inputs(context))
        except ValueError as exc:
            if self._SCALER_NAN_ERROR not in str(exc):
                raise
            # See the module docstring: one numerically-degenerate row poisoned the whole
            # batch's shared scaler call here too, independently of predict_quantiles' own
            # fallback (this path never goes through predict()).
            self._capture_per_series_with_nan_fallback(context, amp_dtype)

    def _capture_per_series_with_nan_fallback(self, context: torch.Tensor, amp_dtype: torch.dtype | None) -> None:
        """Row-by-row retry after the batched capture call raised the ``t0.scaler`` NaN error.

        Only reached from :meth:`_forward_for_capture` after the fast batched call raised
        exactly that error -- see the module docstring. ``ActivationCapture``'s hook already
        tolerates a forward that fires it more than once per ``encode`` call, offsetting into
        ``self.last_token_valid_mask`` by however many rows it has already seen (see its own
        docstring: "a model whose forward splits the batch internally fires the hook several
        times per encode, in input order") -- precisely what calling ``self.model`` once per row,
        in order, on the *same* mask object produces, so no changes are needed in
        :mod:`zeitgeist.saes.capture` for this to line up. Whichever row still raises on its own has
        its mask entry forced false and gets a harmless all-NaN substitute forward instead (an
        all-missing row's causal variance is exactly ``0``, never overflowing -- see
        ``t0.scaler._compute_causal_stats``), just to make its hook fire; ``ActivationCapture``'s
        own NaN-blanking (driven by that now-false mask entry) then does the rest.

        Slow (one forward pass per series instead of one per batch, and -- because
        ``ActivationCapture``'s early-stop only fires once every row up to the *original* batch
        size has been seen -- each of those per-row passes runs to completion rather than
        stopping at the last requested block) which is fine: this only ever runs on the rare
        batch that contains a numerically-degenerate series.
        """
        mask = self.last_token_valid_mask.clone()
        self.last_token_valid_mask = mask
        for i in range(context.shape[0]):
            row = context[i : i + 1]
            try:
                with self._amp_context(amp_dtype):
                    self.model(self._prepared_inputs(row))
            except EarlyStop:
                continue
            except ValueError as exc:
                if self._SCALER_NAN_ERROR not in str(exc):
                    raise
                mask[i, :] = False
                nan_row = torch.full_like(row, float("nan"))
                try:
                    with self._amp_context(amp_dtype):
                        self.model(self._prepared_inputs(nan_row))
                except EarlyStop:
                    pass

    def predict_quantiles(
        self,
        context: torch.Tensor,
        prediction_length: int,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # t0's own rollout already interpolates/extrapolates to arbitrary levels; no need to
        # go through the base class' native-quantile machinery.
        context = self._window(context)
        levels = [float(level) for level in quantile_levels]
        try:
            forecast = self._predict(context, prediction_length, levels)
        except ValueError as exc:
            if self._SCALER_NAN_ERROR not in str(exc):
                raise
            # See the module docstring: one numerically-degenerate row poisoned the whole
            # batch's shared LocScale construction. Retry per series, isolating the fallout to
            # just that row instead of losing the entire batch (and, live, the entire dump).
            return self._predict_per_series_with_nan_fallback(context, prediction_length, levels)
        return forecast.quantiles, forecast.median

    def _predict(self, context: torch.Tensor, prediction_length: int, quantile_levels: list[float]):
        return self.model.predict(
            context,
            horizon=int(prediction_length),
            quantile_levels=quantile_levels,
        )

    def _predict_per_series_with_nan_fallback(
        self, context: torch.Tensor, prediction_length: int, quantile_levels: list[float]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One :meth:`_predict` call per row of ``context``, NaN-filled for a row that still fails.

        Only reached from :meth:`predict_quantiles` after the fast batched call raised exactly
        the ``t0.scaler`` NaN error -- see the module docstring. Slow (one forward pass per
        series instead of one per batch), which is fine: this only ever runs on the rare batch
        that contains a numerically-degenerate series.
        """
        n_levels = len(quantile_levels)
        quantile_rows: list[torch.Tensor] = []
        median_rows: list[torch.Tensor] = []
        for row in context:
            try:
                forecast = self._predict(row.unsqueeze(0), prediction_length, quantile_levels)
                quantile_rows.append(forecast.quantiles)
                median_rows.append(forecast.median)
            except ValueError as exc:
                if self._SCALER_NAN_ERROR not in str(exc):
                    raise
                quantile_rows.append(torch.full((1, prediction_length, n_levels), float("nan"), device=self.device))
                median_rows.append(torch.full((1, prediction_length), float("nan"), device=self.device))
        return torch.cat(quantile_rows, dim=0), torch.cat(median_rows, dim=0)
