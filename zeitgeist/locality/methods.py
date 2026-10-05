"""Low-level methods for measuring SAE feature locality.

Each variant scores how "local" a feature's firing is at a given token -- i.e. how
much it depends on that token's own patch versus the surrounding context. All three
are **batched**: they take parallel sequences describing many ``(feature, firing
token)`` pairs and run the model in large batches rather than one forward pass per pair.

The perturbation variant is model-agnostic. The two attribution variants read Chronos-2's
own internals -- its eager attention tensors, and the patched-context tensor its input
embedding consumes -- and raise :class:`NotImplementedError` for any other adapter; they are
only used by ``compare locality-sweep``.

- :func:`measure_feature_locality_perturbation` -- does the feature keep firing when the
  surrounding context is perturbed? Returns :class:`PerturbationScores` (per-copy firing,
  activation and pre-activation, plus the clean reference).
- :func:`measure_feature_locality_attention` -- where does Chronos' attention at the firing
  token draw from? Returns an :class:`AttributionProfiles` over context patches.
- :func:`measure_feature_locality_gradient` -- where does the input-gradient of the feature's
  activation land? Also returns :class:`AttributionProfiles`.

The two attribution variants return a full per-patch profile rather than a single
fraction, so every summary the literature uses -- mass within +/-h patches, the effective
receptive field radius, the attribution-weighted mean distance, and the attribution
entropy ("feature nonlocality") -- is derived from one measurement in one place.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil

import numpy as np
import torch
from sae_lens import SAE
from scipy.stats import binom, norm
from tqdm.auto import tqdm

from zeitgeist.locality.perturbation import Perturbation, perturbation_pair_key
from zeitgeist.models import Chronos2Adapter, ModelAdapter
from zeitgeist.saes.capture import ActivationCapture, run_signals_through_sae

# The binomial locality test's design, fixed by the production recipe and imported by everything
# that runs or reads the test (the stage, the study, the reports): H0 "the latent survives at most
# a RHO share of perturbations" at level ALPHA, sized for power 1 - BETA at a true rate of RHO1.
RHO = 0.9
ALPHA = 0.05
RHO1 = 0.95
BETA = 0.05


@dataclass(frozen=True, slots=True)
class PerturbationScores:
    """Per-``(feature, firing token)`` pair outcomes of a perturbation run.

    ``fired``/``act``/``pre_act``/``unchanged`` have shape ``(n_pairs, n_perturbations)``;
    the clean references have shape ``(n_pairs,)``. Keeping the raw per-copy values (rather
    than only their mean) is what lets a caller choose a *continuous* readout: a BatchTopK /
    JumpReLU latent snaps to exactly 0 the moment it loses its gate, so the binary
    ``fired`` signal discards how close a perturbed copy came to firing, while
    ``pre_act`` stays continuous through the gate.

    ``unchanged`` marks copies the perturbation left bit-identical to the clean series --
    the degenerate case, not evidence. A constant (zero-variance) series has nothing for
    :class:`~zeitgeist.locality.perturbation.ModulationAndNoise` to scale its curves by and nothing
    for :class:`~zeitgeist.locality.perturbation.PermutePatches` to reorder, so the latent trivially
    "survives" every copy and the binomial test would declare it local on no evidence.
    """

    fired: np.ndarray
    act: np.ndarray
    pre_act: np.ndarray
    clean_act: np.ndarray
    clean_pre_act: np.ndarray
    unchanged: np.ndarray

    @property
    def frac_still_fires(self) -> np.ndarray:
        """Fraction of perturbed copies where the latent is still gated on."""
        return self.fired.mean(axis=1).astype(np.float32)

    @property
    def act_ratio(self) -> np.ndarray:
        """Per-copy activation relative to the clean activation (``nan`` if clean is 0)."""
        clean = self.clean_act[:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(clean > 0, self.act / clean, np.nan).astype(np.float32)

    def frac_ratio_above(self, tolerance: float) -> np.ndarray:
        """Fraction of copies retaining at least ``tolerance`` of the clean activation.

        ``nan`` -- not ``0`` -- for a pair whose clean activation was 0, because the ratio
        is *undefined* there rather than failed. Scoring those as failures made every pair
        whose clean re-run did not fire a trial that always loses, biasing the ratio readout
        toward "global"; the caller's ``isfinite`` filters drop them instead.
        """
        ratio = self.act_ratio
        defined = np.isfinite(ratio)
        n_defined = defined.sum(axis=1)
        above = np.where(defined & (ratio >= tolerance), 1.0, 0.0).sum(axis=1)
        return np.where(n_defined > 0, above / np.maximum(n_defined, 1), np.nan).astype(np.float32)


@dataclass(frozen=True, slots=True)
class AttributionProfiles:
    """Per-patch attribution weights for many ``(feature, firing token)`` pairs.

    ``profile`` has shape ``(n_pairs, n_patches)`` and holds non-negative weights (an
    attention row, or summed ``|d act / d input|`` per patch); ``firing_token`` gives each
    pair's own patch index, and ``valid`` marks the patches that carry real input (padding
    is excluded from every summary). Rows are normalized to sum to 1 over the valid
    patches, so all summaries below are comparable across pairs.
    """

    profile: np.ndarray
    firing_token: np.ndarray
    valid: np.ndarray

    @property
    def n_patches(self) -> int:
        return int(self.profile.shape[1])

    def _distance(self) -> np.ndarray:
        """Signed patch distance from each pair's firing patch, shape ``(n_pairs, n_patches)``."""
        positions = np.arange(self.n_patches)[None, :]
        return positions - self.firing_token[:, None]

    def fraction_within(self, num_hops: int) -> np.ndarray:
        """Attribution mass within ``+/-num_hops`` patches of the firing patch."""
        within = np.abs(self._distance()) <= num_hops
        return (self.profile * within).sum(axis=1).astype(np.float32)

    def erf_radius(self, coverage: float = 0.95) -> np.ndarray:
        """Smallest radius whose window holds at least ``coverage`` of the mass.

        This is the effective receptive field in the sense of Chi et al. (2023): rather
        than testing one hand-picked window, it reports the window each pair actually
        needs. ``nan`` marks rows whose mass never reaches ``coverage`` (all-zero rows).
        """
        distance = np.abs(self._distance())
        order = np.argsort(distance, axis=1, kind="stable")
        cumulative = np.take_along_axis(self.profile, order, axis=1).cumsum(axis=1)
        sorted_distance = np.take_along_axis(distance, order, axis=1)
        reached = cumulative >= coverage
        any_reached = reached.any(axis=1)
        first = np.where(any_reached, reached.argmax(axis=1), 0)
        radius = np.take_along_axis(sorted_distance, first[:, None], axis=1).squeeze(1)
        return np.where(any_reached, radius, np.nan).astype(np.float32)

    @staticmethod
    def is_local(fraction_within: np.ndarray, *, rho: float = RHO) -> np.ndarray:
        """Attribution verdict: at least ``rho`` of the mass already lies inside the window.

        The attribution analogue of "the latent still fires when only +/-hop is kept", and
        deliberately the *same* rho the perturbation readouts test against, so a scope
        column means one thing however it was measured.

        A static method because the verdict is taken on aggregated values as often as on
        raw ones -- a caller that averages :meth:`fraction_within` over a feature's examples
        applies the identical rule to the average.
        """
        return np.asarray(fraction_within) >= rho

    @staticmethod
    def is_within_receptive_field(erf_radius: np.ndarray, num_hops: int) -> np.ndarray:
        """Stricter verdict: the effective receptive field fits inside ``+/-num_hops``.

        Takes a radius from :meth:`erf_radius` (per pair, or a per-feature median of those);
        ``nan`` radii -- rows whose mass never reached the coverage target -- are not local.
        """
        return np.asarray(erf_radius) <= num_hops

    def mean_distance(self) -> np.ndarray:
        """Attribution-weighted mean absolute distance from the firing patch, in patches."""
        return (self.profile * np.abs(self._distance())).sum(axis=1).astype(np.float32)

    def entropy(self, *, normalized: bool = True) -> np.ndarray:
        """Shannon entropy of the attribution profile ("feature nonlocality").

        Low entropy means the latent reads a few patches, high entropy means it draws on
        the whole context. With ``normalized`` the value is divided by ``log(n_valid)`` so
        it lands in ``[0, 1]`` and stays comparable across pairs with different amounts of
        padding (Lin et al., 2026).
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(self.profile > 0, -self.profile * np.log(self.profile), 0.0)
        entropy = terms.sum(axis=1)
        if not normalized:
            return entropy.astype(np.float32)
        n_valid = np.maximum(self.valid.sum(axis=1), 2)
        return (entropy / np.log(n_valid)).astype(np.float32)


def normalize_profile(profile: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Zero out invalid patches and normalize each row to sum to 1 (all-zero rows stay 0)."""
    profile = np.where(valid, profile, 0.0).astype(np.float64)
    totals = profile.sum(axis=1, keepdims=True)
    return np.divide(profile, totals, out=np.zeros_like(profile), where=totals > 0).astype(np.float32)


def critical_count(n: int | np.ndarray, rho: float, alpha: float) -> float | np.ndarray:
    """Exact level-``alpha`` critical count ``r(n) = isf(alpha, n, rho) + 1`` of the one-sided binomial test.

    Reject ``H0: p <= rho`` iff at least ``r(n)`` of ``n`` trials succeed. Vectorised over ``n``.
    """
    return binom.isf(alpha, n, rho) + 1


def critical_fraction(n_trials: np.ndarray, *, rho: float, alpha: float) -> np.ndarray:
    """``r(n)/n``: the smallest surviving *fraction* that clears the exact one-sided test at ``n``.

    ``r(n)`` is :func:`critical_count`, the same critical count :func:`optimal_binomial_sample_size`
    derives and :func:`binomial_local_decision` decides on, so the fraction drawn from this is
    exactly the line the recorded verdicts were taken on. It can exceed 1 for a very small ``n``,
    which is the honest statement that such a latent could not have been called local at all.
    ``nan`` where ``n`` is 0 (never tested).
    """
    n = np.asarray(n_trials, dtype=np.int64)
    safe = np.maximum(n, 1)
    critical = critical_count(safe, rho, alpha)
    return np.where(n > 0, critical / safe, np.nan).astype(np.float64)


def optimal_binomial_sample_size(
    rho: float = RHO,
    rho1: float = RHO1,
    alpha: float = ALPHA,
    beta: float = BETA,
) -> tuple[int, int]:
    """Smallest sample size K and critical value c for the one-sided binomial test
            H0: p <= rho
                vs.
            H1: p > rho,
    such that:
      - type-I error        <= alpha (reject iff S >= c), and
      - power at p = rho1   >= 1 - beta.

    Returns (K, r): declare the feature local iff sum(Y) >= r.
    """
    # --- closed-form normal approximation (starting point) ---
    z_a, z_b = norm.ppf(1 - alpha), norm.ppf(1 - beta)
    K = ceil(((z_a * (rho * (1 - rho)) ** 0.5 + z_b * (rho1 * (1 - rho1)) ** 0.5) / (rho1 - rho)) ** 2)

    # --- exact refinement: increase K until the exact test reaches the power target ---
    while True:
        r = int(critical_count(K, rho, alpha))  # exact level-alpha critical value
        power = binom.sf(r - 1, K, rho1)  # P(Bin(K, rho1) >= r)
        if power >= 1 - beta:
            return K, r
        K += 1


# The production sample size K (examples per feature) and its critical count, derived once here
# rather than re-run by every module that needs them.
DEFAULT_EXAMPLES_PER_FEATURE, DEFAULT_CRITICAL_COUNT = optimal_binomial_sample_size()


def binomial_local_decision(
    successes: np.ndarray,
    n_trials: np.ndarray,
    *,
    rho: float = RHO,
    alpha: float = ALPHA,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the exact one-sided binomial test per feature at its *actual* trial count.

    :func:`optimal_binomial_sample_size` sizes the experiment for a fixed K, but features
    with fewer indexed firing examples are tested with fewer trials. Comparing their
    success *fraction* against the K-derived threshold silently changes the test's level;
    comparing integer counts against each feature's own critical value does not. Working in
    counts also avoids a float-rounding flip exactly at the boundary.

    Testing each feature at its own ``n`` keeps the *level* correct (type-I error stays
    <= ``alpha``) but does nothing for the *power*: a feature indexed with fewer examples than
    :func:`optimal_binomial_sample_size`'s K is under-powered and biased toward "not local",
    and below a small ``n`` (where the level-alpha critical count exceeds ``n`` itself) a
    local verdict is arithmetically impossible -- no success count can reach it, so the
    feature reads "not local" regardless of how perfectly it survives. That is a property
    of the test, not a bug; callers with many under-indexed features should treat "not local"
    as "not testable" rather than as a measurement.

    Args:
        successes: Per-feature count of perturbed copies that still fired.
        n_trials: Per-feature number of copies evaluated.
        rho: Null-hypothesis firing-preservation rate.
        alpha: One-sided significance level.

    Returns:
        ``(is_local, p_value)``: a boolean array (``False`` where ``n_trials`` is 0) and
        the exact p-value ``P(Bin(n, rho) >= successes)``. The verdict is
        ``successes >= critical_count(n)`` -- the one rule :func:`critical_count` states, so the
        verdict, :func:`critical_fraction`'s bar and :func:`optimal_binomial_sample_size`'s
        design cannot drift apart; the p-value is reported alongside, not decided on.
    """
    successes = np.asarray(successes, dtype=np.int64)
    n_trials = np.asarray(n_trials, dtype=np.int64)
    if successes.shape != n_trials.shape:
        raise ValueError("successes and n_trials must have the same shape")

    tested = n_trials > 0
    safe_n = np.maximum(n_trials, 1)
    is_local = tested & (successes >= critical_count(safe_n, rho, alpha))
    p_value = np.where(tested, binom.sf(successes - 1, safe_n, rho), np.nan)
    return is_local, p_value.astype(np.float64)


def _require_chronos2(adapter: ModelAdapter, what: str) -> None:
    """Refuse a non-Chronos-2 adapter for a scorer that reads Chronos-2's own internals."""
    if not isinstance(adapter, Chronos2Adapter):
        raise NotImplementedError(
            f"{what} is implemented against Chronos-2's internals (eager attention tensors / the "
            f"patched-context tensor its input embedding consumes) and has no equivalent for "
            f"{adapter.name}. Use the perturbation scorer, which is model-agnostic."
        )


def measure_feature_locality_perturbation(
    signals: Sequence[np.ndarray],
    *,
    perturbation: Perturbation,
    keep_patches: Sequence[Sequence[int]],
    feature_ids: Sequence[int],
    firing_tokens: Sequence[int],
    n_perturbations: int,
    adapter: ModelAdapter,
    sae: SAE,
    block_key: str,
    device: str,
    batch_size: int = 256,
    show_progress: bool = False,
    clean_reference: tuple[np.ndarray, np.ndarray] | None = None,
    seed_key: Sequence[int] | None = None,
) -> PerturbationScores:
    """Measure how stable each feature's firing is under input perturbation.

    For each pair ``i``, builds ``n_perturbations`` perturbed copies of ``signals[i]``
    (preserving ``keep_patches[i]``) and runs them all through the model -> SAE in large
    batches (via :func:`zeitgeist.saes.capture.run_signals_through_sae`), reading latent
    ``feature_ids[i]`` at ``firing_tokens[i]``. A feature that keeps firing when its
    surrounding context is perturbed is "local"; one whose firing collapses is "global".

    The clean signal is re-run alongside the perturbed copies. It costs one extra forward
    pass per pair and buys the reference the continuous readouts need: the offline firing
    index stores the clean activation, but only a same-run reference makes the perturbed
    activation directly comparable, and it doubles as an end-to-end check that this code
    path reproduces the index. The clean pass does not depend on the perturbation, so a
    caller sweeping many perturbations over the same pairs can compute it once and pass it
    back as ``clean_reference``.

    Args:
        signals: Per-pair raw univariate series, each shape ``(signal_len,)`` (NaNs
            allowed). All series must share the same length.
        perturbation: Perturbation applied as ``perturbation(signals[i], keep_patches[i])``.
        keep_patches: Per-pair patch indices to preserve (the firing token's patch(es)).
        feature_ids: Per-pair index of the SAE latent under test.
        firing_tokens: Per-pair token index at which to read the feature's activation.
        n_perturbations: Number of perturbed copies to evaluate per pair (>= 1).
        adapter: Loaded :class:`~zeitgeist.models.base.ModelAdapter`.
        sae: Inference SAE.
        block_key: Activation capture key (e.g. ``"encoder_block_9"``).
        device: Torch device string for the SAE forward pass.
        batch_size: Maximum perturbed signals per model forward pass.
        show_progress: Show a tqdm bar over the model batches.
        clean_reference: Pre-computed ``(clean_act, clean_pre_act)`` for these exact pairs,
            skipping the clean forward pass.
        seed_key: When given, ``perturbation`` is re-keyed per pair with
            :func:`zeitgeist.locality.perturbation.perturbation_pair_key` (``[*seed_key, feature_id,
            example_index]``, see :meth:`zeitgeist.locality.perturbation.Perturbation.reseed`) instead
            of drawing from one stream across the batch. ``example_index`` counts a feature's
            pairs in the order they appear here (0, 1, 2, ...), which is a caller's example
            selection order and so independent of how many features share this call or how
            they were sharded. This is what makes a pair's perturbation a function of the
            *feature and example* rather than of its position in the batch, so the same
            ``--seed`` reproduces across shard counts and resumes. Build ``seed_key`` with
            :func:`zeitgeist.locality.perturbation.perturbation_key`.

    Returns:
        A :class:`PerturbationScores` for the ``len(signals)`` pairs.
    """
    if n_perturbations < 1:
        raise ValueError("n_perturbations must be >= 1")
    n_pairs = len(signals)
    if clean_reference is not None and any(len(part) != n_pairs for part in clean_reference):
        raise ValueError("clean_reference entries must have one value per pair")

    # Flatten all (pair, perturbation) copies plus one clean copy per pair into one batch,
    # tracking each copy's feature/token so run_signals_through_sae gathers them in one pass.
    run_signals: list[np.ndarray] = []
    run_feature_ids: list[int] = []
    run_firing_tokens: list[int] = []
    unchanged = np.zeros((n_pairs, n_perturbations), dtype=bool)
    # Counts each feature's pairs in the order they're seen here, so two examples of the same
    # feature get distinct keys (and thus independent draws) instead of colliding on feature_id
    # alone -- see perturbation_pair_key. The order is the caller's example-selection order,
    # not this call's position among other calls, so it stays stable across sharding/resume.
    example_index_by_feature: dict[int, int] = {}
    for i in range(n_pairs):
        clean_signal = np.asarray(signals[i], dtype=np.float32)
        if seed_key is not None:
            feature_id = int(feature_ids[i])
            example_index = example_index_by_feature.get(feature_id, 0)
            example_index_by_feature[feature_id] = example_index + 1
            perturbation.reseed(perturbation_pair_key(seed_key, feature_id, example_index))
        for copy in range(n_perturbations):
            perturbed = perturbation(clean_signal, keep_patches[i])
            # A degenerate (e.g. constant) series is unperturbable: the latent then trivially
            # survives every copy, which is not evidence of locality. Flag it rather than
            # count it -- see PerturbationScores.unchanged.
            unchanged[i, copy] = bool(np.array_equal(perturbed, clean_signal, equal_nan=True))
            run_signals.append(perturbed)
            run_feature_ids.append(int(feature_ids[i]))
            run_firing_tokens.append(int(firing_tokens[i]))
    if clean_reference is None:
        for i in range(n_pairs):
            run_signals.append(np.asarray(signals[i], dtype=np.float32))
            run_feature_ids.append(int(feature_ids[i]))
            run_firing_tokens.append(int(firing_tokens[i]))

    acts, pre_acts = run_signals_through_sae(
        run_signals,
        adapter=adapter,
        sae=sae,
        feature_ids=run_feature_ids,
        firing_tokens=run_firing_tokens,
        block_key=block_key,
        device=device,
        batch_size=batch_size,
        show_progress=show_progress,
        return_pre_acts=True,
    )

    n_perturbed = n_pairs * n_perturbations
    perturbed_act = acts[:n_perturbed].reshape(n_pairs, n_perturbations)
    perturbed_pre = pre_acts[:n_perturbed].reshape(n_pairs, n_perturbations)
    if clean_reference is None:
        clean_act, clean_pre_act = acts[n_perturbed:], pre_acts[n_perturbed:]
    else:
        clean_act, clean_pre_act = clean_reference
    return PerturbationScores(
        fired=perturbed_act > 0,
        act=perturbed_act.astype(np.float32),
        pre_act=perturbed_pre.astype(np.float32),
        clean_act=np.asarray(clean_act, dtype=np.float32),
        clean_pre_act=np.asarray(clean_pre_act, dtype=np.float32),
        unchanged=unchanged,
    )


def measure_feature_locality_attention(
    signals: Sequence[np.ndarray],
    *,
    adapter: ModelAdapter,
    firing_tokens: Sequence[int],
    device: str,
    n_layers: int | None = None,
    rollout: bool = True,
    batch_size: int = 64,
    show_progress: bool = False,
) -> AttributionProfiles:
    """Measure locality from where Chronos' attention at the firing token draws from.

    Only the layers that can influence the SAE's block are used: averaging over *all*
    encoder layers mixes in attention that is computed downstream of the captured
    activation and cannot have shaped it. Pass ``n_layers`` as the number of layers up to
    and including that block (e.g. 3 for ``encoder_block_2``).

    With ``rollout`` the per-layer maps are composed the way information actually
    propagates (Abnar & Zuidema, 2020) -- each layer's map is mixed 50/50 with the identity
    to account for the residual stream, then the layers are multiplied together -- instead
    of being averaged, which understates how far a token's content has spread by the time
    it reaches the captured block. Rows are restricted to the context tokens and
    renormalized, so the reported mass is a genuine distribution over context patches.

    Note this is feature-independent: attention does not depend on the SAE latent, only
    ``firing_tokens`` selects the query row. Signals are batched in chunks of
    ``batch_size`` (kept modest because attention is ``(T, T)`` per layer and head).

    Args:
        signals: Per-signal raw univariate series (NaNs allowed), all the same length.
        adapter: Loaded :class:`~zeitgeist.models.base.ModelAdapter`.
        firing_tokens: Per-signal token index whose attention row to inspect.
        device: Torch device string for the forward pass.
        n_layers: Use only the first ``n_layers`` encoder layers; ``None`` uses all.
        rollout: Compose layers by attention rollout instead of averaging them.
        batch_size: Maximum number of signals per forward pass.
        show_progress: Show a tqdm bar over the forward-pass batches.

    Returns:
        An :class:`AttributionProfiles` over context patches.
    """
    _require_chronos2(adapter, "attention attribution")
    firing_tokens = np.asarray(firing_tokens, dtype=np.int64)
    if len(signals) != len(firing_tokens):
        raise ValueError("signals and firing_tokens must have equal length")

    rows_out: list[np.ndarray] = []
    valid_out: list[np.ndarray] = []
    starts = range(0, len(signals), batch_size)
    for start in tqdm(starts, desc="Attention batches", disable=not show_progress):
        chunk = np.stack([np.asarray(s, dtype=np.float32) for s in signals[start : start + batch_size]])
        finite = np.isfinite(chunk)
        context = torch.tensor(np.where(finite, chunk, 0.0), dtype=torch.float32, device=device)
        context_mask = torch.tensor(finite.astype(np.float32), device=device)
        with torch.no_grad():
            # encode() forces eager attention.
            enc_out, *_ = adapter.model.encode(
                context=context, context_mask=context_mask, num_output_patches=1, output_attentions=True
            )
        # all_time_self_attn_weights: tuple over layers of (B, heads, T, T)
        layers = list(enc_out.all_time_self_attn_weights)
        if n_layers is not None:
            layers = layers[:n_layers]
        if not layers:
            raise ValueError("n_layers selected no attention layers")
        per_layer = torch.stack(layers).mean(dim=2)  # mean over heads -> (L, B, T, T)

        n_special = adapter.n_special
        if n_special > 0:
            per_layer = per_layer[..., :-n_special, :-n_special]
        # Renormalize: the rows summed to 1 over the *untrimmed* grid, so the trimmed rows
        # are a sub-distribution and their diagonal would not be a fraction of anything.
        per_layer = per_layer / per_layer.sum(dim=-1, keepdim=True).clamp(min=1e-12)

        if rollout:
            n_tokens = per_layer.shape[-1]
            identity = torch.eye(n_tokens, device=per_layer.device, dtype=per_layer.dtype)
            composed = identity.expand(per_layer.shape[1], n_tokens, n_tokens).clone()
            for layer in per_layer:
                residual = 0.5 * layer + 0.5 * identity
                residual = residual / residual.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                composed = residual @ composed
            attn = composed
        else:
            attn = per_layer.mean(dim=0)

        rows = torch.arange(attn.shape[0], device=attn.device)
        tok = torch.as_tensor(firing_tokens[start : start + attn.shape[0]], device=attn.device)
        rows_out.append(attn[rows, tok].cpu().numpy().astype(np.float32))

        # A patch is valid if it carries at least one observed sample.
        patch_size = adapter.patch_size
        n_patches = attn.shape[-1]
        usable = finite[:, : n_patches * patch_size].reshape(len(chunk), n_patches, patch_size).any(axis=2)
        valid_out.append(usable)

    profile = np.concatenate(rows_out, axis=0)
    valid = np.concatenate(valid_out, axis=0)
    return AttributionProfiles(profile=normalize_profile(profile, valid), firing_token=firing_tokens, valid=valid)


def measure_feature_locality_gradient(
    signals: Sequence[np.ndarray],
    *,
    adapter: ModelAdapter,
    sae: SAE,
    feature_ids: Sequence[int],
    block_key: str,
    device: str,
    firing_tokens: Sequence[int],
    batch_size: int = 64,
    show_progress: bool = False,
) -> AttributionProfiles:
    """Measure locality from input-gradient saliency over the context patches.

    For each pair, runs a differentiable Chronos-2 -> SAE forward+backward on the real
    firing signal and reports ``|d act / d input|`` summed per patch.

    The gradient is taken with respect to the **instance-normalized patched context** --
    the tensor entering ``input_patch_embedding`` -- not the raw series. Chronos-2
    standardizes each series over its whole context before patching, so a raw-input
    gradient routes through the normalization statistics as well: every sample in the
    series influences the firing patch's normalized value, adding a diffuse term that is
    an artifact of the scaling, not evidence that the latent reads distant content.
    Differentiating after the normalization removes it. Padding patches are excluded from
    the profile so they cannot dilute the totals.

    Must NOT run under ``torch.no_grad``. Pipeline/SAE parameters are expected to have
    ``requires_grad=False`` so the patched context is the only gradient source.

    Args:
        signals: Per-pair raw univariate series (NaNs allowed), all the same length.
        adapter: Loaded :class:`~zeitgeist.models.base.ModelAdapter`.
        sae: Inference SAE.
        feature_ids: Per-pair index of the SAE latent under test.
        block_key: Activation capture key (e.g. ``"encoder_block_9"``).
        device: Torch device string for the forward+backward pass.
        firing_tokens: Per-pair token index at which to read the feature's activation.
        batch_size: Maximum number of pairs per forward+backward pass.
        show_progress: Show a tqdm bar over the forward+backward batches.

    Returns:
        An :class:`AttributionProfiles` over context patches.
    """
    _require_chronos2(adapter, "gradient attribution")
    feature_ids = np.asarray(feature_ids, dtype=np.int64)
    firing_tokens = np.asarray(firing_tokens, dtype=np.int64)
    if not (len(signals) == len(feature_ids) == len(firing_tokens)):
        raise ValueError("signals, feature_ids, and firing_tokens must have equal length")

    patch_size = adapter.patch_size
    profiles: list[np.ndarray] = []
    valid_out: list[np.ndarray] = []
    starts = range(0, len(signals), batch_size)
    for start in tqdm(starts, desc="Gradient batches", disable=not show_progress):
        raw = np.stack([np.asarray(s, dtype=np.float32) for s in signals[start : start + batch_size]])
        finite = np.isfinite(raw)
        n_batch = raw.shape[0]
        series = torch.tensor(np.where(finite, raw, 0.0), dtype=torch.float32, device=device, requires_grad=True)
        context_mask = torch.tensor(finite.astype(np.float32), device=device)

        # The patched context is a non-leaf tensor; retain its gradient via a pre-hook on
        # the embedding it feeds. encode() also embeds the *future* patches, so only the
        # first call (the context) is kept.
        captured: list[torch.Tensor] = []

        def pre_hook(module, args, captured=captured):
            tensor = args[0]
            if not captured:
                tensor.retain_grad()
                captured.append(tensor)
            return None

        handle = adapter.model.input_patch_embedding.register_forward_pre_hook(pre_hook)
        try:
            # ActivationCapture drops the trailing [REG] + output-patch tokens, so the token
            # grid matches the trimmed firing_tokens. detach=False keeps grads; stop_early
            # skips encoder layers after the SAE's block.
            with ActivationCapture(adapter, keys={block_key}, stop_early=True, detach=False) as cap:
                adapter.model.encode(context=series, context_mask=context_mask, num_output_patches=1)
            hidden = cap.captures[block_key][0]  # (n_batch, T, d_model)
            n_tokens = hidden.shape[1]
            sae_acts = sae.encode(hidden.reshape(n_batch * n_tokens, hidden.shape[-1]).float()).reshape(
                n_batch, n_tokens, -1
            )
            rows = torch.arange(n_batch, device=sae_acts.device)
            tok = torch.as_tensor(firing_tokens[start : start + n_batch], device=sae_acts.device)
            nid = torch.as_tensor(feature_ids[start : start + n_batch], device=sae_acts.device)
            acts = sae_acts[rows, tok, nid]  # (n_batch,), one target per pair
            acts.sum().backward()  # pairs are independent, so grads land on their own rows
        finally:
            handle.remove()

        if not captured or captured[0].grad is None:
            raise RuntimeError("No gradient reached the patched context; check requires_grad settings")
        # (n_batch, n_patches, 3 * patch_size): [time encoding | values | observed mask].
        # Only the value channel carries input content.
        grad = captured[0].grad.detach()[..., patch_size : 2 * patch_size].abs().sum(dim=-1)
        patch_grad = grad.cpu().numpy().astype(np.float64)

        n_patches = patch_grad.shape[1]
        usable = finite[:, : n_patches * patch_size].reshape(n_batch, n_patches, patch_size).any(axis=2)
        profiles.append(patch_grad)
        valid_out.append(usable)

    profile = np.concatenate(profiles, axis=0)
    valid = np.concatenate(valid_out, axis=0)
    return AttributionProfiles(profile=normalize_profile(profile, valid), firing_token=firing_tokens, valid=valid)
