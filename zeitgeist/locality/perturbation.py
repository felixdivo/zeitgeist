"""Input-perturbation strategies for probing SAE feature locality.

Every perturbation here restores the series' mean and standard deviation after perturbing
it -- see :class:`Perturbation`. That is a correctness requirement rather than an option:
Chronos-2 instance-normalizes the whole context before patching, so without it a
perturbation silently rescales the very patch it was asked to preserve.

The algorithm is unchanged across models, but how *exactly* it removes that confound is not:
restoring the two global moments is exact for the global-instance-norm models (Chronos-2,
Chronos-Bolt, and TiRex-2 -- its arcsinh is applied after a global scale, which a restored
scale leaves alone), and only approximately right for the causal-RevIN models (TimesFM-3,
FlowState), whose per-position statistics depend on each prefix rather than on the whole
series. A perturbation there can still shift a preserved patch's normalized value a little,
so a locality verdict on those two models carries a residual confound. Documented limitation,
not a silent one: correcting it would need a per-prefix restoration the perturbation families
do not currently model.

Future pertubations could be zeroing or sawtooth bases for the modulation.

:func:`build_perturbation` is the single family-name -> object factory both the shipping
stage (``zeitgeist features measure-locality``) and the comparison study
(``zeitgeist compare locality-sweep``) build through, so neither depends on the other.
:func:`perturbation_key` is how a draw is keyed: every caller seeds per ``(run seed,
family/variant name, hop, feature id, example index)`` -- the last two added by
:func:`perturbation_pair_key` -- so the same (feature, example) pair draws the same
perturbation however the features are sharded across workers, and whether or not a run was
resumed.
"""

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

from zeitgeist.io.token_alignment import patch_slice

PERTURBATION_FAMILIES = ("shuffle", "modulation", "hybrid")


def stable_key(name: str) -> int:
    """A process-independent 32-bit integer for ``name``, for seeding its generator.

    Deliberately not :func:`hash`: ``str.__hash__`` is salted per process, so keying a
    generator on it draws a different perturbation on every run and makes ``--seed``
    silently meaningless.
    """
    return int.from_bytes(hashlib.blake2b(name.encode("utf-8"), digest_size=4).digest(), "big")


def perturbation_key(seed: int, name: str, *parts: int) -> list[int]:
    """Generator key for one perturbation draw: ``[seed, stable_key(name), *parts]``.

    ``parts`` are the remaining coordinates of the draw -- conventionally just the
    preserved-hop count; the pair's own coordinates (feature id, example index) are appended
    on top of this by :func:`perturbation_pair_key`. Nothing about *where* the work ran
    (worker index, shard size, batch position, resume state) enters the key, which is what
    makes a measurement reproducible across a different ``--devices`` count and across an
    interrupted run.
    """
    return [int(seed), stable_key(name), *(int(part) for part in parts)]


def perturbation_pair_key(seed_key: Sequence[int], feature_id: int, example_index: int) -> list[int]:
    """The full reseed key for one ``(feature, example)`` pair: ``seed_key`` plus its own coordinates.

    ``seed_key`` is a :func:`perturbation_key` prefix (run seed, family/variant name, hop).
    Appending ``feature_id`` and ``example_index`` here -- rather than at each call site --
    is what keeps every consumer of one measurement (the measurement itself, and anything
    illustrating it, e.g. the example gallery) reseeding to the exact same draw for the same
    pair; two pairs of the same feature differ only in ``example_index``, so they no longer
    collide the way a ``feature_id``-only key did.
    """
    return [*(int(part) for part in seed_key), int(feature_id), int(example_index)]


class Perturbation(ABC):
    """A callable that perturbs a 1D series while preserving selected patches.

    Concrete perturbations implement :meth:`_perturb`; *calling* the object runs that
    perturbation and then restores the original's mean and standard deviation over the
    samples it was allowed to move. **That correction is mandatory and there is no way to
    opt out of it**, because without it the measurement does not mean what it claims.

    Chronos-2 instance-normalizes each series over its whole 1024-sample context before
    patching (``(x - mean) / std``) -- as do Chronos-Bolt and TiRex-2; the two causal-RevIN
    models are the approximate case described in this module's docstring -- so a perturbation
    that moves those two moments also
    moves the patches it was asked to preserve -- in the space the model actually reads
    them. Measured on block 2, an uncorrected modulation shifts the *bit-identical*
    preserved patch by ~1.03 in normalized units, on a series whose variance is 1 by
    construction there. A feature can then stop firing purely because its own patch was
    rescaled, which the locality stage would record as evidence of globality. Restoring
    the moments makes the kept patches normalize to exactly the values they had in the
    clean series, so any change in the activation is attributable to the context alone.
    (Rescaling the *whole* perturbed series would achieve nothing: instance normalization
    is invariant to an affine map of its input.)

    The correction is exact whenever the kept samples' own deviation still fits inside the
    target variance budget; when it does not (a kept patch far more extreme than the whole
    series' spread), only the mean is matched. It draws no randomness, and for a
    perturbation that already preserves the moments -- a permutation, say -- it is an
    identity up to float rounding.
    """

    def __init__(self, patch_size: int, rng: np.random.Generator | None = None):
        """Construct the perturbation.

        Args:
            patch_size: Number of samples per patch (e.g. the model's input patch size).
            rng: Random generator this perturbation draws from; defaults to a fresh one.

        Raises:
            ValueError: If ``patch_size`` is not positive.
        """
        if patch_size <= 0:
            raise ValueError("patch_size must be > 0")
        self.patch_size = int(patch_size)
        self.rng = rng if rng is not None else np.random.default_rng()

    def _components(self) -> Sequence["Perturbation"]:
        """Sub-perturbations this one delegates to, so :meth:`reseed` reaches them too."""
        return ()

    def reseed(self, key: Sequence[int] | np.random.SeedSequence) -> None:
        """Re-key this perturbation's generator in place, and its components' from ``key``.

        Building one object and drawing from it across a whole batch makes a pair's draw
        depend on its *position* in that batch. Re-keying per pair instead -- with a key
        built by :func:`perturbation_key` -- makes the draw a function of the pair alone, so
        the same feature is perturbed identically however the run was split up.

        Components are re-keyed by *spawning* from this key rather than by appending an
        index to it: ``SeedSequence`` ignores trailing zeros, so ``[*key, 0]`` is the same
        seed as ``key`` and a mixture would share its first component's stream.
        """
        root = key if isinstance(key, np.random.SeedSequence) else np.random.SeedSequence(list(key))
        self.rng = np.random.default_rng(root)
        components = self._components()
        for component, child in zip(components, root.spawn(len(components)), strict=True):
            component.reseed(child)

    @abstractmethod
    def _perturb(self, series: np.ndarray, keep_patches: Sequence[int]) -> np.ndarray:
        """Return a perturbed copy of ``series``, before the moment correction.

        Args:
            series: 1D series to perturb (must not be modified in place).
            keep_patches: Indices of fixed-size patches that must be left unchanged
                (e.g. the patch a feature fired on).

        Returns:
            A new array of the same shape as ``series``.
        """
        ...

    def __call__(self, series: np.ndarray, keep_patches: Sequence[int]) -> np.ndarray:
        """Perturb ``series``, then restore its mean and standard deviation."""
        original = np.asarray(series, dtype=np.float32)
        out = np.asarray(self._perturb(original, keep_patches), dtype=np.float32).copy()

        finite = np.isfinite(original) & np.isfinite(out)
        kept = np.zeros(len(out), dtype=bool)
        for patch in keep_patches:
            kept[int(patch) * self.patch_size : (int(patch) + 1) * self.patch_size] = True
        movable = finite & ~kept
        n_movable = int(movable.sum())
        if n_movable < 2:
            return out

        target_mean = float(original[finite].mean())
        target_var = float(original[finite].var())
        n_finite = int(finite.sum())

        kept_finite = finite & kept
        kept_sum = float(original[kept_finite].sum())
        kept_square = float(((original[kept_finite] - target_mean) ** 2).sum())

        # The mean the movable samples must reach for the whole series to keep its mean,
        # and the centered sum of squares they must reach for the variance to match.
        movable_mean = (n_finite * target_mean - kept_sum) / n_movable
        movable_square = n_finite * target_var - kept_square - n_movable * (movable_mean - target_mean) ** 2

        values = out[movable].astype(np.float64)
        centered = values - values.mean()
        current_square = float((centered**2).sum())
        if movable_square < 0 or current_square <= 0:
            # Variance target unreachable (or a constant context): match the mean only.
            out[movable] = (centered + movable_mean).astype(np.float32)
            return out

        scale = (movable_square / current_square) ** 0.5
        out[movable] = (centered * scale + movable_mean).astype(np.float32)
        return out

    def describe(self) -> dict[str, object]:
        """Return the parameters that define this perturbation, for provenance.

        The dict is JSON-serializable and always carries a ``"kind"`` key naming the
        class, so a stored locality result can be tied back to the exact perturbation
        that produced it. Subclasses extend it with their own constructor arguments
        (the ``rng`` is deliberately excluded -- the run's seed is recorded separately).
        """
        return {"kind": type(self).__name__, "patch_size": self.patch_size}


class PermutePatches(Perturbation):
    """Randomly permute a series' patches, keeping padding and selected patches fixed.

    The series is split into contiguous chunks of ``patch_size``. On each call, the
    finite (non-NaN) patches whose index is not in ``keep_patches`` are shuffled among
    their own positions; NaN-containing patches (e.g. left padding) and kept patches
    stay in place. This scrambles a feature's surrounding context while preserving the
    patch it fired on, isolating its dependence on neighboring tokens. Repeated calls
    draw fresh permutations from ``rng``.

    A permutation never changes the multiset of values, so the base class' moment
    correction is an identity here up to float rounding -- this family was already free of
    the instance-norm confound. See ``--perturbation``'s help in
    ``zeitgeist/cli/features/measure_locality.py`` for which family the stage actually runs today, and
    ``docs/locality_measures.md`` for why that choice has moved between families over time.
    """

    def _perturb(self, series: np.ndarray, keep_patches: Sequence[int]) -> np.ndarray:
        out = np.asarray(series, dtype=np.float32).copy()
        n_patches = len(out) // self.patch_size
        keep = {int(p) for p in keep_patches}

        movable = [
            p for p in range(n_patches) if p not in keep and np.isfinite(out[patch_slice(p, self.patch_size)]).all()
        ]
        if len(movable) < 2:
            return out

        # Place a random permutation of the movable patches back into their positions.
        sources = list(movable)
        self.rng.shuffle(sources)
        original = out.copy()
        for dst, src in zip(movable, sources, strict=True):
            out[patch_slice(dst, self.patch_size)] = original[patch_slice(src, self.patch_size)]
        return out


def patch_distance_strength(
    signal_len: int,
    keep_patches: Sequence[int],
    patch_size: int,
    *,
    temperature: float = 1.0,
) -> np.ndarray:
    """Per-sample soft modulation strength based on distance from the kept patches.

    Returns a value per sample that is ``0`` inside any kept patch and rises smoothly
    toward ``1`` with distance from the nearest kept patch, shaped by ``tanh``. Distance
    is measured from the nearest kept-patch edge and normalized by ``patch_size``; larger
    ``temperature`` makes the ramp steeper. With no kept patches the strength is all ones.

    This is used to regulate how strongly an injected signal perturbs the context: the
    kept (e.g. firing) patches are left untouched while surrounding samples are perturbed
    more the further they sit from those patches.

    Args:
        signal_len: Number of samples in the signal.
        keep_patches: Indices of fixed-size patches to leave unperturbed (strength 0).
        patch_size: Number of samples per patch.
        temperature: Steepness of the ``tanh`` ramp; higher saturates faster.

    Returns:
        Array of shape ``(signal_len,)`` with values in ``[0, 1)``.
    """
    # This is a pure function of its arguments, and there are only as many distinct
    # ``keep_patches`` values per run as there are patches (one per firing-token position,
    # times the handful of hops) -- while it is called once per (pair, hop). Caching the
    # expensive per-kept-patch loop below turns that from O(pairs * hops) into O(patches *
    # hops); ``.copy()`` on return keeps every caller's read-only use safe against the cached
    # array being aliased across calls.
    return _patch_distance_strength_cached(
        int(signal_len), tuple(int(p) for p in keep_patches), int(patch_size), float(temperature)
    ).copy()


@lru_cache(maxsize=4096)
def _patch_distance_strength_cached(
    signal_len: int, keep_patches: tuple[int, ...], patch_size: int, temperature: float
) -> np.ndarray:
    sample_idx = np.arange(signal_len)
    strength = np.ones(signal_len)
    for p in keep_patches:
        center = (p + 0.5) * patch_size
        distance = np.abs(sample_idx - center) - patch_size / 2  # zero at patch edges
        distance = distance.clip(min=0)  # zero inside the patch, positive outside
        strength = np.minimum(strength, np.tanh(distance / patch_size * temperature))
    return strength


CHANNELS = ("additive", "multiplicative")
PRIMITIVES = ("sine", "smooth-noise", "noise")
# Bump whenever the perturbation's semantics change while its knob values stay the same, so
# cached results keyed on those knobs can still tell they were produced under old semantics.
PERTURBATION_RECIPE_REVISION = 2
Mode = str  # one or more PRIMITIVES joined by "-and-", e.g. "sine", "smooth-noise-and-noise"


class ModulationAndNoise(Perturbation):
    """Inject patch-distance-regulated curves additively and/or multiplicatively.

    Instead of shuffling context like :class:`PermutePatches`, this builds modulation
    curves whose influence is gated by :func:`patch_distance_strength` -- zero on the kept
    patches and ramping up with distance from them -- and combines them with the series.
    Two independent channels are applied together::

        out = series * (1 + multiplicative_modulation) + additive_modulation

    Each channel is configured by a ``mode`` (or ``None`` to disable it). A mode is one or
    more *primitives* joined by ``"-and-"`` whose curves are summed; the primitives are:

    - ``"sine"``: a deterministic sine, amplitude ``amplitude_frac`` on the multiplicative
      channel or ``amplitude_frac * nanstd(series)`` on the additive one.
    - ``"smooth-noise"``: Gaussian white noise low-pass filtered with
      ``scipy.ndimage.gaussian_filter1d``, scaled to the same amplitude.
    - ``"noise"``: white noise, amplitude ``noise_frac`` on the multiplicative channel or
      ``noise_frac * nanstd(series)`` on the additive one.

    So e.g. ``multiplicative="sine-and-noise"`` modulates the series by a sine plus a bit
    of noise, while ``additive="noise"`` simply adds low white noise. The same primitive
    implementations are shared by both channels. Because every modulation is zero on the
    kept patches (the multiplicative factor is therefore 1 there), the kept (firing)
    patches are returned unchanged, isolating the feature's dependence on a perturbed
    context.

    A channel's regulated modulation is exposed via :meth:`modulation` for
    inspection/plotting. Random primitives draw fresh noise on every call, so a
    ``modulation`` call and a ``__call__`` are separate realizations.
    """

    def __init__(
        self,
        patch_size: int,
        *,
        additive: Mode | None = None,
        multiplicative: Mode | None = "sine",
        amplitude_frac: float = 1.0,
        period: int | None = None,
        smoothing_sigma: float | None = None,
        temperature: float = 1.0,
        noise_frac: float = 0.1,
        rng: np.random.Generator | None = None,
    ):
        """Construct the perturbation.

        Args:
            patch_size: Number of samples per patch (e.g. the model's input patch size).
            additive: Mode for the additive channel, or ``None`` to disable it.
            multiplicative: Mode for the multiplicative channel, or ``None`` to disable it.
            amplitude_frac: Amplitude of the ``"sine"``/``"smooth-noise"`` primitives -- a
                dimensionless relative factor on the multiplicative channel, or a fraction
                of ``nanstd(series)`` on the additive one.
            period: Sine period in samples; defaults to ``patch_size * 2``.
            smoothing_sigma: ``gaussian_filter1d`` sigma for ``"smooth-noise"``; defaults
                to ``patch_size``.
            temperature: Steepness of the distance ramp (see
                :func:`patch_distance_strength`).
            noise_frac: Amplitude of the ``"noise"`` primitive -- a dimensionless relative
                factor on the multiplicative channel, or a fraction of ``nanstd(series)`` on
                the additive one.
            rng: Random generator for the noise primitives; defaults to a fresh one.

        Raises:
            ValueError: If ``patch_size`` is not positive or a mode names an unknown
                primitive.
        """
        super().__init__(patch_size, rng)
        self.additive = self._validate_mode(additive)
        self.multiplicative = self._validate_mode(multiplicative)
        self.amplitude_frac = amplitude_frac
        self.period = period if period is not None else patch_size * 2
        self.smoothing_sigma = smoothing_sigma if smoothing_sigma is not None else patch_size
        self.temperature = temperature
        self.noise_frac = noise_frac

    @staticmethod
    def _validate_mode(mode: Mode | None) -> Mode | None:
        if mode is None:
            return None
        unknown = [p for p in mode.split("-and-") if p not in PRIMITIVES]
        if unknown:
            raise ValueError(f"mode {mode!r} names unknown primitive(s): {unknown}; choose from {PRIMITIVES}")
        return mode

    def _curve(self, mode: Mode, n: int, scale: float) -> np.ndarray:
        """Build the ungated curve for ``mode`` (sum of its primitives)."""
        curve = np.zeros(n, dtype=np.float64)
        for primitive in mode.split("-and-"):
            match primitive:
                case "sine":
                    curve += self.amplitude_frac * scale * np.sin(2 * np.pi * np.arange(n) / self.period)
                case "smooth-noise":
                    smoothed = gaussian_filter1d(self.rng.standard_normal(n), sigma=self.smoothing_sigma)
                    smoothed_std = smoothed.std()
                    curve += self.amplitude_frac * scale * (smoothed / smoothed_std if smoothed_std > 0 else smoothed)
                case _:  # noise
                    curve += self.noise_frac * scale * self.rng.standard_normal(n)
        return curve

    def modulation(
        self, series: np.ndarray, keep_patches: Sequence[int], *, channel: str = "multiplicative"
    ) -> np.ndarray:
        """Return a channel's regulated modulation for ``series``.

        This is the channel's mode curve scaled by :func:`patch_distance_strength`, i.e.
        zero on the kept patches and ramping up with distance from them. Returns zeros if
        the channel is disabled (its mode is ``None``).

        Args:
            series: 1D series the modulation is built for (NaNs allowed; used only for its
                length and standard deviation).
            keep_patches: Patch indices to leave unperturbed.
            channel: Which channel to read -- ``"additive"`` or ``"multiplicative"``.

        Returns:
            A new array of the same shape as ``series``.
        """
        series = np.asarray(series, dtype=np.float32)
        strength = patch_distance_strength(len(series), keep_patches, self.patch_size, temperature=self.temperature)
        return self._channel_modulation(series, strength, channel)

    def _channel_modulation(self, series: np.ndarray, strength: np.ndarray, channel: str) -> np.ndarray:
        """:meth:`modulation`'s body, given an already-computed ``strength`` ramp.

        ``strength`` depends only on ``series``' length, ``keep_patches`` and ``self`` --
        never on which channel is being read -- so :meth:`_perturb` computes it once and
        passes it to both channels instead of paying for :func:`patch_distance_strength`
        twice per call.
        """
        if channel not in CHANNELS:
            raise ValueError(f"unknown channel: {channel!r}; choose from {CHANNELS}")
        mode = getattr(self, channel)
        if mode is None:
            return np.zeros(len(series), dtype=np.float32)
        # Additive is in the series' own units and must scale with its spread; multiplicative
        # is already a relative factor, so scaling it by std would confound strength with units.
        # An all-NaN series has no spread (and nothing to perturb): scale 0, without the
        # "Degrees of freedom <= 0" warning np.nanstd would raise once per such hit.
        if channel == "multiplicative":
            scale = 1.0
        else:
            finite = series[np.isfinite(series)]
            scale = float(finite.std()) if finite.size else 0.0
        return (strength * self._curve(mode, len(series), scale)).astype(np.float32)

    def _perturb(self, series: np.ndarray, keep_patches: Sequence[int]) -> np.ndarray:
        series = np.asarray(series, dtype=np.float32)
        strength = patch_distance_strength(len(series), keep_patches, self.patch_size, temperature=self.temperature)
        out = series
        if self.multiplicative is not None:
            # Factor is 1 on kept patches (modulation == 0), leaving them unchanged.
            out = out * (1.0 + self._channel_modulation(series, strength, "multiplicative"))
        if self.additive is not None:
            out = out + self._channel_modulation(series, strength, "additive")
        return out.astype(np.float32)

    def describe(self) -> dict[str, object]:
        return {
            **super().describe(),
            "additive": self.additive,
            "multiplicative": self.multiplicative,
            "amplitude_frac": self.amplitude_frac,
            "period": self.period,
            "smoothing_sigma": self.smoothing_sigma,
            "temperature": self.temperature,
            "noise_frac": self.noise_frac,
        }


class MixturePerturbation(Perturbation):
    """Sample *which* perturbation to apply on every call, then apply it unchanged.

    The component perturbations already draw a fresh realization per call; this only
    changes the distribution those draws come from. Each returned series is therefore a
    pure sample from exactly one component (e.g. a plain patch permutation *or* a plain
    modulation), never a blend of several -- ``weights`` gives the mixing proportions.
    The default 50/50 shuffle-vs-modulation mixture is the compromise between the two
    families: half of a feature's perturbed copies scramble its context while preserving
    the value distribution, half distort it while preserving temporal order.

    Because each copy is still a single Bernoulli trial, the binomial locality test is
    unaffected -- only the meaning of the alternative hypothesis changes.
    """

    def __init__(
        self,
        perturbations: Sequence[Perturbation],
        patch_size: int,
        *,
        weights: Sequence[float] | None = None,
        rng: np.random.Generator | None = None,
    ):
        """Construct the mixture.

        Args:
            perturbations: Component perturbations to sample from (at least one).
            patch_size: Number of samples per patch (e.g. the model's input patch size).
            weights: Sampling probabilities, normalized to sum to 1; defaults to uniform.
            rng: Random generator used to pick the component; defaults to a fresh one.

        Raises:
            ValueError: If no perturbation is given, if ``weights`` has a different
                length, or if the weights are negative or sum to zero.
        """
        super().__init__(patch_size, rng)
        if not len(perturbations):
            raise ValueError("perturbations must not be empty")
        self.perturbations = list(perturbations)
        if weights is None:
            weights_array = np.ones(len(self.perturbations), dtype=np.float64)
        else:
            if len(weights) != len(self.perturbations):
                raise ValueError(
                    f"weights has length {len(weights)} but there are {len(self.perturbations)} perturbations"
                )
            weights_array = np.asarray(weights, dtype=np.float64)
            if (weights_array < 0).any():
                raise ValueError("weights must be non-negative")
        total = weights_array.sum()
        if total <= 0:
            raise ValueError("weights must sum to a positive value")
        self.weights = weights_array / total

    def _components(self) -> Sequence[Perturbation]:
        return self.perturbations

    def _perturb(self, series: np.ndarray, keep_patches: Sequence[int]) -> np.ndarray:
        choice = int(self.rng.choice(len(self.perturbations), p=self.weights))
        # The component's own _perturb, so this mixture's moment correction runs once at
        # the top rather than once per component and again here.
        return self.perturbations[choice]._perturb(series, keep_patches)

    def describe(self) -> dict[str, object]:
        return {
            **super().describe(),
            "weights": [float(weight) for weight in self.weights],
            "components": [perturbation.describe() for perturbation in self.perturbations],
        }


def build_perturbation(
    family: str,
    *,
    patch_size: int,
    rng: np.random.Generator,
    amplitude_frac: float = 1.0,
    temperature: float = 1.0,
    noise_frac: float = 0.1,
    shuffle_weight: float = 0.5,
) -> Perturbation:
    """Build the perturbation named by ``family``, the one place that mapping lives.

    Both the shipping locality stage and the comparison study go through this, so neither
    imports the other and editing one recipe cannot silently move the other's numbers.
    The channel structure of ``"modulation"`` is fixed here (a distance-ramped sine plus
    smooth and white noise); only its strength parameters are arguments.

    Args:
        family: One of :data:`PERTURBATION_FAMILIES`.
        patch_size: Number of samples per patch (the model's input patch size).
        rng: Generator the perturbation draws from -- key it with :func:`perturbation_key`.
        amplitude_frac: Modulation amplitude -- dimensionless on the multiplicative channel,
            a fraction of the series' std on the additive one.
        temperature: Steepness of the modulation's distance ramp.
        noise_frac: Modulation white-noise amplitude, scaled per channel like
            ``amplitude_frac``.
        shuffle_weight: For ``"hybrid"``, the share of copies drawn from the shuffle.

    Raises:
        ValueError: If ``family`` is not a perturbation family.
    """
    if family not in PERTURBATION_FAMILIES:
        raise ValueError(f"unknown perturbation family {family!r}; choose from {PERTURBATION_FAMILIES}")

    def modulation() -> ModulationAndNoise:
        return ModulationAndNoise(
            patch_size,
            multiplicative="sine",
            additive="smooth-noise-and-noise",
            amplitude_frac=amplitude_frac,
            temperature=temperature,
            noise_frac=noise_frac,
            rng=rng,
        )

    match family:
        case "shuffle":
            return PermutePatches(patch_size, rng=rng)
        case "modulation":
            return modulation()
        case _:  # hybrid
            return MixturePerturbation(
                [PermutePatches(patch_size, rng=rng), modulation()],
                patch_size,
                weights=[shuffle_weight, 1.0 - shuffle_weight],
                rng=rng,
            )
