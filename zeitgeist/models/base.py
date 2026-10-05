"""Model-agnostic adapter interface for the time-series foundation models this repo probes.

Every pipeline stage that touches a model goes through a :class:`ModelAdapter`. It hides the
five loading APIs, the five per-layer module layouts, the five layer-output types and the five
shapes a quantile forecast comes back in, and it states the facts downstream code needs --
patch size, token grid, trailing structural tokens, normalization -- as *class-level* constants
so they can be read (and tested) without loading any weights.

The token grid every adapter promises::

    [ ctx_patch_0 ... ctx_patch_{T-1},  <n_special structural tokens> ]

The ``n_special`` trailing tokens carry no time-series content (Chronos' ``[REG]`` and output
patch, TimesFM's horizon patches, TiRex's future patches; FlowState has none) and are dropped
by :class:`zeitgeist.saes.capture.ActivationCapture` before anything downstream sees them. Context
token ``k`` covers samples ``[k * patch_size, (k + 1) * patch_size)`` of the *grid* the model
actually patched, which is what :meth:`token_valid_mask` and :meth:`grid_length` describe --
see :mod:`zeitgeist.models.tirex2` for the one model whose grid is wider than its input.
"""

import contextlib
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar

import torch

from zeitgeist.paths import INPUT_BLOCK_SUFFIX

#: The quantile levels every model in the registry was trained on, and the levels the pipeline
#: asks for by default.
DEFAULT_QUANTILE_LEVELS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class EarlyStop(Exception):
    """Raised inside a capture hook to abort a forward pass once every key has been captured.

    Caught by :meth:`ModelAdapter.encode`, which is the only place a capture-only forward pass
    is started -- so no model's forward has to be monkeypatched to make early stopping work.
    """

    def __init__(self, hidden_states: torch.Tensor | None = None):
        super().__init__("activation capture complete")
        self.hidden_states = hidden_states


class ModelAdapter(ABC):
    """One time-series foundation model, behind the interface the pipeline speaks.

    Subclasses declare the class-level constants below and implement six hooks:
    :meth:`_from_pretrained`, :attr:`_layers`, :meth:`hidden_from_output`, :meth:`with_hidden`,
    :meth:`_forward_for_capture` and :meth:`predict_quantiles` -- plus :meth:`hidden_from_input`
    and its inverse :meth:`with_input_hidden` where block 0's input is not a plain
    ``(batch, tokens, d_model)`` tensor.
    """

    #: Short slug used in paths (``data/<name>/``) and checkpoint directory names.
    name: ClassVar[str]
    #: Human-readable model name for figures and reports.
    display_name: ClassVar[str]
    #: HuggingFace id loaded when the caller does not name one.
    default_model_id: ClassVar[str]
    #: HuggingFace id prefix that resolves to this adapter (longest prefix wins), so a size
    #: variant or a fine-tune keeping the family prefix needs no new entry.
    hf_prefix: ClassVar[str]
    #: The early / mid / late block indices (0-based) the fleet trains its baseline SAEs on.
    default_blocks: ClassVar[tuple[int, int, int]]
    #: Samples per token. ``1`` means the model is pointwise (no patching).
    patch_size: ClassVar[int]
    #: Longest context the model looks at; longer inputs are truncated to the last this many.
    context_length: ClassVar[int]
    #: Residual-stream width, i.e. the SAE's ``d_in``.
    d_model: ClassVar[int]
    #: Number of hookable per-layer blocks.
    n_layers: ClassVar[int]
    #: Trailing structural (non-data) tokens in a capture.
    n_special: ClassVar[int]
    #: How the model normalizes its input, in one phrase (reported by ``features analyze``).
    normalization: ClassVar[str]
    #: Inference dtype that is both correct and fast for this model on the hardware here.
    default_dtype: ClassVar[torch.dtype] = torch.float32
    #: The model's forward breaks in any other dtype (see the adapter's docstring); ``load``
    #: refuses one up front rather than crash, or corrupt the output, mid-forward.
    float32_only: ClassVar[bool] = False
    #: Activation-key prefix: ``encoder_block`` for the three Chronos encoders, ``block`` otherwise.
    layer_key_prefix: ClassVar[str] = "block"
    #: Activation keys, one per block's *output*. Class-level, so a test needs no weights.
    layer_keys: ClassVar[list[str]] = []
    #: Activation key of the residual stream *entering* block 0 -- the embedded input, "layer 0"
    #: (``<prefix>_input``; see :func:`zeitgeist.paths.layer_of_block_key`).
    input_key: ClassVar[str]
    #: Every key a capture accepts: :attr:`input_key`, then :attr:`layer_keys` in depth order.
    capture_keys: ClassVar[list[str]] = []
    #: Quantile levels the model's own head emits, ascending.
    native_quantile_levels: ClassVar[tuple[float, ...]] = DEFAULT_QUANTILE_LEVELS
    #: Forecast horizon the activation dump stores as ``model_output`` (the model's own output
    #: patch where it has one).
    output_patch_size: ClassVar[int]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        n_layers = getattr(cls, "n_layers", None)
        if n_layers:
            cls.layer_keys = [f"{cls.layer_key_prefix}_{index}" for index in range(int(n_layers))]
            cls.input_key = f"{cls.layer_key_prefix}_{INPUT_BLOCK_SUFFIX}"
            cls.capture_keys = [cls.input_key, *cls.layer_keys]

    def __init__(self, model: torch.nn.Module, model_id: str, device: str | torch.device = "cpu"):
        self.model = model
        self.model_id = str(model_id)
        self.device = torch.device(device)
        #: Set by :meth:`encode` before the forward pass; read by the capture to NaN out the
        #: tokens whose input patch holds no observed sample.
        self.last_token_valid_mask: torch.Tensor | None = None

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(
        cls,
        model_id: str | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
    ) -> "ModelAdapter":
        """Load the model's weights and return an adapter on ``device``.

        ``model_id=None`` loads :attr:`default_model_id`; ``dtype=None`` casts the weights to
        :attr:`default_dtype` (see :meth:`_weights_dtype` for the one adapter that differs).
        """
        if cls.float32_only and dtype not in (None, torch.float32):
            raise ValueError(f"{cls.name} must run in float32 (see its module docstring), got {dtype}")
        adapter = cls._from_pretrained(model_id or cls.default_model_id, device=device, dtype=dtype)
        adapter._check_config()
        return adapter.to(device, cls._weights_dtype(dtype))

    @classmethod
    @abstractmethod
    def _from_pretrained(
        cls, model_id: str, *, device: str | torch.device, dtype: torch.dtype | None
    ) -> "ModelAdapter":
        """Load the weights for ``model_id`` and wrap them; :meth:`load` checks, moves and casts after.

        Most adapters load on CPU and ignore ``device``/``dtype``; they are passed for the few
        whose loader must know them up front.
        """

    @classmethod
    def _weights_dtype(cls, dtype: torch.dtype | None) -> torch.dtype:
        """The dtype :meth:`load` casts the weights to for a requested ``dtype``."""
        return dtype if dtype is not None else cls.default_dtype

    def _check_config(self) -> None:
        """Refuse a checkpoint whose architecture differs from this class' constants (none by default).

        Adapters that can read their facts off the loaded config override this with
        :meth:`_require_config`.
        """
        return

    def _require_config(self, declared: dict[str, Any], actual: dict[str, Any], hint: str | None = None) -> None:
        """Raise unless the loaded checkpoint's ``actual`` facts equal what this class ``declared``."""
        if actual != declared:
            hint = hint or (
                f"Point this adapter at {self.default_model_id!r}, or add the checkpoint as its own adapter."
            )
            raise RuntimeError(
                f"{self.name}: checkpoint {self.model_id} is {actual}; this adapter declares {declared}. {hint}"
            )

    def to(self, device: str | torch.device, dtype: torch.dtype | None = None) -> "ModelAdapter":
        """Move (and optionally cast) the model, in place. Returns ``self`` for chaining."""
        self.model.to(device)
        if dtype is not None:
            self.model.to(dtype=dtype)
        self.device = torch.device(device)
        return self

    def eval(self) -> "ModelAdapter":
        """Put the model in eval mode and freeze its parameters. Returns ``self``."""
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        return self

    # ------------------------------------------------------------------- layers

    @property
    @abstractmethod
    def _layers(self) -> Sequence[torch.nn.Module]:
        """The per-layer modules, in depth order, one per entry of :attr:`layer_keys`."""

    def layer_module(self, key: str) -> torch.nn.Module:
        """The module whose forward output is the activation stored under ``key``.

        :attr:`input_key` has no such module -- it is the *input* of :meth:`input_module` -- so it
        is refused here; :class:`~zeitgeist.saes.capture.ActivationCapture` hooks it separately.
        """
        if key == self.input_key:
            raise KeyError(f"{self.name}: {key!r} is block 0's input, not a module output; see input_module()")
        try:
            index = self.layer_keys.index(key)
        except ValueError:
            raise KeyError(
                f"{self.name}: unknown activation key {key!r}; expected {self.input_key!r} or one of "
                f"{self.layer_keys[0]!r}..{self.layer_keys[-1]!r}"
            ) from None
        return self._layers[index]

    def input_module(self) -> torch.nn.Module:
        """The module whose forward *input* is the :attr:`input_key` activation: block 0.

        Adapters whose block 0 receives something other than the residual stream the later
        blocks read and write override this to raise ``NotImplementedError``, rather than let a
        capture record, or a splice rewrite, the wrong tensor.
        """
        return self._layers[0]

    def hidden_from_input(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> torch.Tensor:
        """The ``(batch, tokens, d_model)`` hidden state among block 0's forward arguments.

        Laid out exactly like :meth:`hidden_from_output` lays out a block's output, structural
        tokens included, so the input key's tokens line up with every other key's. The default
        reads a plain ``(batch, tokens, d_model)`` tensor passed first, positionally or as
        ``hidden_states``.
        """
        hidden = args[0] if args else kwargs["hidden_states"]
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
            raise ValueError(f"{self.name}: expected block 0's input to be a 3-D tensor, got {type(hidden).__name__}")
        return hidden

    def with_input_hidden(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], hidden: torch.Tensor
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Block 0's ``(args, kwargs)`` with the hidden state replaced by ``hidden``.

        The inverse of :meth:`hidden_from_input`: ``hidden`` is in that method's
        ``(batch, tokens, d_model)`` layout and goes back where, and how, it was read from, so
        ``with_input_hidden(args, kwargs, hidden_from_input(args, kwargs))`` reproduces the
        arguments. What a forward pre-hook returns to splice into the model input. The default
        replaces the first positional argument, or the ``hidden_states`` keyword.
        """
        if args:
            return (hidden, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": hidden}

    @abstractmethod
    def hidden_from_output(self, output: Any) -> torch.Tensor:
        """The ``(batch, tokens, d_model)`` hidden state inside a layer module's output."""

    @abstractmethod
    def with_hidden(self, output: Any, hidden: torch.Tensor) -> Any:
        """``output`` with its hidden state replaced by ``hidden``, same type as ``output``."""

    # -------------------------------------------------------------- token grids

    def grid_length(self, data_size: int) -> int:
        """Samples the token grid covers for an input of ``data_size`` samples.

        The default is the input truncated to :attr:`context_length` and rounded up to a whole
        number of patches: the model left-pads the remainder itself. Models whose grid is a
        fixed width regardless of the input (TiRex) override this.
        """
        return self.context_tokens(data_size) * self.patch_size

    def context_tokens(self, data_size: int) -> int:
        """Non-special tokens a capture produces for an input of ``data_size`` samples."""
        effective = min(int(data_size), self.context_length)
        return -(-effective // self.patch_size)

    def n_tokens(self, data_size: int) -> int:
        """Token axis width of a raw capture (context tokens plus the structural ones)."""
        return self.context_tokens(data_size) + self.n_special

    def n_special_for(self, prediction_length: int) -> int:
        """Trailing structural tokens in every forward pass of ``predict_quantiles(..., prediction_length)``.

        This is what a hook that splices into a live forecast must skip. The default is the
        fixed grid: the same :attr:`n_special` as a capture, whatever the horizon (however many
        steps a rollout takes). Adapters whose forecast appends horizon-sized placeholder
        tokens override it, and raise where a rollout would give successive passes different
        tails.
        """
        return self.n_special

    def token_valid_mask(self, context: torch.Tensor) -> torch.Tensor:
        """``(batch, context_tokens)`` bool: does this token's input patch hold a real sample?

        False for the tokens a model's own left-padding invents (and for a wholly missing patch
        of a real series). The capture NaNs those rows out, so no stage downstream trains on,
        indexes or reports a token that saw nothing.
        """
        if context.ndim != 2:
            raise ValueError(f"context must be (batch, length), got {tuple(context.shape)}")
        batch, length = context.shape
        finite = torch.isfinite(context[:, -min(length, self.context_length) :])
        grid = self.grid_length(length)
        pad = grid - finite.shape[1]
        if pad > 0:
            finite = torch.cat([torch.zeros(batch, pad, dtype=torch.bool, device=finite.device), finite], dim=1)
        elif pad < 0:
            finite = finite[:, -grid:]
        return finite.reshape(batch, grid // self.patch_size, self.patch_size).any(dim=-1)

    # ------------------------------------------------------------------ forward

    @abstractmethod
    def _forward_for_capture(self, context: torch.Tensor) -> None:
        """Run the model far enough that every per-layer hook fires, on ``(batch, length)``."""

    def encode(self, context: torch.Tensor) -> None:
        """Run the model over ``context`` so that every registered layer hook fires.

        ``context`` is ``(batch, length)`` float32 with NaN for missing samples. Nothing is
        returned: the activations are what the caller is after, and they arrive through
        :class:`zeitgeist.saes.capture.ActivationCapture`. Deliberately *not* wrapped in
        ``torch.no_grad()`` -- input maximization differentiates through this -- so callers
        that do not need gradients wrap it themselves.
        """
        self.last_token_valid_mask = self.token_valid_mask(context)
        # An early-stopping capture aborts the forward pass from inside its hook; there is
        # nothing left to do with the exception once every requested key has been captured.
        with contextlib.suppress(EarlyStop):
            self._forward_for_capture(context)

    @abstractmethod
    def predict_quantiles(
        self,
        context: torch.Tensor,
        prediction_length: int,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantile forecast for a ``(batch, length)`` context.

        Returns ``(quantiles (batch, prediction_length, n_levels), mean (batch,
        prediction_length))``. ``mean`` is the median quantile for every model here.
        """

    # ------------------------------------------------------------------ helpers

    def _window(self, context: torch.Tensor) -> torch.Tensor:
        """The last :attr:`context_length` samples of ``context``, float32 on this device."""
        return context[:, -self.context_length :].to(device=self.device, dtype=torch.float32)

    def _zero_filled(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(values, observed)`` on this device: NaN replaced by 0, and a bool is-finite mask.

        For the models that take missing samples as a separate mask: a NaN left in the values
        would poison their scalers (``0 * nan == nan``) even where the mask discards it.
        """
        values = self._window(context)
        observed = torch.isfinite(values)
        return torch.where(observed, values, torch.zeros((), dtype=values.dtype, device=values.device)), observed

    def _select_quantiles(self, native: torch.Tensor, quantile_levels: Sequence[float]) -> torch.Tensor:
        """Pick/interpolate ``(..., n_native)`` predictions onto ``quantile_levels``."""
        levels = [float(level) for level in quantile_levels]
        native_levels = list(self.native_quantile_levels)
        if levels == native_levels:
            return native
        if set(levels).issubset(native_levels):
            return native[..., [native_levels.index(level) for level in levels]]
        columns = []
        for level in levels:
            high = min(max(sum(bound < level for bound in native_levels), 1), len(native_levels) - 1)
            low = high - 1
            span = native_levels[high] - native_levels[low]
            weight = min(max((level - native_levels[low]) / span, 0.0), 1.0)
            columns.append((1.0 - weight) * native[..., low] + weight * native[..., high])
        return torch.stack(columns, dim=-1)

    def _median_of(self, quantiles: torch.Tensor, quantile_levels: Sequence[float]) -> torch.Tensor:
        """The 0.5 column of ``(batch, horizon, n_levels)``, or the middle one if 0.5 is absent."""
        levels = [float(level) for level in quantile_levels]
        index = levels.index(0.5) if 0.5 in levels else len(levels) // 2
        return quantiles[..., index]

    def describe(self) -> dict[str, Any]:
        """The model facts worth recording next to a result, as plain JSON-able values."""
        return {
            "model_name": self.name,
            "model_id": self.model_id,
            "patch_size": self.patch_size,
            "context_length": self.context_length,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_special": self.n_special,
            "normalization": self.normalization,
        }

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model_id={self.model_id!r}, device={str(self.device)!r})"


# Per model, the trailing structural tokens of a capture (``n_special``):
#
# - Chronos-2 (and chronos2_synth, the same architecture): ``[REG]`` + one output patch per
#   ``num_output_patches`` (2 at the capture horizon).
# - Chronos-Bolt: ``[REG]`` only -- its decoder emits the whole horizon at once.
# - TimesFM-3: the horizon patches ``decode`` appends (2 at the capture horizon).
# - TiRex-2: the 10 future patches (``future_len`` 320 / patch 32).
# - TiRex: none. FlowState: none in a capture; a forecast masks ``horizon - 6`` trailing steps.
# - Toto-2: the CPM horizon patches its ``forecast`` appends (1 at the capture horizon).
# - TTM-R3: 52 tokens -- 16 FFT-bin, 5 register and 31 coarser multi-scale patches, which the
#   underlying model actually emits *before* the context patches; the adapter rolls the token
#   axis so they land here, at the tail, like everyone else's.
# - t0-beta: the withheld forecast patches (1 at the capture horizon).
#
# ``n_special`` is the capture-horizon count; a forecast of another horizon can have a different
# tail (Chronos-2, TimesFM-3, FlowState, Toto-2 and t0 grow it with the horizon, the other grids
# are fixed), which is :meth:`ModelAdapter.n_special_for`.

# Chronos-2's count, and the fallback for an activation corpus dumped before the dump recorded
# an ``n_special`` attribute (every such file is Chronos-2 with num_output_patches == 1).
# legacy: retire with zeitgeist.data.hdf5.read_store_n_special, once those corpora are re-dumped.
CHRONOS2_NUM_SPECIAL_TOKENS = 2
