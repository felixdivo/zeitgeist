"""Forward-hook activation capture over a :class:`~zeitgeist.models.base.ModelAdapter`.

Everything here is model-agnostic: the adapter says which module carries which activation key,
how to read a hidden state out of that module's output, how to put one back, and how to run the
model far enough that every hook fires.
"""

from collections import defaultdict
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np
import torch
from sae_lens import SAE
from tqdm.auto import tqdm

from zeitgeist.io.checkpoints import infer_sae_dims
from zeitgeist.models import EarlyStop, ModelAdapter


class ActivationCapture:
    """Registers forward hooks on a model's per-layer modules to capture their activations.

    Every key in ``adapter.capture_keys`` can be captured: each block's output, and the input key
    (``<prefix>_input``, layer 0) -- the residual stream entering block 0, read by a forward
    *pre*-hook on that block and laid out (and trimmed, and NaN-masked) exactly like the others.

    When ``keys`` is given and ``stop_early=True``, the forward pass is aborted as soon as
    every key has been captured in the current pass (the hook raises
    :class:`~zeitgeist.models.base.EarlyStop`, which :meth:`ModelAdapter.encode` catches),
    skipping all later layers and saving their compute.

    By default captured tensors are detached and moved to CPU. Pass ``detach=False`` to store
    the live on-device tensors instead, keeping the autograd graph so gradients can flow back
    to the model input.

    Two clean-ups happen on every detached capture:

    - the model's trailing structural tokens (``adapter.n_special``) are dropped, unless
      ``drop_special_tokens=False`` (for inspecting a model's raw grid);
    - tokens whose input patch holds no observed sample are overwritten with NaN, from
      ``adapter.last_token_valid_mask`` (set by :meth:`ModelAdapter.encode`). That is what
      keeps a model's own left-padding -- TiRex pads every series to 2048 samples -- out of
      the corpus, since those activations are perfectly finite numbers about nothing.
    """

    def __init__(
        self,
        adapter: ModelAdapter,
        keys: set[str] | None = None,
        stop_early: bool = False,
        detach: bool = True,
        drop_special_tokens: bool = True,
    ):
        self.adapter = adapter
        self.captures: dict[str, list[torch.Tensor]] = defaultdict(list)
        self._hooks: list[Any] = []
        self._keys = keys
        self._stop_early = stop_early and keys is not None
        self._detach = detach
        self._drop_special_tokens = drop_special_tokens
        self._n_special = adapter.n_special if drop_special_tokens else 0
        # Per key: the validity mask the rows captured so far belong to, and how many rows of it
        # have arrived. A model whose forward splits the batch internally fires the hook several
        # times per encode, in input order, so each call takes the next window of the mask.
        self._mask_seen: dict[str, torch.Tensor | None] = {}
        self._rows_seen: dict[str, int] = {}

        # Validated before any hook is registered: a bad key must not leave hooks on the model.
        if keys is not None:
            unknown = sorted(set(keys) - set(adapter.capture_keys))
            if unknown:
                raise KeyError(f"{adapter.name}: no such activation key(s) {unknown}")
        try:
            for key in adapter.capture_keys:
                if keys is not None and key not in keys:
                    continue
                if key == adapter.input_key:
                    # Block 0's *input* -- the embedded series, before any block -- seen by a pre-hook.
                    hook = self._make_hook(key, lambda args, kwargs, output: adapter.hidden_from_input(args, kwargs))
                    handle = adapter.input_module().register_forward_pre_hook(hook, with_kwargs=True)
                else:
                    hook = self._make_hook(key, lambda args, kwargs, output: adapter.hidden_from_output(output))
                    handle = adapter.layer_module(key).register_forward_hook(hook, with_kwargs=True)
                self._hooks.append(handle)
        except BaseException:
            self.remove_hooks()
            raise

    def _make_hook(self, name: str, read_hidden):
        # One body for both hook kinds: torch calls a pre-hook as (module, args, kwargs) and a
        # forward hook as (module, args, kwargs, output); ``read_hidden`` finds the hidden state.
        def hook_fn(module, args, kwargs, output=None):
            hidden = read_hidden(args, kwargs, output)
            stored = hidden[:, : -self._n_special, :] if self._n_special > 0 else hidden
            offset = self._note_rows(name, int(stored.shape[0]))
            if self._detach:
                stored = self._blank_invalid_tokens(name, stored.detach().cpu(), offset)
            self.captures[name].append(stored)

            if self._stop_early and self._all_keys_complete(name):
                raise EarlyStop(hidden)

        return hook_fn

    def _note_rows(self, name: str, rows: int) -> int:
        """Record ``rows`` more captured series for ``name``; return their offset in the batch."""
        mask = self.adapter.last_token_valid_mask
        if self._mask_seen.get(name) is not mask:
            self._mask_seen[name] = mask
            self._rows_seen[name] = 0
        offset = int(self._rows_seen[name])
        self._rows_seen[name] = offset + int(rows)
        if mask is not None and offset + rows > int(mask.shape[0]):
            raise RuntimeError(
                f"Captured {offset + rows} rows at {name!r} for an encoded context of "
                f"{int(mask.shape[0])} series; the forward pass did not preserve the batch."
            )
        return offset

    def _all_keys_complete(self, name: str) -> bool:
        """Has every requested key now seen the whole encoded batch?

        Counted in *rows*, not hook calls: a model whose forward re-batches internally fires
        the hook once per sub-batch, and stopping after the first one would silently drop the
        rest of the batch.
        """
        if self._keys is None:
            return False
        reference = len(self.captures[name]) + 1  # this call's tensor is not appended yet
        if not all(len(self.captures[key]) + (key == name) == reference for key in self._keys):
            return False
        mask = self.adapter.last_token_valid_mask
        if mask is None:
            return True
        return all(self._rows_seen.get(key, 0) >= int(mask.shape[0]) for key in self._keys)

    def _blank_invalid_tokens(self, name: str, stored: torch.Tensor, offset: int) -> torch.Tensor:
        """NaN out the token rows whose input patch carried no observed sample."""
        mask = self.adapter.last_token_valid_mask
        if mask is None:
            return stored
        invalid = ~mask[offset : offset + int(stored.shape[0]), : stored.shape[1]].to(device=stored.device)
        if not bool(invalid.any()):
            return stored
        # `.cpu()` is a no-op for a CPU model, so the tensor may still alias the live one.
        stored = stored.clone()
        stored[:, : invalid.shape[1]][invalid] = float("nan")
        return stored

    def clear(self):
        self.captures.clear()
        self._mask_seen.clear()
        self._rows_seen.clear()

    def remove_hooks(self):
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove_hooks()


class SAEReconstructionHook:
    """Hook replacing a layer's hidden state with its SAE reconstruction.

    Every key in ``adapter.capture_keys`` can be spliced: a block's output through a forward hook
    on that block (:meth:`ModelAdapter.hidden_from_output` / :meth:`ModelAdapter.with_hidden`),
    and the input key (``<prefix>_input``, layer 0) through a forward *pre*-hook on block 0 that
    rewrites the block's arguments (:meth:`ModelAdapter.hidden_from_input` /
    :meth:`ModelAdapter.with_input_hidden`). Both run the one :meth:`_reconstruct`.

    Two kinds of position are passed through untouched rather than reconstructed: rows that
    are non-finite in the input (a NaN anywhere in the series), and the trailing ``n_special``
    structural tokens the SAE was never trained on. Everything else is replaced by
    ``sae.decode(sae.encode(...))``.

    Subclasses edit the latents by overriding :meth:`_transform_features`, which runs between
    encode and decode; the base implementation is the identity, i.e. plain reconstruction.
    """

    def __init__(self, adapter: ModelAdapter | None, activation_key: str, sae: SAE, n_special: int = 0):
        self.adapter = adapter
        # Trailing structural positions are tokens the SAE was never trained on; pass them
        # through unchanged instead of reconstructing them.
        self.n_special = int(n_special)
        self.activation_key = activation_key
        self.sae = sae
        self.handle = None
        self.hidden_states: list[torch.Tensor] = []
        self.features: list[torch.Tensor] = []
        self.reconstructions: list[torch.Tensor] = []

    def _transform_features(
        self,
        feature_acts: torch.Tensor,
        *,
        reconstruct_mask: torch.Tensor,
        batch: int,
        tokens: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Edit the latents between encode and decode. Identity here; subclasses may override.

        Args:
            feature_acts: Latents of the reconstructed rows only, shape ``(n_selected, d_sae)``.
            reconstruct_mask: Flat ``(batch * tokens,)`` mask selecting those rows.
            batch: Series in this forward pass.
            tokens: Token positions per series.
            device: Device of the hidden state being reconstructed.
        """
        return feature_acts

    def _reconstruct(self, hidden: torch.Tensor) -> torch.Tensor:
        """``hidden`` ``(batch, tokens, d_model)`` with every finite, non-structural row reconstructed."""
        if hidden is None:
            raise TypeError("Hidden is None")

        original_shape = hidden.shape
        flat_hidden = hidden.reshape(-1, original_shape[-1])
        batch, tokens = original_shape[0], original_shape[1]
        reconstruct_mask = torch.isfinite(flat_hidden).all(dim=-1)
        if self.n_special > 0:
            # Exclude the last n_special positions per series (structural tokens).
            special = torch.zeros(batch, tokens, dtype=torch.bool, device=hidden.device)
            special[:, tokens - self.n_special :] = True
            reconstruct_mask = reconstruct_mask & ~special.reshape(-1)
        reconstructed_flat = flat_hidden.clone()

        with torch.no_grad():
            sae_input: torch.Tensor = flat_hidden[reconstruct_mask].to(
                device=next(self.sae.parameters()).device,
                dtype=torch.float32,
            )
            feature_acts = self.sae.encode(sae_input)
            feature_acts = self._transform_features(
                feature_acts,
                reconstruct_mask=reconstruct_mask,
                batch=batch,
                tokens=tokens,
                device=hidden.device,
            )
            reconstructed = self.sae.decode(feature_acts)
            reconstructed_flat[reconstruct_mask] = reconstructed.to(
                device=hidden.device,
                dtype=hidden.dtype,
            )

        reconstructed_hidden = reconstructed_flat.reshape(original_shape)
        self.hidden_states.append(hidden.detach().cpu())
        self.features.append(feature_acts.detach().cpu())
        self.reconstructions.append(reconstructed_hidden.detach().cpu())
        return reconstructed_hidden

    def _hook(self, module, inputs, output):
        """Forward hook on a block: its output, hidden state reconstructed."""
        adapter = self._require_adapter()
        return adapter.with_hidden(output, self._reconstruct(adapter.hidden_from_output(output)))

    def _pre_hook(self, module, args, kwargs):
        """Forward pre-hook on block 0 (``with_kwargs=True``): its arguments, hidden state reconstructed."""
        adapter = self._require_adapter()
        return adapter.with_input_hidden(args, kwargs, self._reconstruct(adapter.hidden_from_input(args, kwargs)))

    def _require_adapter(self) -> ModelAdapter:
        if self.adapter is None:
            raise RuntimeError("SAEReconstructionHook needs an adapter to read/write hidden states")
        return self.adapter

    def clear(self) -> None:
        self.hidden_states.clear()
        self.features.clear()
        self.reconstructions.clear()

    def remove(self) -> None:
        if self.handle is not None:
            self.handle.remove()
            self.handle = None

    def __enter__(self):
        adapter = self._require_adapter()
        if self.activation_key == adapter.input_key:
            self.handle = adapter.input_module().register_forward_pre_hook(self._pre_hook, with_kwargs=True)
        else:
            self.handle = adapter.layer_module(self.activation_key).register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self.remove()


def normalize_activation_tokens(
    data_np: np.ndarray,
    target_tokens: int,
    *,
    name: str | None = None,
) -> np.ndarray:
    """Left-pad an activation tensor with NaN tokens so its token dim equals ``target_tokens``."""
    if data_np.ndim != 3:
        raise ValueError(f"Expected activation tensor with shape (batch, tokens, d_model), got {data_np.shape}")

    token_count = data_np.shape[1]
    if token_count == target_tokens:
        return data_np
    if token_count > target_tokens:
        label = name if name is not None else "activation"
        raise ValueError(f"Activation token count overflow for {label}: got {token_count}, target {target_tokens}")

    pad_tokens = target_tokens - token_count
    left_pad = np.full(
        (data_np.shape[0], pad_tokens, data_np.shape[2]),
        np.nan,
        dtype=data_np.dtype,
    )
    return np.concatenate([left_pad, data_np], axis=1)


def encode_series_ids(sae, act_ds: Any, series_ids: np.ndarray, device: str) -> np.ndarray:
    """Encode selected series ids into latent activations with shape (B, T, d_sae).

    ``act_ds`` is an :class:`~zeitgeist.data.hdf5.ActivationHDF5Store`'s ``act_ds``, which
    holds context-patch tokens only.
    """
    series_ids = np.asarray(series_ids, dtype=np.int64)
    _, d_sae = infer_sae_dims(sae)

    if series_ids.size == 0:
        return np.zeros((0, int(act_ds.shape[1]), int(d_sae)), dtype=np.float32)

    # h5py fancy indexing needs strictly increasing, duplicate-free indices; read the
    # sorted unique ids and broadcast back so the caller's order (and duplicates) survive.
    unique_ids, inverse = np.unique(series_ids, return_inverse=True)
    act_batch = np.asarray(act_ds[unique_ids], dtype=np.float32)[inverse]
    bsz, n_tokens, d_in_local = act_batch.shape
    x = torch.from_numpy(act_batch.reshape(bsz * n_tokens, d_in_local)).to(
        device=device,
        dtype=torch.float32,
    )
    with torch.no_grad():
        latent = sae.encode(x).detach().cpu().numpy().astype(np.float32)
    return latent.reshape(bsz, n_tokens, -1)


def iter_block_activations(
    signals: Sequence[np.ndarray] | np.ndarray,
    *,
    adapter: ModelAdapter,
    block_key: str,
    batch_size: int,
    n_tokens: int | None = None,
    detach: bool = True,
    desc: str | None = None,
) -> Iterator[tuple[int, torch.Tensor]]:
    """Run raw series through the model in batches, yielding ``(start, block activations)``.

    ``signals`` is a ``(n_series, length)`` array or a sequence of equal-length 1D arrays (NaNs
    allowed). Each batch of at most ``batch_size`` series goes through
    :meth:`ModelAdapter.encode` under :class:`ActivationCapture` with ``stop_early=True``, so
    every layer past ``block_key`` (and the decoder/quantile head) is skipped; ``start`` is the
    index of the batch's first series and the tensor is ``(n_batch, n_model_tokens, d_model)``.

    With ``n_tokens`` set, the batch must cover at least that many tokens and only the trailing
    ``n_tokens`` are kept: a model whose grid is wider than its input (TiRex pads every series
    to 2048 samples) right-aligns the series in that grid, and the leading padding tokens are
    already NaN-ed out by the capture. Left as ``None`` the model's whole grid is returned.

    ``detach=False`` keeps the captured tensors on the model's device (see
    :class:`ActivationCapture`). ``desc`` shows a tqdm bar over the batches; no bar without it.
    """
    for start in tqdm(range(0, len(signals), batch_size), desc=desc, disable=desc is None):
        chunk = signals[start : start + batch_size]
        context = torch.tensor(np.asarray(chunk, dtype=np.float32))
        with ActivationCapture(adapter, keys={block_key}, stop_early=True, detach=detach) as capture, torch.no_grad():
            adapter.encode(context)
        captured = capture.captures[block_key]
        block_act = captured[0] if len(captured) == 1 else torch.cat(captured, dim=0)
        n_batch, n_model_tokens, _ = block_act.shape
        if n_batch != len(chunk) or (n_tokens is not None and n_model_tokens < n_tokens):
            expected = f" of {n_tokens} tokens" if n_tokens is not None else ""
            raise RuntimeError(
                f"Captured {n_batch}x{n_model_tokens} tokens at {block_key!r} for a batch of "
                f"{len(chunk)} series{expected}; the model forward pass did not preserve the batch."
            )
        if n_tokens is not None and n_model_tokens > n_tokens:
            block_act = block_act[:, -n_tokens:]
        yield start, block_act


def iter_sae_latents(
    signals: Sequence[np.ndarray] | np.ndarray,
    *,
    adapter: ModelAdapter,
    sae: SAE,
    block_key: str,
    device: str,
    batch_size: int,
    n_tokens: int | None = None,
    desc: str | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """:func:`iter_block_activations`, each batch encoded through ``sae`` on ``device``.

    Yields ``(start, latents)`` with ``latents`` a ``(n_batch, n_tokens, d_sae)`` float32 array.
    """
    for start, block_act in iter_block_activations(
        signals, adapter=adapter, block_key=block_key, batch_size=batch_size, n_tokens=n_tokens, desc=desc
    ):
        n_batch, n_model_tokens, d_model = block_act.shape
        with torch.no_grad():
            flat = block_act.reshape(n_batch * n_model_tokens, d_model).to(device=device, dtype=torch.float32)
            latents = sae.encode(flat).reshape(n_batch, n_model_tokens, -1)
        yield start, latents.cpu().numpy().astype(np.float32)


def run_signals_through_sae(
    signals: Sequence[np.ndarray],
    *,
    adapter: ModelAdapter,
    sae: SAE,
    feature_ids: Sequence[int],
    firing_tokens: Sequence[int],
    block_key: str,
    device: str,
    batch_size: int = 256,
    show_progress: bool = False,
    return_pre_acts: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Run raw series through the model and read one SAE latent per series.

    Splits ``signals`` into chunks of at most ``batch_size`` model forward passes. For each
    signal ``i`` the block activation at token ``firing_tokens[i]`` is gathered *before* the
    SAE encode, so the SAE only ever runs on one row per series -- not the full per-token grid
    -- and only the needed scalars leave the GPU (never the full ``d_sae`` latent grid, and
    never the other tokens' activations at all).

    With ``return_pre_acts`` the latent's *pre-activation* (the encoder's output before
    the JumpReLU/top-k gate zeroes it) is returned alongside. Gated activations collapse
    to exactly 0 as soon as a latent drops below its threshold, which hides how close a
    perturbed input came to firing; the pre-activation stays continuous and is what makes
    locality measurable on latents that fire only marginally.

    Args:
        signals: Sequence of 1D float32 arrays of the same length. NaNs are allowed.
        adapter: Loaded :class:`~zeitgeist.models.base.ModelAdapter`.
        sae: Inference SAE.
        feature_ids: Per-signal SAE latent index to read.
        firing_tokens: Per-signal token index at which to read the latent.
        block_key: Activation capture key (e.g. ``"encoder_block_9"``).
        device: Torch device string for the SAE forward pass.
        batch_size: Maximum number of signals per model forward pass.
        show_progress: Show a tqdm bar over the model batches.
        return_pre_acts: Also return the pre-gate activations.

    Returns:
        Float32 array of shape ``(len(signals),)`` with the per-signal activations, or
        the pair ``(activations, pre_activations)`` if ``return_pre_acts`` is set.
    """
    feature_ids = np.asarray(feature_ids, dtype=np.int64)
    firing_tokens = np.asarray(firing_tokens, dtype=np.int64)
    if not (len(signals) == len(feature_ids) == len(firing_tokens)):
        raise ValueError("signals, feature_ids, and firing_tokens must have equal length")

    # ``hook_sae_acts_pre`` is an identity module every sae-lens architecture routes its
    # encoder output through, so a plain forward hook reads the pre-gate activations
    # without recomputing (or assuming) the encoder's algebra.
    captured_pre: list[torch.Tensor] = []
    pre_handle = (
        sae.hook_sae_acts_pre.register_forward_hook(lambda module, inputs, output: captured_pre.append(output))
        if return_pre_acts
        else None
    )

    chunks = []
    pre_chunks = []
    try:
        # Encode only as far as the SAE's block: ``stop_early`` skips every later layer,
        # and ``encode`` skips the decoder/quantile head entirely. Nothing downstream of
        # the captured block can change it, and for an early block that is most of the
        # model's compute. ``detach=False`` keeps the captured tensor on the model's own
        # device instead of round-tripping it through host memory only to send the (tiny,
        # gathered) result straight back -- safe because the whole call already runs
        # under ``torch.no_grad()`` (no autograd graph to detach from), and because it
        # only skips ``ActivationCapture``'s NaN-blanking of a model's own invalid
        # (padding) tokens, which the row gathered below -- the token a feature actually
        # fired on -- can never be.
        for start, block_act in iter_block_activations(
            signals,
            adapter=adapter,
            block_key=block_key,
            batch_size=batch_size,
            detach=False,
            desc="Model batches" if show_progress else None,
        ):
            n_batch = block_act.shape[0]

            # Gather each series' one needed token *before* the SAE encode: every caller
            # only ever reads a single (token, feature) scalar per series, so encoding the
            # other tokens per series was pure waste (and dominated this call's compute
            # and memory -- see docs/locality_measures.md). The gather also shrinks the
            # device transfer from the full (batch, tokens, d_model) grid to (batch,
            # d_model).
            rows = torch.arange(n_batch, device=block_act.device)
            tok = torch.as_tensor(firing_tokens[start : start + n_batch], device=block_act.device)
            gathered = block_act[rows, tok].to(device=device, dtype=torch.float32)

            captured_pre.clear()
            with torch.no_grad():
                sae_acts = sae.encode(gathered)

            nid = torch.as_tensor(feature_ids[start : start + n_batch], device=sae_acts.device)
            rows = torch.arange(n_batch, device=sae_acts.device)
            chunks.append(sae_acts[rows, nid].cpu().numpy().astype(np.float32))
            if return_pre_acts:
                if len(captured_pre) != 1:
                    raise RuntimeError(
                        f"Expected exactly one pre-activation capture per chunk, got {len(captured_pre)}"
                    )
                pre_acts = captured_pre[0]
                pre_chunks.append(pre_acts[rows, nid].cpu().numpy().astype(np.float32))
    finally:
        if pre_handle is not None:
            pre_handle.remove()

    acts = np.concatenate(chunks, axis=0)
    if not return_pre_acts:
        return acts
    return acts, np.concatenate(pre_chunks, axis=0)
