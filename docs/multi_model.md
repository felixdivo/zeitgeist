# Multi-model support

The pipeline runs on ten time-series foundation models through `zeitgeist/models/`. The README's
*Model support* section has the commands; the adapter module docstrings have the implementation
detail. This doc records the design decisions, the per-model facts and gotchas, and the results of
the first cross-model run.

## Adapter layer

- **One `ModelAdapter` subclass per model**, resolved by HuggingFace-id prefix or slug
  (`load_adapter("NX-AI/TiRex-2")`, `load_adapter("tirex2")`). Chronos-2 is an adapter like the
  others; no stage calls a model library directly.
- **Model facts are class-level constants** (`patch_size`, `context_length`, `d_model`,
  `n_layers`, `n_special`, `layer_key_prefix`, `default_dtype`, `normalization`), readable
  without loading weights, as are the registry and report facts: `name` (the slug),
  `display_name` (what figures and reports call the model), `hf_prefix` (the HF-id prefix that
  resolves to the adapter, longest prefix wins) and `default_blocks` (the early/mid/late blocks
  below). `zeitgeist.models.DEFAULT_MODEL_ID` (`amazon/chronos-2`) is the one default model
  every command falls back to. `tests/test_models_base.py` pins the grid facts (`n_layers`,
  `d_model`, `patch_size`, `context_length`, `n_special`). Chronos-2 (and its synthetic-data twin,
  `chronos2_synth`), TimesFM-3, TiRex-2, Toto-2, TTM-R3 and t0-beta all compare *some* of their
  declared constants against the loaded config in `load` and refuse a checkpoint that disagrees
  there; only Chronos-Bolt and FlowState don't check at all. Coverage varies: TTM-R3 checks
  every grid-defining field (`d_model`, `adaptive_patching_levels`, patch length and stride,
  context length, prediction length, `num_patches`); TimesFM-3 checks only patch size and
  `n_special`; TiRex-2 only `future_len`; TiRex checks block count and `train_ctx_len`;
  Chronos-2/chronos2_synth skip context length and `n_special`; t0-beta skips `n_special` and
  context length (which is a window this adapter chose, not a hard model limit, so there is
  nothing to check it against).
- **One capture contract**: every adapter yields `(batch, tokens, d)` per layer, context tokens
  first, then `n_special` trailing structural tokens. `ActivationCapture` drops the trailing
  tokens, so dumps hold context patches only and stamp `n_special = 0`; older dumps that stored
  them record their count instead, and `ActivationHDF5Store` hides them on read. Tokens whose input patch holds no observed sample (model-side left
  padding, fully missing patches) are NaN-ed by the capture, so they read as "no data". TTM-R3 is
  the one adapter whose *underlying model* puts its structural tokens first (FFT + register +
  coarser multi-scale patches, then the real ones); `hidden_from_output`/`with_hidden` roll the
  token axis so the contract still holds from the outside.
- **A forecast's tail depends on the horizon for some models.** `n_special` is the tail of a
  capture; `predict_quantiles(context, h)` may run a different one, and a hook that splices the
  SAE into it (`gift-eval-degradation`, `feature-intervention`) must skip
  exactly that many trailing tokens. `ModelAdapter.n_special_for(h)` is the per-horizon count:
  Chronos-2 (`[REG]` + `ceil(h / 16)`), TimesFM-3 (`decode`'s horizon patches), Toto-2 and t0
  (`ceil(h / 32)` withheld patches) and FlowState (`h - 6` masked steps) grow it, every other
  grid is fixed. Where a longer horizon would roll out over passes with different tails
  (Chronos-2 past 1024 steps, t0 past 1024), it raises instead of guessing.
- **Dumps record their provenance** (`model_name`, `model_id`, `patch_size`, `n_special`,
  `activation_key`, dtypes, probing mixture) as file attrs and live under `data/<slug>/`. Legacy
  files without `n_special` fall back to Chronos-2's count. Training reads `model_id` from the corpus,
  so a checkpoint cannot be stamped with the wrong model; downstream stages read it from the
  checkpoint.
- **Activation keys**: `encoder_block_{i}` for the three Chronos encoders (`chronos2`,
  `chronos2_synth`, `chronos_bolt`), `block_{i}` otherwise (`layer_keys`), each a block's
  *output*; `block_id_from_activation_key` parses both.
- **Layer 0 is the model input.** Every adapter also accepts `<prefix>_input`
  (`ModelAdapter.input_key`; `capture_keys = [input_key, *layer_keys]`): the residual stream
  *entering* block 0, captured by a forward pre-hook on block 0 (`input_module`,
  `hidden_from_input`), laid out like every other key, structural tokens included. All ten
  adapters support it; for TTM-R3 it is the embedding after the whole-grid LayerNorm
  (`base_norm`), and for Toto-2 it lives in the same space as the block outputs but at a
  different scale, since its residual adds are unit-scaled. Comparison outputs count it as layer 0 and
  block `n` as layer `n + 1` (`zeitgeist.paths.layer_of_block_key`). An SAE on the input is
  spliced in (`feature-intervention`, `gift-eval-degradation`) by a forward pre-hook on block 0
  that rewrites its arguments (`SAEReconstructionHook`, `with_input_hidden` — the inverse of
  `hidden_from_input`, overridden where that is not the identity: TimesFM-3, FlowState, TTM-R3).
- **Early stop is generic**: the capture hook raises `EarlyStop` once every requested key has
  seen every row of the batch (counted in rows, since a model may re-batch internally);
  `ModelAdapter.encode` catches it.
- **Every stage is model-agnostic**, with two exceptions: the attention and gradient attribution
  variants of `compare locality-sweep` raise `NotImplementedError` for anything but the Chronos-2
  family (`_require_chronos2`, an `isinstance` check that `chronos2_synth` passes too), and
  `features input-max` raises when the captured activations carry no gradient, i.e. for TimesFM-3
  and Toto-2, whose `decode` / `forecast` are `@torch.no_grad`. **t0-beta is a third, quieter
  case**: its `forward` has no such decorator, so the captured hidden state's `requires_grad` is
  `True` and input-max's guard does not fire, but the gradient values are `NaN` almost
  everywhere (measured: 0% finite on a fully-observed input) -- see t0-beta's gotchas below.
  Input-max on t0-beta is not usable today, it just fails silently rather than with a clean
  error. A forward-identical fix exists (clamp the scaler's variance, not its standard
  deviation, before the square root) but is not applied, since it means patching a third-party
  package's internals.

## Per-model facts and gotchas

The adapters' class constants (verified on the V100s for the original six; chronos2_synth,
TTM-R3, t0-beta and TiRex were first verified against their checkpoints' own `config.json` (or,
for TiRex, its loaded module -- it ships no `config.json`) and a CPU smoke test, and have since
been dumped and trained by the scheduler's multi-model axis like the others). Trailing tokens are
dropped at read time.
The last column is each adapter's `default_blocks` (0-based activation keys), the layers the fleet trains on: the third
layer, the second-to-last layer, and the layer halfway between them, as for Chronos-2's headline
blocks. FlowState, with 6 layers,
keeps its second layer as the early one; Toto-2's late layer is `block_46` because `block_47` is
the degenerate variate-axis layer. t0-beta's early layer shifts the same way, to `block_1`,
because `block_2` is one of its GROUP-attention layers, degenerate on this repo's univariate
series (see below); TTM-R3 has only 3 layers to choose from, so all three are the defaults.

| slug | id | layers | d | patch | max ctx | trailing tokens | input normalization (`normalization`) | dtype | default early / mid / late layer |
|---|---|---|---|---|---|---|---|---|---|
| chronos2 | amazon/chronos-2 | 12 encoder blocks | 768 | 16 | 8192 | 2 (`[REG]`, output patch) | global mean/std instance norm | fp16 | `encoder_block_2` / `_6` / `_10` |
| chronos2_synth | autogluon/chronos-2-synth | 12 encoder blocks | 768 | 16 | 8192 | 2 (`[REG]`, output patch) | global mean/std instance norm | fp16 | `encoder_block_2` / `_6` / `_10` |
| chronos_bolt | amazon/chronos-bolt-base | 12 T5 encoder blocks | 768 | 16 | 2048 | 1 (`[REG]`) | global mean/std instance norm | fp16 | `encoder_block_2` / `_6` / `_10` |
| timesfm3 | google/timesfm-3.0-pytorch | 20 causal decoder layers | 1280 | 32 | 15360 | 2 (horizon patches) | causal running RevIN per patch + linear detrending | fp32 | `block_2` / `_10` / `_18` |
| tirex2 | NX-AI/TiRex-2 | 12 blocks (mLSTM/sLSTM alternating) | 512 | 32 | 2048 (+320 future) | 10 (future patches) | global std then arcsinh (binary-aware scaler) | fp32 | `block_2` / `_6` / `_10` |
| tirex | NX-AI/TiRex | 12 sLSTM blocks (no mLSTM) | 512 | 32 | 2048 | 0 (last context token predicts the next patch) | global mean/std over the observed samples (no arcsinh) | fp32 | `block_2` / `_6` / `_10` |
| toto2 | Datadog/Toto-2.0-2.5B | 48 decoder layers (47 time-axis, then 1 variate-axis) | 2048 | 32 | 4096 | 1 (CPM horizon patch) | causal patch-wise mean/std then arcsinh | fp32 | `block_2` / `_24` / `_46` |
| ttm_r3 | ibm-granite/granite-timeseries-ttm-r3 @ `2048-96-r3` | 3 adaptive-patching blocks (8 inner mixer layers each) | 256 | 64 | 2048 | 52 (FFT + register + coarser multi-scale patches) | masked mean/std, then a whole-grid LayerNorm | fp32 | `block_0` / `_1` / `_2` |
| t0 | theforecastingcompany/t0-beta | 24 blocks (`[TIME, TIME, GROUP]` × 8) | 1024 | 32 | 8192 | 1 (one withheld CAPTURE_HORIZON patch) | causal per-timestep mean/std then arcsinh | fp32 weights, autocast fp16/bf16 by GPU | `block_1` / `_12` / `_22` |

- **Chronos-Bolt** (`amazon/chronos-bolt-base`, T5 encoder-decoder) ships in
  `chronos-forecasting`. Capture calls `model.encode(context=...)`, which runs the encoder only
  (not `pipeline.embed`, which is `@no_grad`). One trailing token (`[REG]`); the decoder emits the horizon in
  one shot. fp16 (activation peak ≈ 5).
- **TimesFM-3** (20 causal decoder layers): fp32 only, `.half()` breaks `decode`, which builds
  float32 tensors internally; bf16 fails the same way (confirmed directly against the underlying
  forecaster). Activation peak ≈ 343, fine for float16 storage. Capture runs
  `decode(horizon=64)` so context tokens get exactly the preprocessing a forecast gets (left
  padding to a multiple of 32, the detrending decision); its two horizon patches are the
  structural tokens. Missing values go in as `mask` plus zeros (NaNs would poison the running
  statistics). Weights are under the TimesFM non-commercial licence.
- **TiRex-2** (12 alternating mLSTM/sLSTM blocks): the fused FlashRNN sLSTM kernels need compute
  capability ≥ 8.0 (the V100s are 7.0), so the adapter loads on CPU, which selects the
  pure-PyTorch kernels, and moves the model to CUDA afterwards. `xlstm` needs a `CUDA_HOME` at
  import time although no toolkit is installed; the adapter sets a stub. The token grid is fixed
  at 74 tokens: every series is left-padded with NaN to 2048 samples and 320 future samples (10
  patches, the structural tokens) are appended. **Test-time augmentation is disabled**
  (`tta_diff`, `tta_sign_flip`): differencing trending series would make the backbone's input
  differ from the series every activation-to-input mapping assumes, and double the forward cost.
  **Precision**: NX-AI's own kernel selection only ever autocasts to bf16 on sm80+ CUDA, never
  fp16, and their FAQ says Volta (the V100s here) "cannot run `device='cuda'`; use `device='cpu'`
  instead" -- fp32 throughout. This repo's `device="cpu"`-then-move-to-GPU loading path is
  already a deviation from that, so nothing here is upstream-validated. Measured anyway (5 short
  synthetic series): bf16 tracks fp32 closely (~0.3% relative drift in the median forecast,
  plausibly thanks to xLSTM's `force_float32_reductions=True` normalization guard); fp16 is much
  worse (~24% drift) and NX-AI never exposes it for this model. `default_dtype` stays float32 --
  bf16 looks promising but isn't upstream-sanctioned, and a baseline SAE fleet already exists on
  fp32 TiRex-2 activations (`checkpoints/tirex2-baseline-ks1m-gift5k/`).
- **TiRex** (`NX-AI/TiRex`, TiRex-2's predecessor; PyPI `tirex-ts`, import name `tirex`; NX-AI
  never calls it "TiRex1", this repo does only to keep it apart from TiRex-2): a separate model
  with its own package and weights, not an older TiRex-2 checkpoint, so it gets its own adapter
  (`zeitgeist/models/tirex.py`'s `TiRexAdapter`; `n_layers` and `train_ctx_len` are checked
  against the loaded module at `load()`, and the grid facts below are pinned in
  `tests/test_models_base.py`). Verified 2026-09-24 against `tirex-ts` 1.4.2,
  loaded on CPU with `load_model("NX-AI/TiRex", device="cpu", backend="torch")` (a plain CPU
  check, no GPU). Each fact comes from both the config and the loaded module:
  - **Hyperparameters**, from `model.config` (a `TiRexZeroConfig`: the class is `TiRexZero`,
    registered as `"TiRex"`, and is the `nn.Module` itself, with no forecaster wrapper around
    it) and checked against real tensor shapes:
    - `n_layers = 12`: `len(model.blocks) == block_kwargs["num_blocks"] == 12`.
    - `d_model = 512`: `out_norm.weight`, each block's `ffn.proj_down` output and the input
      embedding's output are all 512, matching `block_kwargs["embedding_dim"]`.
    - `patch_size = output_patch_size = 32`: `input_patch_size == output_patch_size == 32`.
      The input embedding takes 64 features per token, the 32 values plus a 32-wide
      is-observed mask. The output head is `288 = 9 quantiles × 32`.
    - `context_length = 2048`: `train_ctx_len`.
    - Native quantiles: `[0.1, 0.2, …, 0.9]`, which exactly matches `DEFAULT_QUANTILE_LEVELS`
      in the same order.
    - Other fields: `input_ff_dim = 2048`, `nan_mask_value = 0` (missing samples go in as 0
      with their mask bit off), `block_kwargs = {all_slstm: True, num_heads: 4,
      return_last_states: True, vocab_size: 0}`. That is 4 heads of 128 dims and an FFN up-projection
      of 1408. The model has 35.3 M parameters.
  - **Compared with TiRex-2**: patch size (32), output patch size (32), context length (2048),
    `d_model` (512), layer count (12) and quantile levels (the same nine) all match. Everything
    else differs:
    - The blocks are all sLSTM, not alternating mLSTM/sLSTM.
    - Each block returns a plain tensor, not a `(hidden, state)` tuple, so
      `hidden_from_output` is the identity.
    - The layers are `model.blocks[i]`, not `model.stack[i]`.
    - Normalization subtracts a global mean and divides by a global std, both computed over the
      observed samples of the 2048-sample window (`PatchedTokenizer`'s `StandardScaler`). There
      is no arcsinh.
    - There are **no trailing structural tokens** (`n_special = 0`, versus TiRex-2's 10). A
      forecast step runs the context tokens only, and the prediction head reads the *last
      context token's* output (`prediction[:, :, -1:, :]` in `_forecast_single_step`), the way
      a decoder LM's last token predicts the next one. TiRex-2 instead appends 320 NaN future
      samples and reads the forecast off those 10 placeholder tokens.
    - A horizon longer than 32 is rolled out autoregressively. Each extra step appends one
      all-NaN patch, not the forecast just made, and keeps the window at 2048 samples, so step
      *k* ends in *k*−1 fully masked tokens. Capturing with a horizon ≤ 32 avoids these, which
      is why `n_special = 0` is exact. A longer forecast still runs those masked tokens through
      an SAE-splicing hook, which reconstructs them like any other finite row.
  - **Fixed 64-token grid**, measured by hooking `blocks[0]` and `blocks[11]` through
    `model.forecast`. Inputs of 250, 256, 1024 and 3000 samples all reach the blocks as
    `(batch, 64, 512)`. `_forecast_single_step` left-pads with NaN to exactly `train_ctx_len`,
    or keeps only the last 2048 samples of a longer series, so a 256- or 250-sample series
    arrives with 56 fully masked leading tokens, 1024 samples with 32 and 3000 samples with 0.
    This matches TiRex-2's fixed-grid behaviour, minus the 10 future tokens (64 tokens, versus
    TiRex-2's 74). For a 1024-sample input that is 64 × 512 float16 ≈ 66 kB per series.
    **`tirex-ts` 1.4.2 has no `dynamic_padding` argument**: `forecast(..., dynamic_padding=False)`
    raises `TypeError` from `_forecast_quantiles`. The fixed grid is the only behaviour, not a
    default that can be turned off.
  - **Its own sLSTM recurrence runs in bf16 no matter what dtype the model is in.** On the
    `backend="torch"` path, `sLSTMCell._impl_torch` casts the gate pre-activations, the
    recurrent state and the recurrent kernel to bfloat16 before every recurrent matmul.
    Pointwise gate math runs in fp32, and the state is rounded back to bf16 after every step.
    A float32 model is therefore float32 everywhere except this recurrence. Two consequences
    follow:
    - The output depends slightly on batch composition. The same series, run alone or with
      different companions, differs by 0.08–0.2 % relative L2 in the scaled-space quantile
      output. Patching the recurrence to fp32 brings that down to ~2e-6, so the difference
      comes from bf16 GEMM rounding, not from rows interacting.
    - Do not "fix" the cast. Patching the recurrence to fp32 moves the scaled-space
      median at the forecasting token by ~29 % relative L2, so the model is tuned to its bf16
      recurrence (plausibly trained with it; not verified).
    The CUDA backend (`xlstm` kernels) was not tested. Also, `xlstm` in this venv (pulled in
    by TiRex-2) raises `OSError`, not the `ModuleNotFoundError` that `tirex`'s
    `xlstm_available()` catches, when `backend="cuda"` probes it without a `CUDA_HOME`. The adapter should always pass `backend="torch"` and an explicit `device`:
    `from_pretrained` defaults to `cuda:0` whenever CUDA exists.
  - **Precision**: 5 short synthetic 512-sample series (sine, random walk, trend + season,
    modulated seasonality, reflected random walk), 64-step (two-patch) forecast. Weights and
    input tokens were cast together, because `forecast()` itself hard-casts the context to
    float32 and crashes on a bf16 model (`mat1 and mat2 must have the same dtype`). The step
    function was replicated by hand instead. It matches `forecast()` bit-for-bit at float32.
    Median-forecast relative L2 against fp32:
    - bf16: 0.24 % overall, 0.07–1.2 % per series (the random walk is the worst). All
      quantiles: 0.24 %. Largest median deviation: 0.045 series std.
    - fp16: 0.10 % overall, 0.03–0.75 % per series.
    - CPU autocast-bf16 over fp32 weights: 0.26 %.
    - float64 over the same bf16 recurrence: 0.03 %.
    Everything stayed finite. The fp32 activation peak rises with depth, from 27 (`block_0`)
    to ~440–500 in the middle and ~1.4e3 at `block_11`, which is fine for float16 storage.
    So bf16 drift is about the same as TiRex-2's (~0.3 %), but **fp16 is not TiRex-2's
    failure case** here (0.1 % versus TiRex-2's ~24 %). Nothing upstream sanctions either:
    `tirex-ts` exposes no dtype option, and `forecast()` forces float32 inputs. **This is a
    finding recorded, not a decision**: `default_dtype` stays float32, as the repo convention
    requires without in-repo evidence tied to an SAE fleet, and the TiRex baseline SAEs
    (`checkpoints/tirex-baseline-ks1m-gift5k/`) were since trained on fp32 activations.
  - **Input-max caveat**: `_forecast_quantiles` is `@torch.inference_mode()`, so capture must
    call `_forward_model` directly. It is undecorated, and hidden states do carry
    `requires_grad`. Measured: with a full 2048-sample input the gradient back to the raw
    series is 100 % finite, but with a shorter series it is **0 % finite**. The cause is the
    NaN left-padding, which enters the scaler's `(x - loc).square()` and turns `0 · NaN` into
    `NaN` through `loc`, the same class of silent failure as t0-beta's. An adapter that wants
    input-max needs a masked scaler that gives the same forward pass. Upstream also has
    `_embed_context`, which returns `(batch, tokens, 12, 512)` with the padding tokens already
    dropped, but it is `@inference_mode` too.
  - Normalization is global, so for `compare locality-sweep` TiRex belongs with the global-norm
    models (see below): restoring a perturbed series' mean/std leaves a preserved patch's
    normalized values unchanged. Licence (`tirex-ts` package metadata): NXAI Community License.
- **chronos2_synth** (`autogluon/chronos-2-synth`): the Chronos-2 encoder architecture, trained
  only on synthetic data -- a leakage-free control for asking which of Chronos-2's feature
  properties come from the real-data half of its training mix. Its one architectural difference
  is a smaller native quantile head (13 levels vs. 21); this adapter never reads that, since
  `predict_quantiles` hands its requested levels straight to `pipeline.predict_quantiles`, which
  interpolates regardless. fp16 confirmed safe for this checkpoint's own weights, not just
  assumed from Chronos-2's: activation peak ≈ 72, fully finite. `Chronos2SynthAdapter` subclasses `Chronos2Adapter` and only overrides
  `name`/`default_model_id`, so it gets its own `data/chronos2_synth/` slug instead of
  overwriting Chronos-2's, while every hook, the config check, and the Chronos-2-only locality
  variants (`_require_chronos2` is an `isinstance` check) carry over unchanged.
- **TTM-R3** (`ibm-granite/granite-timeseries-ttm-r3` @ `2048-96-r3`, an MLP-Mixer, no
  attention): TTM-R3 ships as one checkpoint per (context, horizon) branch rather than one
  config knob. `2048-96-r3` pairs a large 2048-sample context with a short, single-forward-pass
  horizon; it is not the largest context TTM-R3 ships (`2560-96-r3` and `3072-96-r3` exist too).
  Only two non-`-lite` branches share the 2048-sample context: this one and `2048-720-r3`.
  GIFT-Eval's own run used a 2048-sample context for 66 of its 97 configs, routed by requested
  horizon to whichever of those two branches fit (per `granite-tsfm`'s own mapping: horizon <=96
  to this branch, else to `2048-720-r3`); 24 of those 66 fit this branch's own 96-step horizon,
  the other 42 needed `2048-720-r3`. `predict_quantiles` raises above that horizon rather than
  attempting a rollout.
  The three hookable layers are `model.backbone.encoder.mlp_mixer_encoder.mixers[i]`, one per
  adaptive-patching level (each itself 8 inner mixer layers deep) -- every block's *output* is
  the same `(batch, n_var, n_patches=84, d_model=256)` shape as its input, so from the outside
  they read as three ordinary layers. Of the 84 patches, only the last 32 are real (patch-length
  64) context patches; the leading 52 are 16 FFT-bin tokens, 5 learnable register tokens and 31
  coarser avg-pooled multi-scale patches (factors 2..32, coarsest first) -- `hidden_from_output`
  rolls the token axis so the 32 real patches come first, matching every other adapter's
  contract, and `with_hidden` rolls back. `forward` itself left-zero-pads a shorter series and
  truncates a longer one to exactly 2048 samples, so `grid_length`/`context_tokens` are fixed,
  as for TiRex-2. Missing samples go in as `0` plus `past_observed_mask=False` (unlike TiRex-2,
  NaN cannot go in directly: the scaler multiplies by the mask, and `0 * nan == nan`). Unlike
  TimesFM-3 and Toto-2, `forward` has no `@torch.no_grad`, so input-max works here.
  **float32 is required, not just the leaderboard's arbitrary choice**: nothing official (model
  card, `granite-tsfm` README, the TTM paper) states a required or recommended dtype -- the
  leaderboard's `model_dtype: float32` looks like it just reflects that submission's own choice.
  Tested directly, both other dtypes break, one of them silently: bf16 raises
  `RuntimeError: Unsupported dtype BFloat16` inside the backbone (`torch.fft.rfft`, which builds
  the 16 FFT-bin tokens, rejects bf16 input outright). fp16 does not raise -- the same
  `torch.fft.rfft` call silently produces a `ComplexHalf` result (PyTorch warns this is
  "experimental") -- but the corruption only shows up in the final quantile forecast: every
  hooked layer's captured activation stayed finite in this test, while `predict_quantiles` came
  back non-finite. A capture-only pipeline stage would not have caught this on its own.
- **t0-beta** (`theforecastingcompany/t0-beta`, a patched transformer with alternating
  time/group attention): `predict` is `@torch.inference_mode()`, and `forward` itself does not
  scale its input -- that scaling happens once inside `RolloutManager.predict_step`, before it
  calls `forward`. Capture bypasses `predict` and reproduces that one step directly, in this
  adapter's `_prepared_inputs`: `Patcher.pad` to a patch boundary, then `CausalScaler.scale_input`,
  then a plain differentiable `forward`. Capture appends one
  withheld forecast patch (`CAPTURE_HORIZON`) rather than none, as a convention matching a real
  forecast call and Toto-2's own rationale for the same choice -- not out of numerical necessity.
  The rotary embedding is an xpos variant whose scale term centers on the sequence length, which
  first looked like a real horizon-dependence in context tokens; closer measurement (absolute
  magnitude, and float64) showed it is floating-point rounding, not a real effect (~1e-5 fp32,
  ~1e-14 float64, against activations two to four orders of magnitude larger), because the xpos
  center exactly cancels between a query's `scale` and a key's `scale**-1` in every attention
  logit. `n_special = 1` either way. Layers
  (`model.transformer.layers[i]`) are a plain, uniform stack -- `[TIME, TIME, GROUP]` repeating
  every 3 -- and every layer returns a plain `(rows, patches, d_model)` tensor with no re-layout
  (rows == batch for this repo's univariate, no-covariate series), unlike Toto-2's
  axis-alternating decoder. **Input-max does not work on this model**, and not for the
  `@torch.no_grad` reason TimesFM-3/Toto-2 are excluded: t0-beta's own `CausalScaler`
  (`eps_mode="std_clamp"`) differentiates `variance.sqrt().clamp(min=eps)` at the first observed
  timestep of every row, where variance is exactly `0` -- `0 (clamp's gradient, inactive below
  eps) * inf (sqrt'(0))` is IEEE-754 `NaN`, confirmed with
  `torch.autograd.set_detect_anomaly(True)` naming `SqrtBackward0`, and that one NaN then
  propagates through the scaler's causal running-statistics computation to the entire gradient
  (measured: 0% of a test gradient tensor finite). `requires_grad` is `True` throughout, so
  `features input-max`'s guard
  does not catch this -- it would run and produce NaN silently. t0-alpha does not share the bug
  (`eps_mode="variance_offset"`, finite everywhere), but shares this adapter's HF-id prefix, so
  `_check_config` refuses its smaller architecture and 5-level (not 21-level) quantile head at
  load. This is an upstream `tfc-t0` bug, not fixed here. A forward-identical fix exists --
  `max(sqrt(v), eps) == sqrt(max(v, eps**2))`, so clamping the *variance*, not the standard
  deviation, before the square root gives a bit-identical forecast with finite gradients
  (confirmed by patching `t0.scaler._compute_causal_stats`) -- but applying it means patching a
  third-party package's internals, which this adapter does not do. Training data is not disclosed
  on the model card.
  **Master weights stay fp32 always; the forward autocasts to bf16/fp16 by default, picked from
  the GPU's own compute capability.** `T0Forecaster` never casts its parameters --
  `dtype=float16/bfloat16` at construction only sets `model._amp_dtype`, which `predict()` uses
  to wrap its rollout in `torch.autocast` (`tfc-t0` CHANGELOG 0.2.0; their own example notebook
  reports ~0-0.4% median-forecast error difference against fp32 on one series). Confirmed
  directly on this checkpoint and these GPUs (compute capability 7.0): fp16 ~0.05% relative
  drift in the median forecast, bf16 ~0.24%, both fully finite, activations peaking ≈3150-3165
  against float16's 65504. bf16 is not the default here -- Volta/Turing have no bf16 tensor
  cores, so it would only be emulated and run slower than fp32 (the same reason Toto-2 avoids
  it) -- so `T0Adapter._resolve_amp_dtype` picks fp16 below compute capability 8.0 and bf16 at or
  above it, unless the caller pins one explicitly via `--inference-dtype`/`dtype=`. **This is the
  one adapter here where `dtype=None` does not mean "run at `default_dtype`"** -- the weights
  never leave fp32 either way, so `dtype=None` instead means "auto-pick the best autocast for
  this GPU." The capture path calls `forward` directly rather than `predict()` (see above), so
  it does not benefit from `predict()`'s own autocast automatically; `_forward_for_capture`
  reads the same `model._amp_dtype` `predict()` itself reads and wraps its forward the same way,
  rather than keeping a second flag that could drift out of sync with it.
- **Toto-2.0-2.5B** (48 decoder layers, 2048-d, 10 GB fp32 weights): the layers alternate
  *axes*: 47 time-axis causal layers, then one variate-axis layer (`block_47`), which for
  univariate input attends over a single element. It stays hookable, but `block_46` is the
  deepest time layer. The decoder re-lays the stream out around the variate layer
  (`(batch * tokens, n_var, d)`), which the adapter folds back using the batch size of the
  current pass. Capture runs `forecast(horizon=patch_size)`, which appends exactly one
  contiguous-patch-masked horizon patch (the structural token), with single-pass decoding
  (`decode_block_size=0`, as upstream's leaderboard runs), so one capture is one transformer
  call. The model never pads, so the adapter left-pads the context to whole patches and passes
  missing samples as `target_mask=False` plus zeros. fp32 because in fp16 the forecast comes back
  non-finite; activations grow from ~90 (`block_1`) to ~2e3 (`block_47`), fine for float16
  storage. The constants describe the 2.5 B checkpoint: `load` refuses the other Toto 2.0 sizes,
  which share the id prefix.

## Normalization and the locality measure

The locality perturbations restore the clean series' mean and std over the samples they moved
(`zeitgeist/locality/perturbation.py`). For models that normalize the whole context with one mean/std
pair (Chronos-2, chronos2_synth, Chronos-Bolt, TiRex-2, TiRex; arcsinh after standardization is monotone
and per-sample where used) this leaves a preserved patch's normalized values unchanged.
TimesFM-3, FlowState, Toto-2 and t0-beta normalize *causally*, so a perturbation left of the
preserved patch still changes the statistics that patch is normalized with. That leakage is real
model behaviour, but their locality scores carry a normalization component the global-norm
models' scores do not. No correction is applied.

TTM-R3's input scaler is global too, but it is not a clean case: on top of it, `base_norm` is a
LayerNorm over the *whole flattened token grid* (all 84 patches × 256 features together, run
before the mixer blocks whenever `multi_scale` is on, which this checkpoint has). Restoring a
perturbed patch's mean/std leaves the scaler's output unchanged, but that LayerNorm's own
statistics are computed over every patch at once, so a perturbation anywhere in the series can
still shift the preserved patch's post-LayerNorm representation. No correction is applied here
either.

## Running the pipeline on these models

Every model below runs through the same scheduler as Chronos-2: its multi-model axis dumps the
baseline mix at each model's `default_blocks` (`DUMP_SPECS`) and trains, indexes and analyzes the
baseline T-SAE on them (`docs/sae_configurations.md`, "The baseline fleet").

- **Corpus size per series** (float16, context tokens only, 1024-sample input):
  Chronos-Bolt 64 tokens ≈ 98 kB, TimesFM-3 32 ≈ 82 kB, TiRex-2 64 (32 real) ≈ 66 kB, Toto-2
  32 ≈ 131 kB, FlowState 1024 ≈ 1 MB, so FlowState corpora need ~10× fewer series per GB (the
  scheduler dumps a 100,000-series subset of the mix for it). chronos2_synth's grid grows exactly
  like Chronos-2's (64 tokens ≈ 98 kB); TTM-R3's grid is fixed regardless of input length -- 32
  (16 real, the same left-padding arithmetic as TiRex-2's "32 real" above a 2048-sample window)
  ≈ 16 kB; t0-beta is 32 tokens ≈ 66 kB. These three are arithmetic from the class constants.
- **Throughput**: TimesFM-3 (~150 series/s) and TiRex-2 (~100–170) forward ~3× slower than
  Chronos-2 (~470). Locality at the default `--max-hops 3` takes ~6 h per TimesFM-3 SAE; the
  first run used `--max-hops 1` for all four fp32 models. Not recorded here for chronos2_synth,
  TiRex, TTM-R3 or t0-beta; each job's wall clock is in its log under
  `checkpoints/<slug>-baseline-ks1m-gift5k/logs/`.
- **`build-index` runs the model** in its known-concepts pass, on `--device`. For the fp32
  models that pass takes hours on a loaded CPU; give it a GPU (the scheduler does:
  `Cell.index_lane`).
- **`--model-batch-size`** (locality): the first run used 128 for FlowState (1024 tokens per
  series; 32 ran at ~50 series/s) and for Toto-2 (0.66 GiB on top of 9.4 GiB of weights,
  throughput flat above ~64 series). The scheduler sizes it to the card's free memory
  (`zeitgeist.jobs.batch_size`: 128 at 10 GB free or more), so the CLI default of 512 has not
  been exercised on these models.
- **Layers**: defaults in the table above (each adapter's `default_blocks`). The first run used
  the second layer (`block_1`) as its early layer and `block_23` as Toto-2's mid layer, so its
  SAEs sit one block off the defaults.
