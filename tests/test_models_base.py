"""``ModelAdapter``'s class-level facts and arithmetic, checked across every adapter without loading weights.

Every number here is a *class* constant, so this suite never downloads a checkpoint and never
touches a GPU. That is the point of declaring them on the class: a corpus reader, a report or a
checkpoint-dir default can ask "how many structural tokens does TiRex append?" for the price of
an import."""

import types
import unittest

import torch

from zeitgeist.models import (
    ADAPTER_CLASSES,
    Chronos2Adapter,
    Chronos2SynthAdapter,
    ChronosBoltAdapter,
    FlowStateAdapter,
    T0Adapter,
    TimesFM3Adapter,
    TiRex2Adapter,
    TiRexAdapter,
    Toto2Adapter,
    TTMR3Adapter,
)
from zeitgeist.paths import layer_of_block_key

#: The verified facts, one row per model: slug -> (layers, d_model, patch, context, n_special).
EXPECTED = {
    "chronos2": (12, 768, 16, 8192, 2),
    "chronos2_synth": (12, 768, 16, 8192, 2),
    "chronos_bolt": (12, 768, 16, 2048, 1),
    "timesfm3": (20, 1280, 32, 15360, 2),
    "tirex2": (12, 512, 32, 2048, 10),
    "tirex": (12, 512, 32, 2048, 0),
    "flowstate": (6, 512, 1, 4096, 0),
    "toto2": (48, 2048, 32, 4096, 1),
    "ttm_r3": (3, 256, 64, 2048, 52),
    "t0": (24, 1024, 32, 8192, 1),
}


class TestAdapterConstants(unittest.TestCase):
    def test_declared_facts_match_the_verified_ones(self) -> None:
        for adapter_class in ADAPTER_CLASSES:
            with self.subTest(model=adapter_class.name):
                layers, d_model, patch, context, n_special = EXPECTED[adapter_class.name]
                self.assertEqual(adapter_class.n_layers, layers)
                self.assertEqual(adapter_class.d_model, d_model)
                self.assertEqual(adapter_class.patch_size, patch)
                self.assertEqual(adapter_class.context_length, context)
                self.assertEqual(adapter_class.n_special, n_special)
                self.assertTrue(adapter_class.normalization)
                self.assertIsInstance(adapter_class.default_dtype, torch.dtype)

    def test_layer_keys_are_one_per_layer_with_the_model_s_prefix(self) -> None:
        for adapter_class in ADAPTER_CLASSES:
            with self.subTest(model=adapter_class.name):
                keys = adapter_class.layer_keys
                self.assertEqual(len(keys), adapter_class.n_layers)
                prefix = "encoder_block" if adapter_class.name.startswith("chronos") else "block"
                self.assertEqual(keys[0], f"{prefix}_0")
                self.assertEqual(keys[-1], f"{prefix}_{adapter_class.n_layers - 1}")

    def test_every_model_captures_its_input_as_layer_zero(self) -> None:
        for adapter_class in ADAPTER_CLASSES:
            with self.subTest(model=adapter_class.name):
                key = adapter_class.input_key
                self.assertEqual(key, f"{adapter_class.layer_key_prefix}_input")
                self.assertEqual(layer_of_block_key(key), 0)
                self.assertEqual(adapter_class.capture_keys, [key, *adapter_class.layer_keys])

    def test_display_facts_are_declared_per_adapter(self) -> None:
        for adapter_class in ADAPTER_CLASSES:
            with self.subTest(model=adapter_class.name):
                self.assertTrue(adapter_class.display_name)
                early, mid, late = adapter_class.default_blocks
                self.assertTrue(0 <= early < mid < late < adapter_class.n_layers)

    def test_float32_only_models_refuse_another_dtype_before_loading(self) -> None:
        for adapter_class in (TimesFM3Adapter, TTMR3Adapter, FlowStateAdapter):
            with self.subTest(model=adapter_class.name), self.assertRaises(ValueError):
                adapter_class.load(dtype=torch.float16)

    def test_the_chronos_encoders_keep_their_legacy_key_names(self) -> None:
        """Existing dumps and checkpoints are keyed ``encoder_block_i``; that must not move."""
        self.assertEqual(Chronos2Adapter.layer_keys[9], "encoder_block_9")
        self.assertEqual(ChronosBoltAdapter.layer_keys[9], "encoder_block_9")

    def test_the_capture_horizon_tail_is_n_special(self) -> None:
        """``n_special`` is ``n_special_for`` at each adapter's own capture horizon."""
        chronos_horizon = Chronos2Adapter.output_patch_size
        cases = [
            (Chronos2Adapter, _StubChronosConfigHolder(), chronos_horizon),
            (Chronos2SynthAdapter, _StubChronosConfigHolder(), chronos_horizon),
            (TimesFM3Adapter, _StubTimesFM3(), TimesFM3Adapter.CAPTURE_HORIZON),
            (Toto2Adapter, None, Toto2Adapter.CAPTURE_HORIZON),
            (T0Adapter, _StubT0(), T0Adapter.CAPTURE_HORIZON),
        ]
        for adapter_class, model, horizon in cases:
            with self.subTest(model=adapter_class.name):
                adapter = adapter_class.__new__(adapter_class)
                adapter.model = model
                self.assertEqual(adapter.n_special_for(horizon), adapter_class.n_special)

    def test_the_forecast_tail_of_a_horizon_dependent_grid(self) -> None:
        """The models that append horizon placeholders (or masked steps) grow the tail with ``prediction_length``."""
        chronos = Chronos2Adapter.__new__(Chronos2Adapter)
        chronos.model = _StubChronosConfigHolder()
        self.assertEqual([chronos.n_special_for(h) for h in (1, 16, 17, 48, 1024)], [2, 2, 3, 4, 65])
        chronos.model.chronos_config.use_reg_token = False
        self.assertEqual(chronos.n_special_for(48), 3)
        with self.assertRaises(NotImplementedError):
            chronos.n_special_for(1025)

        toto = Toto2Adapter.__new__(Toto2Adapter)
        self.assertEqual([toto.n_special_for(h) for h in (1, 32, 33, 48, 4096)], [1, 1, 2, 2, 128])

        t0 = T0Adapter.__new__(T0Adapter)
        t0.model = _StubT0()
        self.assertEqual([t0.n_special_for(h) for h in (1, 32, 48, 1024)], [1, 1, 2, 32])
        with self.assertRaises(NotImplementedError):
            t0.n_special_for(1025)

        flowstate = FlowStateAdapter.__new__(FlowStateAdapter)
        flowstate.model = types.SimpleNamespace(config=types.SimpleNamespace(decoder_patch_len=6))
        self.assertEqual([flowstate.n_special_for(h) for h in (1, 6, 7, 48, 200)], [0, 0, 1, 42, 194])

        timesfm = TimesFM3Adapter.__new__(TimesFM3Adapter)
        timesfm.model = _StubTimesFM3()
        self.assertEqual([timesfm.n_special_for(h) for h in (1, 32, 48, 64, 96)], [2, 2, 2, 2, 3])
        timesfm.model.use_stitching = False
        self.assertEqual([timesfm.n_special_for(h) for h in (1, 64, 65)], [2, 2, 4])

    def test_every_other_grid_is_horizon_independent(self) -> None:
        for adapter_class in (ChronosBoltAdapter, TiRex2Adapter, TiRexAdapter, TTMR3Adapter):
            with self.subTest(model=adapter_class.name):
                adapter = adapter_class.__new__(adapter_class)
                for horizon in (1, 32, 48, 500):
                    self.assertEqual(adapter.n_special_for(horizon), adapter_class.n_special)


class TestTokenGrids(unittest.TestCase):
    """``n_tokens`` / ``grid_length`` are pure arithmetic on the class constants."""

    def test_token_counts_for_a_1024_sample_series(self) -> None:
        expected = {
            "chronos2": 64 + 2,
            "chronos2_synth": 64 + 2,
            "chronos_bolt": 64 + 1,
            "timesfm3": 32 + 2,
            # TiRex left-pads every batch to its full 2048-sample context: 64 context tokens
            # whatever the input length, plus the 10 future patches.
            "tirex2": 64 + 10,
            # TiRex left-pads every batch to its full 2048-sample context too, but has no
            # trailing structural tokens at all: the last context token predicts the next patch.
            "tirex": 64,
            "flowstate": 1024,
            # 32 context patches plus the one CPM horizon patch forecast() appends.
            "toto2": 32 + 1,
            # TTM-R3 left-pads every batch to its full 2048-sample context: 32 context tokens
            # whatever the input length, plus the 52 structural (FFT + register + multi-scale)
            # tokens rolled to the tail.
            "ttm_r3": 32 + 52,
            # 32 context patches plus the one withheld CAPTURE_HORIZON patch.
            "t0": 32 + 1,
        }
        for adapter_class in ADAPTER_CLASSES:
            with self.subTest(model=adapter_class.name):
                adapter = adapter_class.__new__(adapter_class)
                self.assertEqual(adapter.n_tokens(1024), expected[adapter_class.name])

    def test_a_context_longer_than_the_window_is_truncated_not_grown(self) -> None:
        for adapter_class in ADAPTER_CLASSES:
            with self.subTest(model=adapter_class.name):
                adapter = adapter_class.__new__(adapter_class)
                self.assertEqual(adapter.n_tokens(10**6), adapter.n_tokens(adapter_class.context_length))

    def test_token_validity_follows_the_observed_samples(self) -> None:
        """A token is valid when its patch holds at least one finite sample."""
        adapter = Chronos2Adapter.__new__(Chronos2Adapter)
        context = torch.full((2, 64), float("nan"))
        context[0, 32:] = 1.0  # second half observed
        context[1, 15] = 1.0  # one sample in patch 0 (samples 0..15)
        mask = adapter.token_valid_mask(context)
        self.assertEqual(tuple(mask.shape), (2, 4))
        self.assertEqual(mask[0].tolist(), [False, False, True, True])
        self.assertEqual(mask[1].tolist(), [True, False, False, False])

    def test_tirex_marks_its_own_left_padding_invalid(self) -> None:
        """A 1024-sample series occupies the right half of TiRex's fixed 2048-sample grid."""
        adapter = TiRex2Adapter.__new__(TiRex2Adapter)
        mask = adapter.token_valid_mask(torch.zeros(1, 1024))
        self.assertEqual(tuple(mask.shape), (1, 64))
        self.assertEqual(mask[0, :32].any().item(), False)
        self.assertEqual(mask[0, 32:].all().item(), True)

    def test_tirex1_marks_its_own_left_padding_invalid(self) -> None:
        """A 1024-sample series occupies the right half of TiRex's fixed 2048-sample grid too."""
        adapter = TiRexAdapter.__new__(TiRexAdapter)
        mask = adapter.token_valid_mask(torch.zeros(1, 1024))
        self.assertEqual(tuple(mask.shape), (1, 64))
        self.assertEqual(mask[0, :32].any().item(), False)
        self.assertEqual(mask[0, 32:].all().item(), True)

    def test_ttm_marks_its_own_left_padding_invalid(self) -> None:
        """A 1024-sample series occupies the right half of TTM-R3's fixed 2048-sample grid."""
        adapter = TTMR3Adapter.__new__(TTMR3Adapter)
        mask = adapter.token_valid_mask(torch.zeros(1, 1024))
        self.assertEqual(tuple(mask.shape), (1, 32))
        self.assertEqual(mask[0, :16].any().item(), False)
        self.assertEqual(mask[0, 16:].all().item(), True)


class TestInputLayouts(unittest.TestCase):
    """``hidden_from_input`` reads block 0's input in each model's own layout (no weights involved)."""

    def test_timesfm_drops_the_single_variate_axis(self) -> None:
        adapter = TimesFM3Adapter.__new__(TimesFM3Adapter)
        raw = torch.randn(2, 1, 5, 3)
        torch.testing.assert_close(adapter.hidden_from_input((raw, None), {}), raw[:, 0])

    def test_flowstate_is_time_first(self) -> None:
        adapter = FlowStateAdapter.__new__(FlowStateAdapter)
        raw = torch.randn(7, 2, 3)  # (L, batch, d)
        torch.testing.assert_close(adapter.hidden_from_input((raw,), {"scale_factor": 1.0}), raw.transpose(0, 1))

    def test_the_default_reads_a_plain_first_argument_or_hidden_states(self) -> None:
        adapter = Chronos2Adapter.__new__(Chronos2Adapter)
        raw = torch.randn(2, 5, 3)
        torch.testing.assert_close(adapter.hidden_from_input((raw,), {"attention_mask": None}), raw)
        torch.testing.assert_close(adapter.hidden_from_input((), {"hidden_states": raw}), raw)


class TestInputSplicing(unittest.TestCase):
    """``with_input_hidden`` inverts ``hidden_from_input``, putting a hidden state back in each model's
    own block-0 argument layout -- what a layer-0 SAE splice returns from its pre-hook."""

    def _assert_round_trip(self, adapter, args: tuple, kwargs: dict) -> None:
        new_args, new_kwargs = adapter.with_input_hidden(args, kwargs, adapter.hidden_from_input(args, kwargs))
        self.assertEqual(len(new_args), len(args))
        self.assertEqual(new_kwargs.keys(), kwargs.keys())
        for before, after in [*zip(args, new_args, strict=True), *((kwargs[k], new_kwargs[k]) for k in kwargs)]:
            if isinstance(before, torch.Tensor):
                self.assertTrue(torch.equal(after, before))
            else:
                self.assertIs(after, before)

    def _assert_edit_lands(self, adapter, args: tuple, kwargs: dict) -> None:
        """A changed hidden state is read back changed, i.e. it went where it was read from."""
        edited = adapter.hidden_from_input(args, kwargs) + 1.0
        new_args, new_kwargs = adapter.with_input_hidden(args, kwargs, edited)
        torch.testing.assert_close(adapter.hidden_from_input(new_args, new_kwargs), edited)

    def test_the_default_replaces_the_first_argument_or_hidden_states(self) -> None:
        adapter = Chronos2Adapter.__new__(Chronos2Adapter)
        raw, mask = torch.randn(2, 5, 3), torch.ones(2, 5)
        for args, kwargs in (((raw, mask), {"position_bias": None}), ((), {"hidden_states": raw, "mask": mask})):
            with self.subTest(positional=bool(args)):
                self._assert_round_trip(adapter, args, kwargs)
                self._assert_edit_lands(adapter, args, kwargs)

    def test_timesfm_restores_the_single_variate_axis(self) -> None:
        adapter = TimesFM3Adapter.__new__(TimesFM3Adapter)
        for raw in (torch.randn(2, 1, 5, 3), torch.randn(2, 5, 3)):
            with self.subTest(ndim=raw.ndim):
                self._assert_round_trip(adapter, (raw, None), {})
                self._assert_edit_lands(adapter, (raw, None), {})

    def test_flowstate_transposes_back_to_time_first(self) -> None:
        adapter = FlowStateAdapter.__new__(FlowStateAdapter)
        raw = torch.randn(7, 2, 3)  # (L, batch, d)
        self._assert_round_trip(adapter, (raw,), {"scale_factor": 1.0})
        self._assert_edit_lands(adapter, (raw,), {"scale_factor": 1.0})


class _StubChronosConfigHolder:
    """Just enough of a Chronos-2 model for ``n_special_for``: its ``chronos_config``."""

    def __init__(self) -> None:
        self.chronos_config = types.SimpleNamespace(use_reg_token=True, max_output_patches=64)


class _StubT0:
    """The one attribute ``T0Adapter.n_special_for`` reads."""

    max_horizon = 1024


class _StubTimesFM3:
    """The stitching geometry ``TimesFM3Adapter.n_special_for`` reads (the released checkpoint's)."""

    use_stitching = True
    input_patch_len = 32
    output_patch_len = 64
    _stitching_extract_len = 64
    rolls = 2
