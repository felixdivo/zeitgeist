"""The model registry: id and slug resolution, its derivation from the adapters, and lazy imports."""

import subprocess
import sys
import unittest

from zeitgeist.models import (
    ADAPTER_BY_PREFIX,
    ADAPTER_CLASSES,
    DEFAULT_MODEL_ID,
    MODEL_SLUGS,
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
    adapter_class_for,
    resolve_model_id,
    slug_for,
)

#: Every slug the registry must resolve.
EXPECTED_SLUGS = (
    "chronos2",
    "chronos2_synth",
    "chronos_bolt",
    "timesfm3",
    "tirex2",
    "tirex",
    "flowstate",
    "toto2",
    "ttm_r3",
    "t0",
)


class TestRegistryMapping(unittest.TestCase):
    def test_hf_id_prefixes_resolve(self) -> None:
        cases = {
            "amazon/chronos-2": Chronos2Adapter,
            "autogluon/chronos-2-synth": Chronos2SynthAdapter,
            "amazon/chronos-bolt-base": ChronosBoltAdapter,
            "amazon/chronos-bolt-small": ChronosBoltAdapter,
            "google/timesfm-3.0-pytorch": TimesFM3Adapter,
            "NX-AI/TiRex-2": TiRex2Adapter,
            "NX-AI/TiRex": TiRexAdapter,
            "ibm-research/flowstate": FlowStateAdapter,
            "Datadog/Toto-2.0-2.5B": Toto2Adapter,
            "Datadog/Toto-2.0-1B": Toto2Adapter,
            "ibm-granite/granite-timeseries-ttm-r3": TTMR3Adapter,
            "theforecastingcompany/t0-beta": T0Adapter,
            # Shares T0Adapter's prefix; _check_config refuses it at load, not at resolution.
            "theforecastingcompany/t0-alpha": T0Adapter,
        }
        for model_id, expected in cases.items():
            with self.subTest(model_id=model_id):
                self.assertIs(adapter_class_for(model_id), expected)
                self.assertEqual(slug_for(model_id), expected.name)

    def test_slugs_resolve_to_their_default_id(self) -> None:
        for slug, model_id in MODEL_SLUGS.items():
            with self.subTest(slug=slug):
                self.assertEqual(resolve_model_id(slug), model_id)
                self.assertIs(adapter_class_for(slug), adapter_class_for(model_id))
        self.assertEqual(sorted(MODEL_SLUGS), sorted(EXPECTED_SLUGS))

    def test_an_unknown_id_is_rejected_by_name(self) -> None:
        with self.assertRaises(ValueError) as caught:
            adapter_class_for("openai/not-a-forecaster")
        self.assertIn("not-a-forecaster", str(caught.exception))

    def test_a_local_path_keeps_its_own_spelling(self) -> None:
        """``resolve_model_id`` only expands slugs; a real id (or path) passes through."""
        self.assertEqual(resolve_model_id("checkpoints/my-chronos-2-finetune"), "checkpoints/my-chronos-2-finetune")


class TestRegistryDerivedFromAdapters(unittest.TestCase):
    def test_the_registry_is_derived_from_the_adapters(self) -> None:
        self.assertEqual(ADAPTER_BY_PREFIX, {cls.hf_prefix: cls for cls in ADAPTER_CLASSES})
        self.assertEqual(MODEL_SLUGS, {cls.name: cls.default_model_id for cls in ADAPTER_CLASSES})
        for adapter_class in ADAPTER_CLASSES:
            # Every default id resolves back to its own adapter under longest-prefix matching.
            self.assertIs(adapter_class_for(adapter_class.default_model_id), adapter_class)
        self.assertEqual(DEFAULT_MODEL_ID, "amazon/chronos-2")


class TestLazyImports(unittest.TestCase):
    def test_importing_the_registry_imports_no_model_library(self) -> None:
        """Model packages are imported inside ``load``, so the CLI stays fast to start.

        Checked in one fresh interpreter: ``sys.modules`` in the test process says only what the
        rest of the suite (or this xdist worker) happened to import first.
        """
        libraries = ("chronos", "timesfm3", "tirex2", "tirex", "toto2", "tsfm_public", "t0")
        script = (
            "import sys, zeitgeist.models;"
            f" loaded = [name for name in {libraries!r} if name in sys.modules];"
            " print(loaded, file=sys.stderr); raise SystemExit(bool(loaded))"
        )
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, f"importing the registry pulled in a model library: {result.stderr}")
