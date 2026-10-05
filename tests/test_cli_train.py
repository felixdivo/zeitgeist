"""``zeitgeist train``'s own argument handling, before any training starts."""

import h5py
import numpy as np
import pytest
from conftest import write_activation_h5

from zeitgeist.cli import train
from zeitgeist.cli._common import default_device
from zeitgeist.data.hdf5 import read_training_tokens
from zeitgeist.saes.training import config as training_config

_HDF5 = '[{"hdf5_path": "/nonexistent/corpus.hdf5", "hdf5_key": "encoder_block_2"}]'


def test_inference_batch_size_is_refused_without_streaming() -> None:
    """HDF5 training never runs the model, so the flag would silently size nothing."""
    args = train.build_parser().parse_args(["tsae", "--hdf5-sources", _HDF5, "--inference-batch-size", "64"])
    with pytest.raises(ValueError, match="--inference-batch-size"):
        train.config_from_args(args)


def test_device_defaults_to_the_shared_default() -> None:
    assert train.build_parser().parse_args(["tsae", "--hdf5-sources", _HDF5]).device == default_device()


def test_registry_entries_are_the_architecture_modules() -> None:
    from zeitgeist.saes.training import REGISTRY

    for module in REGISTRY.values():
        assert isinstance(module.help, str) and callable(module.add_model_args) and callable(module.build_training_spec)


def test_default_corpus_weight_is_derived_from_its_training_tokens(tmp_path, monkeypatch) -> None:
    # A legacy dump: 8 series x (4 context + 2 stored structural) tokens, all finite: 48 usable
    # on disk, 32 trained on.
    corpus = tmp_path / "corpus.hdf5"
    write_activation_h5(corpus, np.zeros((8, 6, 3)), key="block_6", usable_tokens=True, n_special=2)
    with h5py.File(corpus, "a") as f:
        f.attrs["model_id"] = "NX-AI/TiRex-2"
    assert read_training_tokens(corpus, "block_6") == 32

    monkeypatch.setattr(training_config, "default_activation_corpus_path", lambda model_id, block: corpus)
    argv = ["tsae", "--block", "block_6", "--model-id", "tirex2", "--training-steps", "3"]
    config = train.config_from_args(train.build_parser().parse_args([*argv, "--checkpoint-dir", str(tmp_path)]))

    (source,) = config.hdf5_sources
    assert source["hdf5_path"] == str(corpus)
    assert source["weight"] == 384.0  # 3 steps x 4096 tokens / 32 tokens per epoch
