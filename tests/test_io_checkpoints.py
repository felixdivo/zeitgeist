"""Loading an inference SAE together with its recorded provenance (no real weights: sae-lens is stubbed)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import write_cfg

from zeitgeist.io import checkpoints
from zeitgeist.io.checkpoints import infer_sae_dims, load_sae_for_inference, load_sae_with_provenance


class _StubSae:
    cfg = SimpleNamespace(d_in=4, d_sae=16)

    def __init__(self) -> None:
        self.in_eval_mode = False

    def eval(self):
        self.in_eval_mode = True
        return self


@pytest.fixture
def stub_loader(monkeypatch) -> list[Path]:
    loaded: list[Path] = []

    def _load(path, device):
        loaded.append(Path(path))
        return _StubSae()

    monkeypatch.setattr(checkpoints, "load_inference_sae", _load)
    return loaded


def test_returns_the_sae_in_eval_mode_with_its_provenance(tmp_sae: Path, stub_loader: list[Path]) -> None:
    write_cfg(tmp_sae, hook="encoder_block_3", model="amazon/chronos-2")
    sae, provenance = load_sae_with_provenance(tmp_sae, device="cpu")
    assert sae.in_eval_mode
    assert (provenance.activation_key, provenance.model_name) == ("encoder_block_3", "amazon/chronos-2")
    assert infer_sae_dims(sae) == (4, 16)
    assert load_sae_for_inference(tmp_sae, device="cpu")[1:3] == (4, 16)


@pytest.mark.parametrize(
    ("cfg", "error"),
    [({"architecture": "tsae"}, RuntimeError), ({"hook": None, "model": None}, ValueError)],
)
def test_refuses_before_loading_any_weights(tmp_sae: Path, stub_loader: list[Path], cfg: dict, error: type) -> None:
    """A training-only export or one without provenance is refused off ``cfg.json`` alone."""
    write_cfg(tmp_sae, **cfg)
    with pytest.raises(error):
        load_sae_with_provenance(tmp_sae, device="cpu")
    assert stub_loader == []
