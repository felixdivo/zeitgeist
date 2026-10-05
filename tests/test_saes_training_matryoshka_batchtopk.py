"""The Matryoshka BatchTopK architecture module: its default nested widths."""

import pytest
from conftest import train_config


@pytest.mark.parametrize(
    ("d_in", "expansion", "widths"),
    [
        (768, 4, [384, 768, 1536, 3072]),  # Chronos-2 at 4x: the fleet's existing shape
        (1280, 4, [640, 1280, 2560, 5120]),  # TimesFM-3: a fixed list would have gained a 5th level
        (512, 4, [256, 512, 1024, 2048]),  # TiRex-2 / FlowState: a fixed list was not increasing
        (768, 2, [192, 384, 768, 1536]),
    ],
)
def test_matryoshka_widths_default_to_nested_halvings_of_d_sae(d_in: int, expansion: int, widths: list[int]) -> None:
    """Unset ``--matryoshka-widths`` derives the levels from this run's d_sae; a list overrides it."""
    import argparse

    from zeitgeist.saes.training import matryoshka_batchtopk

    parser = argparse.ArgumentParser()
    matryoshka_batchtopk.add_model_args(parser)
    cfg = train_config(expansion_factor=expansion, device="cpu")
    buffer = argparse.Namespace(d_in=d_in)

    spec = matryoshka_batchtopk.build_training_spec(cfg, buffer, parser.parse_args([]))
    assert spec.sae_train_cfg.matryoshka_widths == widths

    override = parser.parse_args(["--matryoshka-widths", f"[{d_in}, {d_in * expansion}]"])
    spec = matryoshka_batchtopk.build_training_spec(cfg, buffer, override)
    assert spec.sae_train_cfg.matryoshka_widths == [d_in, d_in * expansion]
