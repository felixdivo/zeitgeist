"""``TrainConfig``: the derived LR schedule, the streaming-run requirements and the epoch arithmetic."""

import pytest
from conftest import train_config

from zeitgeist.saes.training.config import TrainConfig, epochs_for_steps
from zeitgeist.saes.training.runner import resolve_training_steps


def test_schedule_steps_are_derived_from_total_training_steps() -> None:
    config = train_config(total_training_steps=80_000, lr_warm_up_ratio=20, lr_decay_ratio=5)

    assert config.lr_warm_up_steps == 4_000
    assert config.lr_decay_steps == 16_000

    config.total_training_steps = 40_000
    assert config.lr_warm_up_steps == 2_000
    assert config.lr_decay_steps == 8_000


@pytest.mark.parametrize("field", ["lr_warm_up_ratio", "lr_decay_ratio"])
def test_schedule_ratio_must_be_positive(field: str) -> None:
    with pytest.raises(ValueError, match=f"{field} must be > 0"):
        train_config(**{field: 0})


def test_streaming_requires_a_model_id() -> None:
    """With no corpus to read it from, a streaming run must name its model, not default to Chronos-2."""
    streaming = {"streaming_sources": [{"dataset": "training_corpus_kernel_synth_1m"}], "block": "block_2"}
    with pytest.raises(ValueError, match="model_id is required"):
        TrainConfig(architecture="batchtopk", **streaming)
    config = TrainConfig(architecture="batchtopk", model_id="tirex2", **streaming, inference_device="cuda:1")
    assert config.model_id == "tirex2"
    assert config.inference_devices == ["cuda:1"]


def test_epochs_round_up_so_the_step_budget_is_never_cut() -> None:
    # The patch-32 models' baseline-mix corpus: ~44.5M training tokens, 100k steps needs 9.2098.
    weight = epochs_for_steps(44_474_694, 100_000)
    assert weight == 9.21
    assert resolve_training_steps(100_000, int(weight * 44_474_694), 4096) == 100_000
    assert epochs_for_steps(10**12, 100) == 1.0
