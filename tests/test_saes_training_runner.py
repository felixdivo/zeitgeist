"""The training runner's data plumbing: the step budget and the resume-aware buffer seed."""

import numpy as np
import pytest
import torch
from conftest import train_config, write_activation_h5
from sae_lens.constants import TRAINER_STATE_FILENAME

from zeitgeist.saes.training.config import TrainConfig
from zeitgeist.saes.training.runner import buffer_preflight, data_seed, resolve_training_steps


def test_a_resumed_run_does_not_replay_the_first_batches(tmp_path) -> None:
    """The buffer of a run resumed at step n is seeded apart from the fresh run's, so its first
    batch is not the fresh run's first batch over again."""
    corpus = tmp_path / "corpus.hdf5"
    # 32 read blocks of 512 series, so the seed decides which block is read first.
    write_activation_h5(corpus, np.random.default_rng(0).normal(size=(16_384, 1, 3)), key="block_6", usable_tokens=True)
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    torch.save({"n_training_steps": 7}, checkpoint / TRAINER_STATE_FILENAME)

    def first_batch(**resume: str) -> torch.Tensor:
        cfg = TrainConfig(
            hdf5_sources=[{"hdf5_path": str(corpus), "hdf5_key": "block_6"}],
            architecture="batchtopk",
            train_batch_size_tokens=8,
            total_training_steps=1,
            device="cpu",
            model_id="tirex2",
            checkpoint_dir=str(tmp_path / "out"),
            **resume,
        )
        buffer, _ = buffer_preflight(cfg, seed=data_seed(cfg))
        with buffer:
            return buffer.next_batch()

    assert data_seed(train_config(resume_from_checkpoint=str(checkpoint))) == 42 + 7
    fresh, again = first_batch(), first_batch()
    torch.testing.assert_close(fresh, again)  # same seed, same data order
    assert not torch.equal(fresh, first_batch(resume_from_checkpoint=str(checkpoint)))


def test_zero_steps_means_one_pass_and_overlong_runs_are_refused() -> None:
    assert resolve_training_steps(0, 10 * 4096 + 5, 4096) == 10
    assert resolve_training_steps(7, 10 * 4096, 4096) == 7
    with pytest.raises(ValueError, match=r"1\.50x"):
        resolve_training_steps(15, 10 * 4096, 4096)
