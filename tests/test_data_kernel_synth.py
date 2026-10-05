"""``zeitgeist.data.kernel_synth``: a seeded run reproduces the corpus exactly, whatever the process pool does."""

import hashlib
from pathlib import Path

import numpy as np
from datasets import load_from_disk

from zeitgeist.data.kernel_synth import KernelSynthConfig, generate_kernel_synth

#: sha256 over every row of ``seed=7, num_series=8, max_kernels=5``, measured on the pre-streaming
#: implementation (every row collected in memory, then ``Dataset.from_list``): streaming the rows
#: to disk through a spawn pool must not change one byte of the generated data.
REFERENCE_DIGEST = "209c7a08cb7c0599e29cf2ecf92a19287ab4bd1e1051b933cd408525a8fdcb4c"


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    for row in load_from_disk(str(path))["train"]:
        digest.update(np.asarray(row["target"], dtype=np.float64).tobytes())
        digest.update(row["kernel_formula"].encode())
        digest.update("|".join(row["selected_kernel_reprs"]).encode())
        digest.update(str(row["start"]).encode())
    return digest.hexdigest()


def test_a_seeded_corpus_is_byte_identical_and_leaves_no_scratch(tmp_path: Path) -> None:
    out = tmp_path / "ks"
    generate_kernel_synth(KernelSynthConfig(data_path=out, num_series=8, max_kernels=5, num_proc=2, seed=7))
    assert _digest(out) == REFERENCE_DIGEST
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ks"]  # the generator cache is gone
