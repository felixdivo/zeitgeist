"""Composite ``train-and-build-index`` command: train an SAE and make it ready to analyze.

Runs the full per-SAE pipeline for a single checkpoint:

1. ``train`` — train the SAE (delegates to :mod:`zeitgeist.cli.train`).
2. ``build-index`` — evaluate the trained SAE against the activation corpus and, in one
   corpus pass, build both its ``/firing_index`` and ``/activation_mask``, then measure its
   ``/known_concepts`` response against the labelled synthetic corpus, writing
   ``sae_core_metrics.json`` and ``feature_analysis.h5`` into the checkpoint's inference
   directory (:func:`zeitgeist.io.build_index.build_feature_index`).

Every heavy step is delegated, so no training/indexing logic is duplicated here. The
flags sizing the index step (``--target-examples``, ``--end-series``,
…) are accepted here too and handed to the index step, which is what makes a fast end-to-end
smoke run possible in a single command.

The deeper quality analysis (synthetic concepts, shallow trees, linear probes) lives in
``notebooks/sae/assess-sae-quality.ipynb`` and is *not* part of this pipeline: it is a
research report you run by hand against a prepared checkpoint.
"""

import argparse
import logging
from pathlib import Path

from zeitgeist.cli import build_index, train
from zeitgeist.cli._common import configure_logging
from zeitgeist.io.build_index import build_feature_index
from zeitgeist.models import DEFAULT_MODEL_ID
from zeitgeist.paths import default_activation_corpus_path
from zeitgeist.saes.training.config import parse_hdf5_sources

logger = logging.getLogger("train_and_build_index")


def _add_index_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--hdf5-path",
        type=Path,
        help=(
            "Activation HDF5 used for evaluation and indexing. Defaults to the first --hdf5-sources "
            "path, or to the default training corpus when no sources are given; required with "
            "--streaming-datasets."
        ),
    )
    # The flags sizing the index step, generated from build-index's own Click options so the
    # defaults are declared once. --device and --seed are not among them: the training parser
    # already owns both, and the values it parses are exactly the ones the index step wants.
    build_index.add_index_arguments(parser)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = train.build_parser(
        prog="zeitgeist train-and-build-index",
        description=__doc__,  # type:ignore
        checkpoint_dir_required=True,
        extend_architecture_parser=_add_index_args,
        expand_architecture_help=True,
    )

    args = parser.parse_args(argv)

    if args.hdf5_sources is not None:
        source = parse_hdf5_sources(args.hdf5_sources)[0]
        args.block = source["hdf5_key"]
        args.hdf5_path = args.hdf5_path or Path(source["hdf5_path"])
    elif args.streaming_datasets is None and args.block and args.hdf5_path is None:
        # Train on the default corpus (train.config_from_args), so index against it too.
        args.hdf5_path = default_activation_corpus_path(args.model_id or DEFAULT_MODEL_ID, args.block)
    if args.hdf5_path is None:
        parser.error("--hdf5-path is required (evaluation and indexing scan a dumped activation corpus)")
    return args


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    args = _parse_args(argv)

    inference_dir = args.checkpoint_dir / "final" / "inference"

    # Step 1: train using the namespace parsed by the shared training parser.
    logger.info("[train] architecture=%s checkpoint_dir=%s", args.architecture, args.checkpoint_dir)
    train.run_from_args(args)

    cfg_path = inference_dir / "cfg.json"
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"No inference export at {inference_dir} (missing {cfg_path.name}); cannot prepare the SAE."
        )

    # Step 2: evaluate + index, sized by the flags parsed above; --device and --seed are the
    # training run's own. An unset --known-concepts-path stays unset: the library resolves it
    # to the corpus matching the model's patch size.
    logger.info("[index] build-index on %s", inference_dir)
    build_feature_index(
        inference_dir,
        build_index.scan_config(vars(args), seed=args.seed, device=args.device),
        hdf5_path=args.hdf5_path,
        concepts_path=args.known_concepts_path,
    )

    logger.info("[done] prepared SAE at %s", inference_dir)


if __name__ == "__main__":
    main()
