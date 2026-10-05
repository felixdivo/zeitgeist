#!/usr/bin/env python3

"""Train an SAE on cached or streaming activations of a time-series foundation model."""

from __future__ import annotations

import argparse
import dataclasses
from collections.abc import Callable
from pathlib import Path

from zeitgeist.cli._common import configure_logging, default_device
from zeitgeist.data.sources import parse_source_specs
from zeitgeist.paths import DEFAULT_TRAINING_MIX, REPO_ROOT
from zeitgeist.saes.training import REGISTRY
from zeitgeist.saes.training.config import (
    TRAIN_BATCH_SIZE_TOKENS,
    TrainConfig,
    default_hdf5_source,
    normalize_inference_devices,
    parse_hdf5_sources,
)
from zeitgeist.saes.training.runner import run_training

WANDB_DIR = REPO_ROOT / "wandb"

#: CLI defaults mirror TrainConfig's own field defaults, read off the dataclass rather than
#: restated as literals here so the two definitions of "the baseline" can't drift apart.
_CFG_DEFAULTS = {f.name: f.default for f in dataclasses.fields(TrainConfig)}


class _ExpandedHelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    pass


def _add_shared_args(parser: argparse.ArgumentParser, *, checkpoint_dir_required: bool = False) -> None:
    source_group = parser.add_mutually_exclusive_group(required=False)
    source_group.add_argument(
        "--hdf5-sources",
        help=(
            "JSON list of source dicts, each with hdf5_path, hdf5_key, and optional weight. "
            """Example: '[{"hdf5_path":"data/chronos2/foo.hdf5","hdf5_key":"encoder_block_9","weight":1.0}]'. """
            f"Defaults to a single source over the {DEFAULT_TRAINING_MIX!r} corpus of --model-id and "
            "--block when neither this nor --streaming-datasets is given, weighted with just enough "
            "epochs to sustain --training-steps."
        ),
    )
    source_group.add_argument(
        "--streaming-datasets",
        help=(
            "JSON list of dataset dicts, each with dataset name and optional weight. "
            "Activations are generated on-the-fly from the model (no HDF5 pre-dump needed). "
            """Example: '[{"dataset":"training_corpus_kernel_synth_1m","weight":1.0}]'"""
        ),
    )
    parser.add_argument(
        "--block",
        default=None,
        help=(
            "Encoder block to capture, e.g. encoder_block_9 (required with --streaming-datasets, "
            "or when neither --hdf5-sources nor --streaming-datasets is given)."
        ),
    )
    parser.add_argument(
        "--model-id",
        default="",
        help=(
            "HuggingFace model id (or slug). Required with --streaming-datasets (training refuses "
            "to start without it); for HDF5 mode it is read from the corpus' own model_id attr, and "
            "only needs passing to override that or for a corpus dumped before that attr existed "
            "(all of which are amazon/chronos-2)."
        ),
    )
    parser.add_argument(
        "--inference-batch-size",
        type=int,
        default=None,
        help=(
            f"Series per model forward pass when streaming (default {_CFG_DEFAULTS['inference_batch_size']}). "
            "Refused with HDF5 sources, which never run the model."
        ),
    )
    parser.add_argument("--expansion-factor", type=int, default=_CFG_DEFAULTS["expansion_factor"])
    parser.add_argument(
        "--b-dec-init-method", default=_CFG_DEFAULTS["b_dec_init_method"], choices=["zero", "geometric_median"]
    )
    parser.add_argument("--lr", type=float, default=_CFG_DEFAULTS["lr"])
    parser.add_argument(
        "--training-steps",
        type=int,
        default=_CFG_DEFAULTS["total_training_steps"],
        help=(
            "Steps of 4096 tokens. The weighted sources must hold that many tokens, or training "
            "refuses to start; 0 trains exactly one pass over the weighted data."
        ),
    )
    parser.add_argument(
        "--warmup-ratio",
        type=int,
        default=_CFG_DEFAULTS["lr_warm_up_ratio"],
        help="Set warmup steps to total training steps divided by this value.",
    )
    parser.add_argument(
        "--decay-ratio",
        type=int,
        default=_CFG_DEFAULTS["lr_decay_ratio"],
        help="Set decay steps to total training steps divided by this value.",
    )
    parser.add_argument("--k", type=int, default=_CFG_DEFAULTS["k"])
    parser.add_argument("--adam-beta1", type=float, default=_CFG_DEFAULTS["adam_beta1"])
    parser.add_argument("--adam-beta2", type=float, default=_CFG_DEFAULTS["adam_beta2"])
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        required=checkpoint_dir_required,
        help="Directory for checkpoints (auto-derived if omitted).",
    )
    parser.add_argument("--num-checkpoints", type=int, default=_CFG_DEFAULTS["n_checkpoints"])
    parser.add_argument("--wandb-project", default=_CFG_DEFAULTS["wandb_project"])
    parser.add_argument("--wandb-entity", default=None, help="W&B entity/team to log to. Defaults to your W&B account.")
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-group", default=None)
    # Resolved when the parser is built (not at import), like every other command's --device.
    parser.add_argument("--device", default=default_device(), help="Torch device to train on.")
    parser.add_argument(
        "--inference-device",
        default=None,
        help="Device for model inference (e.g. cuda:1). Use --inference-devices for multiple GPUs.",
    )
    parser.add_argument(
        "--inference-devices",
        default=None,
        help=(
            'JSON list of devices for inference workers, e.g. \'["cuda:1","cuda:2","cuda:3"]\'. '
            "Overrides --inference-device."
        ),
    )
    parser.add_argument(
        "--inference-dtype",
        default="",
        choices=["", "float16", "bfloat16", "float32"],
        help=(
            "Precision the model runs in for streaming capture; unset uses the adapter's own "
            "default (float16 for the Chronos encoders, float32 for the models whose forward "
            "builds float32 tensors internally)."
        ),
    )
    parser.add_argument("--aux-loss-coefficient", type=float, default=_CFG_DEFAULTS["aux_loss_coefficient"])
    parser.add_argument("--seed", type=int, default=_CFG_DEFAULTS["seed"])
    parser.add_argument("--resume-from-checkpoint", default=None, help="Path to a checkpoint directory to resume from.")


def build_parser(
    *,
    prog: str = "zeitgeist train",
    description: str = "Train an SAE on cached or streaming foundation-model activations.",
    checkpoint_dir_required: bool = False,
    extend_architecture_parser: Callable[[argparse.ArgumentParser], None] | None = None,
    expand_architecture_help: bool = False,
) -> argparse.ArgumentParser:
    """Build the training parser, optionally extending every architecture's arguments."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=description,
        formatter_class=_ExpandedHelpFormatter if expand_architecture_help else argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="architecture", required=True)
    architecture_parsers: list[tuple[str, argparse.ArgumentParser]] = []
    for name, registration in REGISTRY.items():
        subparser = subparsers.add_parser(
            name,
            help=registration.help,
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        _add_shared_args(subparser, checkpoint_dir_required=checkpoint_dir_required)
        registration.add_model_args(subparser)
        if extend_architecture_parser is not None:
            extend_architecture_parser(subparser)
        subparser.set_defaults(build_training_spec=registration.build_training_spec)
        architecture_parsers.append((name, subparser))
    if expand_architecture_help:
        sections = ["architecture arguments:"]
        for name, subparser in architecture_parsers:
            sections.extend(("", f"{name}:", subparser.format_help().rstrip()))
        parser.epilog = "\n".join(sections)
    return parser


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    """Create a training configuration from parsed training CLI arguments."""
    hdf5_sources = parse_hdf5_sources(args.hdf5_sources) if args.hdf5_sources is not None else []
    streaming_sources = parse_source_specs(args.streaming_datasets) if args.streaming_datasets is not None else []
    if args.inference_batch_size is not None and not streaming_sources:
        raise ValueError(
            "--inference-batch-size only sizes the model's forward pass in --streaming-datasets mode; "
            "HDF5 training reads stored activations and never runs the model."
        )

    if not hdf5_sources and not streaming_sources:
        if not args.block:
            raise ValueError("--block is required when neither --hdf5-sources nor --streaming-datasets is given")
        hdf5_sources = [default_hdf5_source(args.model_id, args.block, args.training_steps)]

    return TrainConfig(
        hdf5_sources=hdf5_sources,
        streaming_sources=streaming_sources,
        block=args.block if streaming_sources else "",
        model_id=args.model_id,
        inference_batch_size=args.inference_batch_size or _CFG_DEFAULTS["inference_batch_size"],
        train_batch_size_tokens=TRAIN_BATCH_SIZE_TOKENS,
        expansion_factor=args.expansion_factor,
        k=args.k,
        b_dec_init_method=args.b_dec_init_method,
        lr=args.lr,
        total_training_steps=args.training_steps,
        lr_decay_ratio=args.decay_ratio,
        lr_warm_up_ratio=args.warmup_ratio,
        adam_beta1=args.adam_beta1,
        adam_beta2=args.adam_beta2,
        architecture=args.architecture,
        aux_loss_coefficient=args.aux_loss_coefficient,
        temporal_offset=getattr(args, "temporal_offset", 1),
        checkpoint_dir=str(args.checkpoint_dir) if args.checkpoint_dir else "",
        n_checkpoints=args.num_checkpoints,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity or None,
        wandb_run_name=args.wandb_run_name or None,
        wandb_group=args.wandb_group or None,
        device=args.device,
        # --inference-devices wins over the single-device shorthand, as its help says.
        inference_devices=normalize_inference_devices(args.inference_devices)
        or ([args.inference_device] if args.inference_device else []),
        inference_dtype=args.inference_dtype,
        seed=args.seed,
        resume_from_checkpoint=args.resume_from_checkpoint or None,
    )


def run_from_args(args: argparse.Namespace) -> None:
    """Run training from a namespace produced by :func:`build_parser`."""
    run_training(config_from_args(args), args, WANDB_DIR)


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    args = build_parser().parse_args(argv)
    run_from_args(args)


if __name__ == "__main__":
    main()
