"""Unified ``zeitgeist`` command-line interface.

Dispatches ``zeitgeist <command> ...`` to the matching module's ``main(argv)``. Imports are
lazy — only the invoked command's module is imported — so a single command does not pull in
every pipeline's heavy dependencies (torch, the model adapters, matplotlib, ...).

``_COMMANDS`` is a tree: a leaf is its one-line help, a group is ``(one-line help,
{subcommands})`` (e.g. ``zeitgeist features <sub>``), which nests as deeply as wanted. The file
tree mirrors the command tree, so a leaf's module is derived from its command path rather than
declared: ``zeitgeist features measure-locality`` lives in ``zeitgeist.cli.features.measure_locality``
(see :func:`module_path`), and the module must expose ``main(argv)``. The tree is walked by a
Click ``LazyGroup``, which only imports a leaf's module once that specific command is actually
invoked — group/leaf *names* are known statically from the tree itself, so listing commands and
shell tab completion (``eval "$(_ZEITGEIST_COMPLETE=bash_source zeitgeist)"`` — bash/zsh/fish)
never trigger an import. Each leaf keeps ownership of its own flags; the dispatcher only forwards
``argv`` verbatim into ``main(argv)``, so per-flag completion is out of scope by design.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

import click

_COMMANDS: dict = {
    "train": "Train a sparse autoencoder on model activations.",
    "prepare-activations": "Dump encoder-block activations to HDF5.",
    "gen-kernel-synth": "Generate a KernelSynth synthetic time-series corpus.",
    "gen-concepts": "Generate the labelled synthetic 'known concepts' pattern corpus build-index probes against.",
    "build-index": "Evaluate an SAE checkpoint and build its firing index + activation mask in one pass.",
    "train-and-build-index": "Train an SAE, then evaluate it and build its firing index.",
    "atlas": "Interactive feature atlas: explore and compare one SAE's features.",
    "study": (
        "Human caption study",
        {
            "rate": "Rate feature captions against their real activating patches.",
            "agreement": "Print the caption study's score statistics and inter-rater agreement as JSON.",
        },
    ),
    "features": (
        "Per-SAE feature analysis",
        {
            "analyze": "Derive every feature property of a trained SAE into one feature_analysis.h5.",
            "measure-locality": "Measure hierarchical feature locality across multiple GPUs.",
            "measure-geometricity": "Classify SAE features by activating-patch shape-cluster multiplicity (mono/duo/poly).",
            "caption-features": "Caption SAE features from their activating-patch shape clusters, via an LLM.",
            "input-max": "Optimize inputs that maximally activate SAE features.",
            "gift-eval-degradation": "Measure GIFT-Eval nCRPS degradation from SAE reconstruction vs the published baseline.",
            "dump": "Print one group of a SAE's feature_analysis.h5 as CSV/JSON on stdout.",
            "feature-intervention": "Forecast under a clamped SAE feature and plot the effect.",
            "export": "Export a checkpoint's full feature analysis into one portable, self-documenting HDF5 file.",
        },
    ),
    "compare": (
        "Comparisons between pipeline configurations",
        {
            "cluster-sweep": "Sweep the activating-patch clustering knobs and report how the outcomes differ.",
            "locality-sweep": (
                "Sweep and compare the locality measures (shuffle / modulation / hybrid / "
                "gradient / attention) on one SAE."
            ),
            "checkpoints": (
                "Plot per-SAE report metrics across one training axis (layer, 1-based with 0 = the model "
                "input / expansion / k / sae-type / model / data-mix / steps / probing-data / "
                "contrastive-coef / temperature)."
            ),
            "model-radar": "Radar plots of baseline SAE metrics (mono / duo / hop-0 locality) across foundation models.",
            "studies": "Paper figures for each one-knob study off the baseline SAE recipe, per layer and over the knob.",
            "concept-probes": (
                "Compare a linear probe on model activations against the single best SAE latent, per synthetic concept."
            ),
        },
    ),
}

_GROUP_CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"]}


def _is_group(entry: object) -> bool:
    """Whether a ``_COMMANDS`` entry is a group (vs. a leaf command)."""
    return isinstance(entry, tuple)


def module_path(command_path: tuple[str, ...]) -> str:
    """The module implementing a leaf command, e.g. ``("features", "input-max")`` -> ``zeitgeist.cli.features.input_max``."""
    return ".".join(["zeitgeist.cli", *(part.replace("-", "_") for part in command_path)])


def _forward_command(module: str) -> click.Command:
    """A Click command that forwards ``argv`` verbatim into ``<module>.main(argv)``.

    The module is only imported when this command actually runs, not when it is merely listed
    or completed, so a single invocation only pulls in that command's own heavy dependencies.
    """

    @click.command(
        context_settings={"ignore_unknown_options": True, "allow_extra_args": True},
        add_help_option=False,
    )
    @click.argument("argv", nargs=-1, type=click.UNPROCESSED)
    def _cmd(argv: tuple[str, ...]) -> None:
        importlib.import_module(module).main(list(argv))

    return _cmd


class LazyGroup(click.Group):
    """A ``click.Group`` whose subcommands are built lazily from a ``_COMMANDS`` subtree.

    Listing subcommand names (for ``--help`` and shell completion) never imports anything;
    resolving a specific leaf builds a forwarding command that imports its module only once
    invoked; resolving a specific group recursively builds another ``LazyGroup``.
    """

    def __init__(self, node: dict, path: tuple[str, ...] = (), **kwargs: Any) -> None:
        kwargs.setdefault("context_settings", _GROUP_CONTEXT_SETTINGS)
        super().__init__(**kwargs)
        self._node = node
        self._path = path

    def list_commands(self, ctx: click.Context) -> list[str]:
        return list(self._node)

    def get_command(self, ctx: click.Context, name: str) -> click.Command | None:
        entry = self._node.get(name)
        if entry is None:
            return None
        if _is_group(entry):
            help_, subcommands = entry
            return LazyGroup(subcommands, (*self._path, name), name=name, help=help_)
        cmd = _forward_command(module_path((*self._path, name)))
        cmd.short_help = entry
        return cmd


cli = LazyGroup(_COMMANDS, name="zeitgeist")


def main(argv: list[str] | None = None) -> None:
    cli.main(args=sys.argv[1:] if argv is None else argv, prog_name="zeitgeist")
