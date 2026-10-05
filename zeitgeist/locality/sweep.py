"""Run the locality-sweep study on one SAE: ``zeitgeist compare locality-sweep``.

Drives :mod:`zeitgeist.locality.study` end to end -- loads the model, the SAE, the firing index and
the corpus once, runs every variant of a :class:`~zeitgeist.locality.study.StudySpec` (resuming a
partial study where it still matches), saves the tidy result to one ``locality_sweep.h5`` and
renders its report with the example-series gallery (:func:`zeitgeist.locality.examples.gallery_section`).
:func:`merge_locality_shards` stitches a sweep sharded across GPUs (``--only-variants``) back
together instead.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

from zeitgeist.data import ActivationHDF5Store
from zeitgeist.io import infer_sae_dims, load_feature_firing_index, load_sae_with_provenance
from zeitgeist.locality.examples import gallery_section
from zeitgeist.locality.study import (
    StudySpec,
    StudyVariant,
    core_variants,
    merge_studies,
    run_study,
    save_study,
    select_study_features,
    strength_variants,
    study_is_complete,
)
from zeitgeist.locality.study_report import build_study_report
from zeitgeist.models import load_adapter

logger = logging.getLogger("compare_locality_measures")

#: The variant pools a sweep draws from; ``all`` is both, which renders the consolidated report.
VARIANT_POOLS = ("core", "strength", "all")


def resolve_variants(choice: str) -> list[StudyVariant]:
    """``core``, ``strength``, or both concatenated (de-duplicated by name, order preserved)."""
    if choice == "core":
        return core_variants()
    if choice == "strength":
        return strength_variants()
    if choice == "all":
        seen: dict[str, StudyVariant] = {}
        for variant in [*core_variants(), *strength_variants()]:
            seen.setdefault(variant.name, variant)
        return list(seen.values())
    raise ValueError(f"unknown variant pool {choice!r}; choose from {VARIANT_POOLS}")


def run_locality_sweep(
    sae_path: Path,
    hdf5_path: Path,
    output_path: Path,
    spec: StudySpec,
    *,
    device: str,
    model_id: str | None = None,
    force: bool = False,
    report: bool = True,
    gallery_features: int = 6,
) -> bool:
    """Sweep ``spec`` on one SAE into ``output_path`` and (``report``) render its report.

    ``model_id`` unset reads the model from the SAE's provenance. Returns whether it did the
    sweep: ``False`` means ``output_path`` already holds a complete study *for this spec* (a
    finished study run with other hops, features, seed or variants is not this one, and is
    resumed from -- what still matches -- or redone instead); ``force`` starts over.
    """
    if study_is_complete(output_path, spec) and not force:
        logger.info("Study already exists at %s; nothing to do (pass --force).", output_path)
        return False
    if output_path.exists() and not force:
        logger.info("Resuming the study at %s where it still matches (pass --force to start over).", output_path)

    sae, provenance = load_sae_with_provenance(sae_path, device)
    activation_key = provenance.activation_key
    # load_adapter freezes the parameters. No torch.no_grad() around the run: the
    # gradient-attribution variant needs autograd through the model, and frozen parameters are
    # what keep this cheap without also blocking that variant's input gradients.
    adapter = load_adapter(model_id or provenance.model_name, device=device)

    with (
        load_feature_firing_index(sae_path) as firing_index,
        ActivationHDF5Store(hdf5_path, activation_key=activation_key, signal_key="model_input").open() as store,
    ):
        store.check_activation_dim(infer_sae_dims(sae)[0])
        feature_ids = select_study_features(firing_index, spec.n_features)
        n_pairs = sum(
            len(hits)
            for hits in firing_index.hits_for_many(
                feature_ids.tolist(), n=spec.examples_per_feature, selection=spec.example_selection
            ).values()
        )
        logger.info(
            "Sweeping %d variants x %d hops over %d features (%d indexed firing pairs)",
            len(spec.variants),
            len(spec.hops),
            len(feature_ids),
            n_pairs,
        )
        # A full sweep runs for hours, so each finished variant is checkpointed into the output
        # file: an interrupted run resumes there, and the partial file is already a readable
        # study. force starts over instead of resuming.
        results = run_study(
            store,
            firing_index,
            adapter,
            sae,
            spec=spec,
            block_key=activation_key,
            device=device,
            show_progress=True,
            checkpoint_path=output_path,
            resume=not force,
        )
        # The gallery needs the corpus and the model, so it is rendered here rather than from
        # the saved study, and handed to the report as a ready-made section.
        gallery = gallery_section(
            results,
            adapter=adapter,
            sae=sae,
            activation_store=store,
            firing_index=firing_index,
            spec=spec,
            block_key=activation_key,
            device=device,
            out_dir=output_path.parent,
            n_features=gallery_features,
        )

    results.provenance["sae_path"] = str(sae_path)
    results.provenance["hdf5_path"] = str(hdf5_path)
    results.provenance["activation_key"] = activation_key
    save_study(output_path, results)
    logger.info("Saved locality study to %s", output_path)
    if report:
        logger.info("Wrote study report to %s", build_study_report(output_path, extra_sections=gallery))
    return True


def merge_locality_shards(shards: Sequence[Path], output_path: Path, *, report: bool = True) -> None:
    """Stitch sharded sweeps into one study and report on it.

    The gallery is skipped: rendering it needs the corpus and the model, and a merge runs
    from the shard files alone. Re-run the sweep against the merged file if the gallery is wanted.
    """
    resolved = [Path(path).resolve() for path in shards]
    missing = [path for path in resolved if not path.exists()]
    if missing:
        raise FileNotFoundError(f"shard(s) not found: {', '.join(str(path) for path in missing)}")
    results = merge_studies(resolved)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_study(output_path, results)
    logger.info(
        "Merged %d shard(s) into %s: %d variants, %d features, %d feature rows",
        len(resolved),
        output_path,
        results.features["variant"].nunique() if not results.features.empty else 0,
        results.features["feature_id"].nunique() if not results.features.empty else 0,
        len(results.features),
    )
    if report:
        logger.info("Wrote study report to %s", build_study_report(output_path))
