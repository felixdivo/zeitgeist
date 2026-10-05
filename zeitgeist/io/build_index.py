"""Evaluate an SAE checkpoint and build its offline feature index in one corpus pass.

What ``zeitgeist build-index`` runs (and, as a stage, ``features analyze`` and
``train-and-build-index``). Everything it writes comes out of a single load of the SAE:

1. *Scan* the corpus once (:func:`zeitgeist.io.corpus_scan.scan_corpus`), encoding every
   patch a single time and fanning the latents out to three consumers.
2. Those consumers produce, into ``feature_analysis.h5`` next to the SAE (and, for the third,
   next to the SAE as ``sae_core_metrics.json``):

   - ``/properties`` firing scalars — every latent's exact firing **count**, over every token
     of the scanned window, with the token count it was measured over stamped on the group.
     The dead/rare/common/dense frequency class is derived from these on read
     (:mod:`zeitgeist.frequency`), so nothing here is a verdict and re-cutting a threshold needs
     no rebuild. There is deliberately no frequency pre-filter anywhere in this pass: choosing
     which latents to look at would need a firing rate, and the firing rate is what this pass
     measures.
   - ``/firing_index`` — for each feature that fired at all, a uniform sample of up to
     ``target_examples`` series in which it fires, with per-token activations (feeds locality
     / geometricity / captions / the report). The cap is deliberately far above what any one
     consumer uses, because *which* stored examples a stage takes is its own choice: see
     :data:`zeitgeist.io.EXAMPLE_SELECTIONS`.
   - ``/activation_mask`` — a bit-packed ``feature x series x patch`` firing bitmap over a
     random ``sample_fraction`` sample of the scanned window (feeds the positional /
     complexity search notebooks).
   - ``/firing_by_source`` — on a corpus mixing two or more sources, the firing counts and max
     activations split by each series' ``source_id`` (feeds the report's per-source histograms).
     Not part of the staleness check below: an index built before it existed stays current, and
     gains it on ``--force``.
   - ``sae_core_metrics.json`` — reconstruction quality and sparsity, accumulated on a strided
     subsample of the scan's own batches rather than from a second pass over the corpus.
3. *Known concepts*: one pass of the labelled synthetic concept corpus through the SAE's own
   model and the same SAE, reduced by :mod:`zeitgeist.features.known_concepts` into
   ``/known_concepts`` plus the ``known_*`` columns of ``/properties`` — what each latent detects,
   measured against ground truth. That corpus is a separate dataset the pipeline cannot derive,
   so a missing file is a warning and a skip.

The mask sample is drawn from ``[start_series, end_series)`` — the *same* window the firing scan
covers — so an ``end_series`` smoke run stays cheap.

Each half is skipped only when its output both exists and still answers this run's question.
The corpus scan is skipped when ``/firing_index`` and ``/activation_mask`` both exist *and* agree
with this run on every scan-sizing knob (``target_examples``, ``start_series``, ``end_series``,
``sample_fraction``, ``seed``) *and* on the SAE weights that would produce them
(``sae_weights_sha256``, hashed off the checkpoint's weights file — checkpoint paths get
overwritten in place, hashes do not) *and* on the corpus identity (the resolved corpus path, the
SAE's own ``activation_key``). Any mismatch on any of those means the stored groups answer a
different question, so both are rebuilt together — the scan is a single pass producing both. The
concept pass is skipped when ``/known_concepts`` exists *and* was built from the same concept
corpus (its sha256), patch size and seed *and* the scan did not re-run — its example-activation
rows are aligned to ``/firing_index/feature_ids``, so a rescan invalidates them and forces the
concept pass too (deleting a stale group rather than leaving it behind if the concept corpus turns
out to be missing). ``force`` rebuilds both unconditionally.

The activation key (which block to read from the HDF5 corpus) is taken from the SAE checkpoint's
recorded provenance, so it never has to be passed in.

``core_metrics_only`` refreshes only ``sae_core_metrics.json``, scanning just enough series to
reach its token target -- for an already-indexed checkpoint whose reconstruction numbers are stale.

A checkpoint's ``/properties`` firing counts are always exact (``firing_count_source ==
"full_scan"``); see ``docs/feature_properties.md`` §1 "Provenance" for the retired migration path
that produced the older, mask-sampled counts still recorded on some pre-existing files.
"""

from __future__ import annotations

import logging
from pathlib import Path

from zeitgeist.features.known_concepts import run_known_concepts, stale_known_concepts_reasons
from zeitgeist.features.known_concepts_generator import known_concepts_path
from zeitgeist.io.checkpoints import (
    SAE_WEIGHTS_FILENAME,
    assert_inference_checkpoint,
    infer_sae_dims,
    load_sae_cfg_json,
    load_sae_with_provenance,
    read_sae_provenance,
)
from zeitgeist.io.corpus_scan import IndexScanConfig, build_firing_index_and_mask, run_core_metrics_only
from zeitgeist.io.feature_analysis import (
    FIRING_GROUP,
    KNOWN_CONCEPTS_GROUP,
    MASK_GROUP,
    corpus_input_sha256,
    file_sha256,
    group_exists,
    mismatched_attrs,
    read_root_and_group_attrs,
    resolve_analysis_path,
    stamp_root_attrs,
)
from zeitgeist.models import adapter_class_for
from zeitgeist.paths import (
    REPO_ROOT,
    default_activation_corpus_path,
    resolve_repo_path,
    resolve_sae_path,
    to_repo_relative,
)

logger = logging.getLogger("build_index")

# The scan-sizing parameters a persisted pair of groups must agree on before a re-run may reuse
# them. Every one of them changes what the groups contain, so a mismatch means rebuild, not no-op.
# They are read back from wherever each is already stored -- the firing index for the ones that
# size the scan, the mask group for the two the sample is drawn with -- so nothing is
# duplicated across groups just to be checkable. This is only the sizing half of the comparison:
# see stale_index_reasons for the identity half (SAE weights, corpus) read from the root attrs.
FIRING_PARAM_ATTRS = ("target_examples", "start_series", "end_series")
MASK_PARAM_ATTRS = {"sample_fraction": "requested_sample_fraction", "seed": "seed"}

# An unset ``end_series`` means "to the end of the corpus"; stored as this sentinel so the
# comparison is between what two runs *asked for*, which is knowable before the corpus is
# opened (the resolved end is not).
_END_OF_CORPUS = -1


def scan_parameters(scan: IndexScanConfig) -> dict[str, object]:
    """A scan's sizing knobs, in the form they are stored and compared in."""
    return {
        "target_examples": int(scan.target_examples),
        "start_series": int(scan.start_series),
        "end_series": _END_OF_CORPUS if scan.end_series is None else int(scan.end_series),
        "sample_fraction": float(scan.sample_fraction),
        "seed": int(scan.seed),
    }


def stale_index_reasons(output_path: Path, params: dict[str, object]) -> list[str]:
    """Why the stored groups cannot answer this run's question -- empty means they can.

    Presence alone is not enough: a re-run with a different ``sample_fraction`` (or window,
    seed, ...) asked a different question, and silently keeping the old answer is how a
    "changed" sweep ends up reporting the previous one's numbers. Nor is agreeing on the scan
    knobs enough on its own -- an SAE retrained in place at the same ``sae_path`` or a swapped
    corpus changes every number in the stored groups without moving any of them, so ``params``
    also carries ``sae_weights_sha256``/``hdf5_path``/``activation_key`` (the caller's job;
    :func:`scan_parameters` only covers the sizing knobs) and this checks those against the root
    provenance :func:`set_root_provenance` stamped when the groups were built.

    One file open for all of it: the scan-sizing attrs live on ``/firing_index`` and
    ``/activation_mask`` (one each), the identity attrs on the file root.
    """
    root, groups = read_root_and_group_attrs(output_path, (FIRING_GROUP, MASK_GROUP))
    stored = dict(root)
    if stored.get("hdf5_path"):
        # Compared in today's repo-relative spelling, so a file that stored the absolute one
        # (before paths were stored relative) still matches its own corpus.
        stored["hdf5_path"] = to_repo_relative(resolve_repo_path(str(stored["hdf5_path"])))
    stored.update({key: groups[FIRING_GROUP].get(key) for key in FIRING_PARAM_ATTRS})
    stored.update({name: groups[MASK_GROUP].get(key) for name, key in MASK_PARAM_ATTRS.items()})
    # A file built before the corpus fingerprint existed is accepted once and stamped by the caller.
    return mismatched_attrs(stored, params, accept_absent=("corpus_input_sha256",))


def build_feature_index(
    sae_path: Path,
    scan: IndexScanConfig,
    *,
    hdf5_path: Path | None = None,
    concepts_path: Path | None = None,
    output_path: Path | None = None,
    force: bool = False,
    core_metrics_only: bool = False,
) -> bool:
    """Build the firing index, activation mask and known-concept response in one run.

    ``hdf5_path`` unset derives the corpus from the SAE's own provenance
    (:func:`zeitgeist.paths.default_activation_corpus_path`); ``concepts_path`` unset picks the
    concept corpus matching the model's patch size; ``output_path`` unset writes
    ``<sae_path>/feature_analysis.h5``.

    Returns whether it actually did that work. ``False`` means every group was already present
    and already answered this exact question -- ``features analyze`` reads that to leave the
    earlier run's recorded timing and revision stamp alone.
    """
    sae_path = resolve_sae_path(sae_path)
    cfg_dict = load_sae_cfg_json(sae_path)
    assert_inference_checkpoint(cfg_dict)
    provenance = read_sae_provenance(cfg_dict)
    activation_key = provenance.activation_key
    hdf5_path = (
        Path(hdf5_path)
        if hdf5_path is not None
        else default_activation_corpus_path(provenance.model_name, activation_key)
    ).resolve()
    if not hdf5_path.exists():
        existing = resolve_analysis_path(output_path if output_path is not None else sae_path)
        if force or core_metrics_only or not all(group_exists(existing, g) for g in (FIRING_GROUP, MASK_GROUP)):
            raise FileNotFoundError(f"HDF5 path does not exist: {hdf5_path}")
        # A published analysis file travels without its corpus (hundreds of GB, regenerable):
        # there is nothing to rescan against, so the stored index stands, unchecked, and every
        # stage downstream that only reads it -- the report above all -- still runs.
        logger.warning(
            "Corpus %s is unavailable; keeping the stored /%s and /%s without checking them against it.",
            hdf5_path,
            FIRING_GROUP,
            MASK_GROUP,
        )
        return False
    # Which concept corpus to use follows the model's patch size, which the adapter *class*
    # knows -- no weights are loaded here, and none are if the concept pass is skipped.
    model_patch_size = adapter_class_for(provenance.model_name).patch_size
    concepts_path = (
        Path(concepts_path).resolve() if concepts_path is not None else known_concepts_path(model_patch_size)
    )

    logger.info("REPO_ROOT=%s", REPO_ROOT)
    logger.info("Model: %s (patch %d)", provenance.model_name, model_patch_size)
    logger.info("SAE path: %s", sae_path)
    logger.info("HDF5 path: %s", hdf5_path)
    logger.info("Activation key: %s, device: %s", activation_key, scan.device)

    if core_metrics_only:
        sae, d_in, d_sae = _load_sae(sae_path, scan.device)
        run_core_metrics_only(
            scan, sae=sae, d_in=d_in, sae_path=sae_path, hdf5_path=hdf5_path, activation_key=activation_key
        )
        return True

    # Pin which weights this run would use: checkpoint paths get overwritten in place, hashes do
    # not. Computed before the staleness check below (not just before a scan runs), because a
    # retrained SAE sitting at the same sae_path must invalidate a "nothing to do" verdict
    # rather than sail through it.
    weights_path = sae_path / SAE_WEIGHTS_FILENAME
    sae_weights_sha256 = file_sha256(weights_path) if weights_path.exists() else None
    if sae_weights_sha256 is None:
        logger.warning("No %s next to the SAE; the analysis file will not pin the weights.", SAE_WEIGHTS_FILENAME)

    output_path = resolve_analysis_path(output_path if output_path is not None else sae_path)

    # One rule per group: rebuild it only when it is missing, when it answers a different
    # question than this run asks -- different scan-sizing knobs, different SAE weights, or a
    # different corpus -- or when forced. The corpus scan is a single pass producing both its
    # groups, so if either is missing both are rebuilt — and /known_concepts goes with them,
    # because its example-activation rows are aligned to /firing_index/feature_ids and a rescan
    # may well find a different set of firing latents.
    params = scan_parameters(scan)
    identity_params = {
        "sae_weights_sha256": sae_weights_sha256,
        # Spelled like the path set_root_provenance stores -- otherwise the default corpus
        # (or any symlinked one) would never compare equal to its own stored path.
        "hdf5_path": to_repo_relative(hdf5_path),
        "activation_key": activation_key,
        # Which rows that path holds: a regenerated corpus that came out different is a
        # different corpus, even at the same path.
        "corpus_input_sha256": corpus_input_sha256(hdf5_path),
    }
    firing_present = group_exists(output_path, FIRING_GROUP)
    mask_present = group_exists(output_path, MASK_GROUP)
    # Attrs only: opening the index itself would materialize the whole /properties table and
    # three d_sae-sized arrays, which on a GB-sized file takes long enough to look like real
    # work to whoever is timing this stage.
    stale = stale_index_reasons(output_path, {**params, **identity_params}) if firing_present and mask_present else []
    scan_needed = force or not (firing_present and mask_present) or bool(stale)
    if not scan_needed:
        # Accepted as current: bring its provenance up to today's spelling (repo-relative paths,
        # the corpus fingerprint) in place, so a published copy of it is portable and checkable.
        stamp_root_attrs(
            output_path,
            {
                "sae_path": to_repo_relative(sae_path),
                "hdf5_path": identity_params["hdf5_path"],
                "corpus_input_sha256": identity_params["corpus_input_sha256"],
            },
        )
    concepts_stale = (
        []
        if force or scan_needed
        else stale_known_concepts_reasons(output_path, dataset_path=concepts_path, seed=scan.seed)
    )
    concepts_needed = force or scan_needed or bool(concepts_stale)
    if concepts_stale:
        logger.info("Rebuilding /%s: %s", KNOWN_CONCEPTS_GROUP, "; ".join(concepts_stale))
    if stale and not force:
        logger.info("Rebuilding both groups -- the stored ones answer a different question: %s", "; ".join(stale))
    elif scan_needed and not force and (firing_present or mask_present):
        logger.info("Only one of /%s, /%s is present; rebuilding both in one pass.", FIRING_GROUP, MASK_GROUP)
    if not scan_needed and not concepts_needed:
        logger.info(
            "/%s, /%s and /%s at %s were all built with these parameters (%s); nothing to do (pass --force).",
            FIRING_GROUP,
            MASK_GROUP,
            KNOWN_CONCEPTS_GROUP,
            output_path,
            ", ".join(f"{key}={value}" for key, value in params.items()),
        )
        return False

    sae, d_in, d_sae = _load_sae(sae_path, scan.device)
    if scan_needed:
        build_firing_index_and_mask(
            scan,
            sae=sae,
            d_in=d_in,
            d_sae=d_sae,
            sae_path=sae_path,
            hdf5_path=hdf5_path,
            activation_key=activation_key,
            model_name=provenance.model_name,
            output_path=output_path,
            sae_weights_sha256=sae_weights_sha256,
            sae_architecture=str(cfg_dict.get("architecture", "")),
            firing_attrs={key: params[key] for key in FIRING_PARAM_ATTRS},
        )
    else:
        logger.info("Reusing the existing /%s and /%s; only the concept pass runs.", FIRING_GROUP, MASK_GROUP)

    concepts_written = run_known_concepts(
        output_path,
        sae=sae,
        d_sae=d_sae,
        dataset_path=concepts_path,
        model_name=provenance.model_name,
        activation_key=activation_key,
        device=scan.device,
        seed=scan.seed,
        force=concepts_needed,
    )

    size_bytes = output_path.stat().st_size
    size_str = f"{size_bytes / 1e9:.2f} GB" if size_bytes >= 1e9 else f"{size_bytes / 1e6:.1f} MB"
    logger.info("Saved %s (%s)", output_path, size_str)
    return scan_needed or concepts_written


def _load_sae(sae_path: Path, device: str):
    """The inference SAE in eval mode, with its ``(d_in, d_sae)``."""
    sae, _ = load_sae_with_provenance(sae_path, device)
    d_in, d_sae = infer_sae_dims(sae)
    logger.info("Loaded SAE: d_in=%d, d_sae=%d", d_in, d_sae)
    return sae, d_in, d_sae
