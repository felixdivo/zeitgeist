import os
from pathlib import Path

import numpy as np

from .checkpoints import (
    SAE_WEIGHTS_FILENAME,
    assert_inference_checkpoint,
    block_id_from_activation_key,
    infer_sae_dims,
    load_inference_sae,
    load_sae_cfg_json,
    load_sae_for_inference,
    load_sae_with_provenance,
    patch_size_for_sae,
    read_sae_provenance,
    save_sae_artifacts_with_inference_export,
)
from .feature_analysis import (
    FEATURE_ANALYSIS_FILENAME,
    FIRING_BY_SOURCE_GROUP,
    FIRING_GROUP,
    FIRING_SERIES_ATTR,
    FIRING_SOURCE_ATTR,
    FIRING_TOKENS_ATTR,
    INPUT_MAX_GROUP,
    MASK_GROUP,
    NONLOCAL_SCOPE,
    PATCH_CLUSTERS_GROUP,
    delete_group,
    frame_to_group,
    get_d_sae,
    group_exists,
    group_to_frame,
    load_feature_properties,
    load_gift_eval_results,
    load_input_max_patches,
    load_locality_example_counts,
    load_locality_scores,
    load_patch_clusters,
    load_positional_profiles,
    mismatched_attrs,
    pipeline_completion,
    read_caption_usage,
    read_group_attrs,
    read_properties_attrs,
    read_root_and_group_attrs,
    read_root_provenance,
    read_timings,
    record_stage_timing,
    resolve_analysis_path,
    save_caption_usage,
    save_gift_eval_results,
    save_input_max_patches,
    save_locality_results,
    save_patch_clusters,
    save_positional_results,
    scatter_column,
    stale_group_reasons,
    stamp_git_revision,
    upsert_patch_cluster_columns,
    upsert_properties_columns,
)
from .feature_firing_index import (
    EXAMPLE_SELECTIONS,
    FeatureFiringIndex,
    load_feature_firing_index,
    load_firing_by_source,
)
from .token_alignment import (
    token_index_to_patch_bounds,
    token_index_to_signal_index,
    token_indices_to_signal_indices,
    token_mask_to_signal_spans,
)


def atomic_savez(path: Path, **arrays: object) -> None:
    """Write a ``.npz`` so a concurrent reader sees either the old file or the new one.

    The resumable stages rewrite their shard after every completed chunk while a sibling
    worker -- or a human checking on a multi-hour run -- may be reading it, and a partly
    written ``.npz`` reads as a corrupt zip rather than as an error worth retrying. The
    temp name carries the pid so two workers on the same directory cannot collide.
    """
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with open(temporary, "wb") as file:
        np.savez(file, **arrays)
    os.replace(temporary, path)


# The names other modules, tests and the kept notebooks import from ``zeitgeist.io`` itself;
# everything else is imported from its submodule.
__all__ = [
    "EXAMPLE_SELECTIONS",
    "FEATURE_ANALYSIS_FILENAME",
    "FIRING_BY_SOURCE_GROUP",
    "FIRING_GROUP",
    "FIRING_SERIES_ATTR",
    "FIRING_SOURCE_ATTR",
    "FIRING_TOKENS_ATTR",
    "INPUT_MAX_GROUP",
    "MASK_GROUP",
    "NONLOCAL_SCOPE",
    "PATCH_CLUSTERS_GROUP",
    "SAE_WEIGHTS_FILENAME",
    "FeatureFiringIndex",
    "assert_inference_checkpoint",
    "atomic_savez",
    "block_id_from_activation_key",
    "delete_group",
    "frame_to_group",
    "get_d_sae",
    "group_exists",
    "group_to_frame",
    "infer_sae_dims",
    "load_feature_firing_index",
    "load_feature_properties",
    "load_firing_by_source",
    "load_gift_eval_results",
    "load_inference_sae",
    "load_input_max_patches",
    "load_locality_example_counts",
    "load_locality_scores",
    "load_patch_clusters",
    "load_positional_profiles",
    "load_sae_cfg_json",
    "load_sae_for_inference",
    "load_sae_with_provenance",
    "mismatched_attrs",
    "patch_size_for_sae",
    "pipeline_completion",
    "read_caption_usage",
    "read_group_attrs",
    "read_properties_attrs",
    "read_root_and_group_attrs",
    "read_root_provenance",
    "read_sae_provenance",
    "read_timings",
    "record_stage_timing",
    "resolve_analysis_path",
    "save_caption_usage",
    "save_gift_eval_results",
    "save_input_max_patches",
    "save_locality_results",
    "save_patch_clusters",
    "save_positional_results",
    "save_sae_artifacts_with_inference_export",
    "scatter_column",
    "stale_group_reasons",
    "stamp_git_revision",
    "token_index_to_patch_bounds",
    "token_index_to_signal_index",
    "token_indices_to_signal_indices",
    "token_mask_to_signal_spans",
    "upsert_patch_cluster_columns",
    "upsert_properties_columns",
]
