"""Captioning: the pure per-feature logic, the retry budget, token-cost arithmetic, and the concurrent CLI stage.

No test here reaches a real LLM, or the network at all — the client is either a stub or the real
``OpenAI`` client over an in-process mock transport (the SDK's documented injection point) — so
the whole file is free to run.
"""

import json
import shutil
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path
from types import SimpleNamespace

import httpx2
import numpy as np
import openai
import pandas as pd
import pytest
from conftest import sae_dir, write_patch_clusters

from zeitgeist.cli.features import caption_features
from zeitgeist.features import captioning
from zeitgeist.features.captioning import (
    EFFORT,
    MAX_CAPTIONED_CLUSTERS,
    MODEL,
    CaptioningError,
    ClusterCaption,
    FeatureCaption,
    TokenUsage,
    _aggregate_usage,
    _SummarySchema,
    caption_concurrently,
    caption_feature,
    captionable_clusters,
    cluster_captions_from_rows,
    estimate_cost_usd,
)
from zeitgeist.io import (
    load_feature_properties,
    load_patch_clusters,
    read_caption_usage,
    upsert_properties_columns,
)

PATCH_SIZE = 16


def _clusters(cluster_sizes: dict[str, int]) -> list[ClusterCaption]:
    """The per-cluster summaries of one feature with the given patch counts; medoids are irrelevant.

    This is everything captioning ever sees of a clustering — `/patch_clusters` rows, not
    member patches — so a plain dict of sizes is enough to build a realistic input.
    """
    total = sum(cluster_sizes.values())
    return [
        ClusterCaption(cluster=label, n_patches=size, fraction=size / total, medoid=[0.0] * PATCH_SIZE)
        for label, size in cluster_sizes.items()
    ]


def _caption(cluster_sizes: dict[str, int], **kwargs) -> FeatureCaption:
    """`caption_feature` over `_clusters(cluster_sizes)`, as the CLI calls it."""
    return caption_feature(
        feature_id=0,
        patch_size=PATCH_SIZE,
        n_patches=sum(cluster_sizes.values()),
        clusters=_clusters(cluster_sizes),
        **kwargs,
    )


class _StubClient:
    """Stands in for `OpenAI`, returning a canned phrase per cluster and a canned summary."""

    SUMMARY = '{"title": "t", "groups": [{"description": "d", "percentage": 80, "clusters": ["cluster 1"]}]}'

    def __init__(self):
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        message = SimpleNamespace(content="a flat line")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def parse(self, **kwargs):
        message = SimpleNamespace(content=self.SUMMARY, parsed=_SummarySchema.model_validate_json(self.SUMMARY))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


# Built once and read (never mutated) by every test that just needs *a* stubbed "ok" caption over
# {"cluster 1": 900, "cluster 2": 50, "diverse": 50} — `test_group_percentages_are_converted_to_fractions`,
# `test_every_shape_cluster_is_captioned_and_diverse_is_not`, `test_the_json_record_drops_only_the_prompt_log`.
_SHARED_CAPTION = _caption({"cluster 1": 900, "cluster 2": 50, "diverse": 50}, client=_StubClient())


class TestClusterCaptionsFromRows(unittest.TestCase):
    def test_rows_of_one_feature_become_cluster_captions(self):
        frame = pd.DataFrame(
            {
                "feature_ids": [0, 0, 1],
                "cluster": ["cluster 1", "diverse", "cluster 1"],
                "rank": [0, 1, 0],
                "n_patches": [30, 10, 7],
                "fraction": [0.75, 0.25, 1.0],
            }
        )
        medoids = np.array([[0.123, 1.567], [2.0, 2.0], [9.0, 9.0]])

        clusters = cluster_captions_from_rows(frame, medoids, 0)
        self.assertEqual([c.cluster for c in clusters], ["cluster 1", "diverse"])
        self.assertEqual([c.n_patches for c in clusters], [30, 10])
        self.assertEqual([c.fraction for c in clusters], [0.75, 0.25])
        # The stored medoid is rounded before the prompt sees it, so the report can show
        # exactly the numbers the LLM was given.
        np.testing.assert_allclose(clusters[0].medoid, [0.12, 1.57])

    def test_a_feature_with_no_clusters_yields_nothing(self):
        frame = pd.DataFrame({"feature_ids": [0], "cluster": ["cluster 1"], "n_patches": [5], "fraction": [1.0]})
        self.assertEqual(cluster_captions_from_rows(frame, np.zeros((1, 2)), 7), [])

    def test_reads_a_patch_clusters_group_written_by_the_io_layer(self):
        """Guards the column names/order this module assumes against the real writer."""
        with tempfile.TemporaryDirectory() as tmp:
            sae = Path(tmp)
            write_patch_clusters(
                sae,
                [0, 0, 3],
                ["cluster 1", "diverse", "cluster 1"],
                patch_size=PATCH_SIZE,
                n_patches=[30, 10, 7],
                fraction=[0.75, 0.25, 1.0],
                spread=0.0,
                attrs={"metric": "dtw", "distance_threshold_factor": 0.7},
            )
            table, shapes, attrs = load_patch_clusters(sae)

            clusters = cluster_captions_from_rows(table, shapes["medoids"], 0)
            self.assertEqual([c.cluster for c in clusters], ["cluster 1", "diverse"])
            self.assertEqual([c.n_patches for c in clusters], [30, 10])
            self.assertEqual(len(clusters[0].medoid), PATCH_SIZE)
            self.assertEqual(attrs["metric"], "dtw")


class TestCaptionableClusters(unittest.TestCase):
    def test_every_shape_cluster_is_captioned_largest_first(self):
        # The smallest surviving cluster is captioned too: clustering's size floor already
        # dissolved anything thinner into "diverse", so what is left is a shape worth describing.
        clusters = _clusters({"cluster 3": 5, "cluster 1": 90, "cluster 2": 20})
        self.assertEqual(captionable_clusters(clusters), ["cluster 1", "cluster 2", "cluster 3"])

    def test_diverse_is_never_captioned(self):
        clusters = _clusters({"diverse": 100, "cluster 1": 90, "cluster 2": 10})
        self.assertEqual(captionable_clusters(clusters), ["cluster 1", "cluster 2"])

    def test_all_diverse_returns_none(self):
        self.assertIsNone(captionable_clusters(_clusters({"diverse": 100})))

    def test_exactly_the_cap_is_still_captioned(self):
        clusters = _clusters({f"cluster {i}": 5 for i in range(MAX_CAPTIONED_CLUSTERS)})
        self.assertEqual(len(captionable_clusters(clusters)), MAX_CAPTIONED_CLUSTERS)

    def test_more_clusters_than_the_cap_returns_none(self):
        # Only reachable with the size floor turned off, which is what the cap is there for.
        clusters = _clusters({f"cluster {i}": 5 for i in range(MAX_CAPTIONED_CLUSTERS + 1)})
        self.assertIsNone(captionable_clusters(clusters))

    def test_the_cap_is_configurable(self):
        clusters = _clusters({"cluster 1": 50, "cluster 2": 40, "cluster 3": 10})
        self.assertEqual(len(captionable_clusters(clusters, max_clusters=3)), 3)
        self.assertIsNone(captionable_clusters(clusters, max_clusters=2))


class TestCaptionFractions(unittest.TestCase):
    """Every fraction in a `FeatureCaption` is a share of all activating patches."""

    def test_the_captioned_and_the_diverse_share_split_the_feature(self):
        # Every shape cluster is captioned, so nothing is left over: only "diverse" is not
        # spoken for, and fraction_uncaptioned collapses to zero.
        caption = _caption({"cluster 1": 700, "cluster 2": 100, "cluster 3": 100, "diverse": 100}, client=_StubClient())

        self.assertEqual(caption.captioned_clusters, ["cluster 1", "cluster 2", "cluster 3"])
        self.assertAlmostEqual(caption.fraction_captioned, 0.9)
        self.assertAlmostEqual(caption.fraction_uncaptioned, 0.0)
        self.assertAlmostEqual(caption.fraction_diverse, 0.1)
        self.assertAlmostEqual(
            caption.fraction_captioned + caption.fraction_uncaptioned + caption.fraction_diverse, 1.0
        )

    def test_a_mostly_diverse_feature_is_still_captioned(self):
        # A quarter of the patches have no shape at all; the rest are described anyway, and the
        # shortfall shows up as fraction_diverse rather than blocking the caption.
        caption = _caption({"cluster 1": 600, "cluster 2": 150, "diverse": 250}, client=_StubClient())

        self.assertEqual(caption.status, "ok")
        self.assertEqual(caption.captioned_clusters, ["cluster 1", "cluster 2"])
        self.assertAlmostEqual(caption.fraction_captioned, 0.75)
        self.assertAlmostEqual(caption.fraction_uncaptioned, 0.0)
        self.assertAlmostEqual(caption.fraction_diverse, 0.25)

    def test_too_fragmented_captions_nothing_without_an_llm_call(self):
        # One cluster past the cap, which only a disabled size floor can produce: the guard
        # fails closed and the feature costs nothing rather than buying 21 calls.
        sizes = {f"cluster {i}": 4 for i in range(MAX_CAPTIONED_CLUSTERS + 1)} | {"diverse": 16}
        caption = _caption(sizes)  # no client: must not make an LLM call

        self.assertEqual(caption.status, "too_fragmented")
        self.assertEqual(caption.captioned_clusters, [])
        self.assertEqual(caption.fraction_captioned, 0.0)
        self.assertAlmostEqual(caption.fraction_uncaptioned, 0.84)
        self.assertAlmostEqual(caption.fraction_diverse, 0.16)

    def test_nothing_but_diverse_is_recorded_as_no_clusters(self):
        caption = _caption({"diverse": 100})  # no client: must not make an LLM call

        self.assertEqual(caption.status, "no_clusters")
        self.assertAlmostEqual(caption.fraction_diverse, 1.0)
        self.assertAlmostEqual(caption.fraction_uncaptioned, 0.0)

    def test_group_percentages_are_converted_to_fractions(self):
        self.assertAlmostEqual(_SHARED_CAPTION.groups[0].fraction, 0.8)  # the stub answers with 80


class TestCaptionRecord(unittest.TestCase):
    def test_every_shape_cluster_is_captioned_and_diverse_is_not(self):
        caption = _SHARED_CAPTION

        self.assertEqual(caption.status, "ok")
        self.assertEqual(caption.title, "t")
        by_label = {cluster.cluster: cluster for cluster in caption.clusters}
        self.assertEqual(by_label["cluster 1"].caption, "a flat line")
        self.assertEqual(by_label["cluster 2"].caption, "a flat line")
        self.assertIsNone(by_label["diverse"].caption)
        # Every cluster is still recorded, with its medoid, so the record covers the feature.
        self.assertEqual(len(caption.clusters), 3)
        self.assertEqual(caption.patch_size, PATCH_SIZE)
        self.assertEqual(caption.n_patches, 1000)

    def test_the_json_record_drops_only_the_prompt_log(self):
        record = _SHARED_CAPTION.to_json_dict()

        self.assertNotIn("prompt_log", record)
        self.assertTrue(_SHARED_CAPTION.prompt_log)  # two LLM exchanges were logged
        self.assertEqual(record["clusters"][0]["caption"], "a flat line")
        self.assertEqual(record["groups"][0]["clusters"], ["cluster 1"])

    def test_an_empty_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            caption_feature(feature_id=3, patch_size=PATCH_SIZE, n_patches=0, clusters=[])


class _ApiError(Exception):
    """An HTTP failure shaped like the SDK's, for the stub clients that never retry."""

    def __init__(self, status: int):
        super().__init__(f"HTTP {status}")
        self.status_code = status


def _usage() -> SimpleNamespace:
    """The token usage every billed stub call reports: 10 prompt (2 of them cached) + 5 completion."""
    details = SimpleNamespace(cached_tokens=2)
    return SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=details)


class _CountingStubClient(_StubClient):
    """`_StubClient` that bills tokens, counts its calls, and fails one feature outright.

    The per-cluster prompt is the medoid itself, and the fixture gives every feature a
    constant medoid equal to its own ID, so `FAILING`'s calls are recognisable from the prompt
    alone — no patching of the captioning module needed.
    """

    FAILING = 1

    def __init__(self):
        super().__init__()
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def _failure_for(self, prompt: str) -> Exception | None:
        """The error this cluster call should raise, if any. Called under the lock."""
        return _ApiError(400) if f"[{float(self.FAILING)}," in prompt else None

    def create(self, **kwargs):
        prompt = kwargs["messages"][-1]["content"]
        with self._lock:
            self.calls.append(prompt)
            error = self._failure_for(prompt)
        if error is not None:
            raise error
        response = super().create(**kwargs)
        return SimpleNamespace(choices=response.choices, usage=_usage())

    def parse(self, **kwargs):
        with self._lock:
            self.calls.append("summary")
        response = super().parse(**kwargs)
        return SimpleNamespace(choices=response.choices, usage=_usage())


class _FailsAtSummaryClient(_CountingStubClient):
    """Every cluster call bills real usage and succeeds; the summary call always fails.

    Used to prove R4: whatever a feature's cluster calls already billed before the summary call
    (the last one `caption_feature` makes) fails must not be lost along with the caption.
    """

    def _failure_for(self, prompt: str) -> Exception | None:
        return None

    def parse(self, **kwargs):
        raise _ApiError(400)


class TestCaptioningErrorPreservesUsage(unittest.TestCase):
    """R4 regression: a failure partway through captioning a feature must not discard the LLM
    usage its earlier, successful calls already billed."""

    def test_usage_from_earlier_calls_survives_the_failure(self):
        # Two real clusters -> two billed `create` calls before the `parse` (summary) call, which
        # is what fails.
        clusters = _clusters({"cluster 1": 60, "cluster 2": 40})

        with self.assertRaises(CaptioningError) as ctx:
            caption_feature(
                feature_id=0, patch_size=PATCH_SIZE, n_patches=100, clusters=clusters, client=_FailsAtSummaryClient()
            )

        usage = ctx.exception.usage
        self.assertEqual(usage.input_tokens, 20)  # two calls x 10 prompt tokens each
        self.assertEqual(usage.cached_input_tokens, 4)
        self.assertEqual(usage.output_tokens, 10)
        self.assertEqual(ctx.exception.feature_id, 0)
        self.assertEqual(ctx.exception.model, MODEL)
        self.assertEqual(ctx.exception.effort, EFFORT)

    def test_a_failure_on_the_very_first_call_carries_zero_usage(self):
        """Nothing billed yet is nothing to report -- the field is still there, just empty."""
        clusters = _clusters({"cluster 1": 100})

        class _FailsImmediatelyClient(_StubClient):
            def create(self, **kwargs):
                raise _ApiError(400)

        with self.assertRaises(CaptioningError) as ctx:
            caption_feature(
                feature_id=1, patch_size=PATCH_SIZE, n_patches=100, clusters=clusters, client=_FailsImmediatelyClient()
            )

        self.assertEqual(ctx.exception.usage.total_tokens, 0)


# Captured at import, before any test patches the module's seam with a stub.
_REAL_BUILD_CLIENT = captioning._build_client

_COMPLETION = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "model": "m",
    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
}


def _mock_transport_client(max_attempts: int, statuses: list[int], seen: list[dict]) -> openai.OpenAI:
    """`_build_client`'s real ``OpenAI`` over a mock transport, never the network.

    The n-th request is answered with ``statuses[n]`` while there are any left, then with a
    success: a canned phrase for a per-cluster call, `_StubClient.SUMMARY` for the structured
    summary call (recognised by its ``response_format``). Every failure carries a 1 ms
    ``retry-after-ms``, which the SDK honours, so a retried test does not sit out a real backoff.
    Every request's JSON body is appended to `seen`.
    """

    def handle(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        seen.append(body)
        if len(seen) <= len(statuses):
            return httpx2.Response(
                statuses[len(seen) - 1], headers={"retry-after-ms": "1"}, json={"error": {"message": "nope"}}
            )
        content = _StubClient.SUMMARY if "response_format" in body else "a flat line"
        message = {"role": "assistant", "content": content}
        return httpx2.Response(
            200, json={**_COMPLETION, "choices": [{"index": 0, "finish_reason": "stop", "message": message}]}
        )

    return _REAL_BUILD_CLIENT(
        max_attempts,
        api_key="test-key",
        base_url="http://llm.invalid/v1",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
    )


class TestRetryBudget:
    """`--max-attempts` is the whole budget per call: the SDK retries within it, never past it.

    Every attempt is a real charge, so these count the requests that reached the (mock) server.
    """

    @pytest.mark.parametrize(
        "statuses, max_attempts, expect_requests, expect_error",
        [
            pytest.param([500, 429], 4, 3, None, id="transient-retried-to-success"),
            pytest.param([400], 4, 1, openai.BadRequestError, id="permanent-failure-never-retried"),
            pytest.param([503] * 10, 3, 3, openai.InternalServerError, id="bounded-by-max-attempts"),
            pytest.param([429], 1, 1, openai.RateLimitError, id="one-attempt-means-no-retry"),
        ],
    )
    def test_retry_budget(self, statuses, max_attempts, expect_requests, expect_error):
        seen: list[dict] = []
        client = _mock_transport_client(max_attempts, statuses, seen)

        if expect_error is None:
            caption, _entry, usage = captioning.caption_cluster(client, [0.0] * PATCH_SIZE)
            assert caption == "a flat line"
            assert usage.input_tokens == 10
        else:
            with pytest.raises(expect_error):
                captioning.caption_cluster(client, [0.0] * PATCH_SIZE)
        assert len(seen) == expect_requests

    def test_both_captioning_entry_points_go_through_it(self):
        """`caption_cluster` goes through `create`, `summarize_clusters` through `parse` — one
        client, one budget, proven by making the first call of each fail once."""
        seen: list[dict] = []
        client = _mock_transport_client(4, [429], seen)
        captioning.caption_cluster(client, [0.0] * PATCH_SIZE)
        seen_after_create = len(seen)

        client = _mock_transport_client(4, [429], seen := [])
        title, groups, _entry, _usage = captioning.summarize_clusters(client, _clusters({"cluster 1": 1}))

        assert seen_after_create == 2
        assert (len(seen), title, groups[0].fraction) == (2, "t", 0.8)


class TestCaptionConcurrently(unittest.TestCase):
    def test_one_failure_does_not_lose_the_rest_of_the_run(self):
        def caption_one(feature_id: int) -> dict:
            if feature_id == 3:
                raise _ApiError(400)
            return {"status": "ok", "title": f"t{feature_id}"}

        records: dict[int, dict] = {}
        with self.assertLogs(captioning.stage_logger, level="ERROR"):
            failed = caption_concurrently([1, 2, 3, 4], caption_one, records, concurrency=4)

        self.assertEqual(failed, [3])
        self.assertEqual(sorted(records), [1, 2, 4])

    def test_requests_are_really_in_flight_together(self):
        # Every task waits on the same barrier, so the barrier can only clear if the pool is
        # genuinely running `concurrency` of them at once.
        barrier = threading.Barrier(4, timeout=10)

        def caption_one(feature_id: int) -> dict:
            barrier.wait()
            return {"status": "ok", "usage": {"input_tokens": 1, "output_tokens": 1}, "model": "gpt-5.6-luna"}

        records: dict[int, dict] = {}
        self.assertEqual(caption_concurrently([0, 1, 2, 3], caption_one, records, concurrency=4), [])
        self.assertEqual(len(records), 4)

    def test_usage_accounting_is_exact_under_concurrency(self):
        # 300 threads racing on the same totals: an unlocked accumulator loses updates here.
        n = 300

        def caption_one(feature_id: int) -> dict:
            return {
                "status": "ok",
                "model": "gpt-5.6-luna",
                "effort": "medium",
                "usage": {"input_tokens": 10, "cached_input_tokens": 4, "output_tokens": 2},
            }

        records: dict[int, dict] = {}
        caption_concurrently(list(range(n)), caption_one, records, concurrency=16)
        usage = captioning._aggregate_usage(records.values())

        self.assertEqual(len(records), n)
        row = usage["gpt-5.6-luna (medium)"]
        self.assertEqual(row["input_tokens"], 10 * n)
        self.assertEqual(row["cached_input_tokens"], 4 * n)
        self.assertEqual(row["output_tokens"], 2 * n)
        self.assertEqual(row["total_tokens"], 12 * n)
        self.assertAlmostEqual(row["estimated_usd"], (6 * 0.20 + 4 * 0.02 + 2 * 1.20) * n / 1e6)

    def test_reused_records_stay_in_the_totals(self):
        """A rerun's bill must cover what it read back from disk, not only what it re-bought."""
        records = {0: {"model": "gpt-5.6-luna", "effort": "medium", "usage": {"input_tokens": 100}}}
        caption_concurrently(
            [1],
            lambda fid: {"model": "gpt-5.6-luna", "effort": "medium", "usage": {"input_tokens": 1}},
            records,
            concurrency=2,
        )

        self.assertEqual(captioning._aggregate_usage(records.values())["gpt-5.6-luna (medium)"]["input_tokens"], 101)


class TestTokenCost(unittest.TestCase):
    """Only what ``TestCaptionConcurrently``'s exact-usage test (which pins all three price
    rates through ``_aggregate_usage``) does not already cover."""

    def test_unknown_model_has_no_estimate(self) -> None:
        self.assertIsNone(estimate_cost_usd("some-model-we-never-priced", TokenUsage(input_tokens=10)))

    def test_usage_adds(self) -> None:
        total = TokenUsage(1, 2, 3) + TokenUsage(10, 20, 30)
        self.assertEqual((total.input_tokens, total.cached_input_tokens, total.output_tokens), (11, 22, 33))
        self.assertEqual(total.total_tokens, 44)


class TestAggregateUsage(unittest.TestCase):
    def test_groups_by_model_and_effort(self) -> None:
        records = [
            {"model": "gpt-5.6-luna", "effort": "medium", "usage": {"input_tokens": 100, "output_tokens": 10}},
            {"model": "gpt-5.6-luna", "effort": "medium", "usage": {"input_tokens": 200, "output_tokens": 20}},
            {"model": "gpt-5.6-luna", "effort": "high", "usage": {"input_tokens": 5, "output_tokens": 1}},
        ]
        aggregated = _aggregate_usage(records)
        self.assertEqual(sorted(aggregated), ["gpt-5.6-luna (high)", "gpt-5.6-luna (medium)"])
        medium = aggregated["gpt-5.6-luna (medium)"]
        self.assertEqual(medium["input_tokens"], 300)
        self.assertEqual(medium["output_tokens"], 30)
        self.assertEqual(medium["total_tokens"], 330)
        self.assertGreater(medium["estimated_usd"], 0)

    def test_features_that_made_no_llm_call_contribute_nothing(self) -> None:
        records = [
            {"model": "gpt-5.6-luna", "effort": "medium", "usage": {}},
            {"model": "gpt-5.6-luna", "effort": "medium", "usage": {"input_tokens": 7, "output_tokens": 3}},
        ]
        aggregated = _aggregate_usage(records)["gpt-5.6-luna (medium)"]
        self.assertEqual(aggregated["total_tokens"], 10)


D_SAE = 6
CLUSTERED_FEATURES = (0, 1, 2)

# Every clustering knob measure-geometricity records, as one of its runs would leave them.
CLUSTERING_ATTRS = {
    "metric": "dtw",
    "distance_threshold_factor": 0.7,
    "linkage_method": "average",
    "min_cluster_fraction": 0.05,
    "outlier_mad_multiplier": float("inf"),
}
# The pipeline no longer runs the MAD outlier test, and a test that is off is not spelled out.
CLUSTERING_MARKER = "dtw@0.7/average/floor=0.05"


class TestClusteringMarker(unittest.TestCase):
    """The marker a stored caption is checked against: every knob in, nothing that crashes."""

    def test_all_clustering_knobs_are_encoded(self):
        marker = captioning._clustering_marker({**CLUSTERING_ATTRS, "metric": "shift", "max_shift": 1})
        self.assertEqual(marker, "shift1@0.7/average/floor=0.05")

    def test_each_knob_moves_the_marker(self):
        changed = [
            captioning._clustering_marker({**CLUSTERING_ATTRS, key: value})
            for key, value in [
                ("metric", "euclidean"),
                ("distance_threshold_factor", 0.8),
                ("linkage_method", "complete"),
                ("min_cluster_fraction", 0.0),
                # Only a group an older pipeline clustered with the MAD test *on* says so.
                ("outlier_mad_multiplier", 3.0),
            ]
        ]
        self.assertEqual(len(set(changed) | {CLUSTERING_MARKER}), len(changed) + 1)

    def test_a_disabled_mad_test_is_not_part_of_the_marker(self):
        without = {key: value for key, value in CLUSTERING_ATTRS.items() if key != "outlier_mad_multiplier"}
        self.assertEqual(captioning._clustering_marker(without), CLUSTERING_MARKER)

    def test_an_older_file_missing_a_knob_does_not_crash(self):
        self.assertEqual(captioning._clustering_marker({"metric": "dtw"}), "dtw@?/?/floor=?")


def _build_caption_fixture(sae: Path) -> None:
    """A `/patch_clusters` group as measure-geometricity would leave it, plus a `/properties`.

    Each clustered feature gets one real cluster holding 80% of its patches and a "diverse"
    remainder, with a medoid that is just the feature ID repeated — see `_CountingStubClient`.
    """
    write_patch_clusters(
        sae,
        np.repeat(CLUSTERED_FEATURES, 2),
        ["cluster 1", "diverse"] * len(CLUSTERED_FEATURES),
        patch_size=PATCH_SIZE,
        n_patches=[80, 20] * len(CLUSTERED_FEATURES),
        fraction=[0.8, 0.2] * len(CLUSTERED_FEATURES),
        spread=0.0,
        medoids=np.array(
            [
                [float(fid)] * PATCH_SIZE if rank == 0 else [0.0] * PATCH_SIZE
                for fid in CLUSTERED_FEATURES
                for rank in (0, 1)
            ],
            dtype=np.float32,
        ),
        attrs=CLUSTERING_ATTRS,
    )
    upsert_properties_columns(sae, {"frequency_class": np.array(["common"] * D_SAE, dtype=object)})


def _caption_columns(sae: Path) -> list[tuple]:
    """The caption columns of `/patch_clusters`, as plain comparable rows."""
    table, _shapes, _attrs = load_patch_clusters(sae)
    return list(zip(table["feature_ids"], table["cluster"], table["caption"], table["caption_group"], strict=True))


def _captions(sae: Path) -> dict[tuple[int, str], str]:
    """The stored caption of each (feature, cluster) row of `/patch_clusters`."""
    return {(int(feature), cluster): caption for feature, cluster, caption, _group in _caption_columns(sae)}


class TestCaptionStage(unittest.TestCase):
    """The CLI end to end against a stubbed client — no LLM is ever called for real."""

    def setUp(self):
        self.sae = self.enterContext(sae_dir())
        _build_caption_fixture(self.sae)
        self.client = _CountingStubClient()
        self.enterContext(unittest.mock.patch.object(captioning, "_build_client", new=lambda max_attempts: self.client))

    def _run(self, *extra: str) -> None:
        with self.assertLogs(captioning.stage_logger, level="INFO"):
            caption_features.main(["--sae-path", str(self.sae), "--concurrency", "3", *extra])

    def test_a_failing_feature_is_skipped_and_the_others_are_written(self):
        self._run()

        captions = _captions(self.sae)
        properties = load_feature_properties(self.sae)

        for feature_id in CLUSTERED_FEATURES:
            failed = feature_id == _CountingStubClient.FAILING
            self.assertEqual(captions[(feature_id, "cluster 1")], "" if failed else "a flat line")
            self.assertEqual(captions[(feature_id, "diverse")], "")  # never captioned, always blank
            self.assertEqual(properties["caption_title"][feature_id], "" if failed else "t")
            self.assertEqual(properties["caption_status"][feature_id], "" if failed else "ok")
        # Features with no clusters at all keep the unmeasured sentinels.
        self.assertEqual(list(properties["caption_title"][len(CLUSTERED_FEATURES) :]), [""] * 3)

    def test_a_transient_failure_is_retried_inside_the_stage(self):
        """Proves the stage's client carries the retry budget, not just `_build_client` alone."""
        seen: list[dict] = []
        with unittest.mock.patch.object(
            captioning, "_build_client", new=lambda max_attempts: _mock_transport_client(max_attempts, [429, 503], seen)
        ):
            self._run("--concurrency", "1")

        properties = load_feature_properties(self.sae)
        # Two failures retried, then every feature's cluster + summary call: 2 + 3 x 2 requests.
        self.assertEqual(len(seen), 2 + 2 * len(CLUSTERED_FEATURES))
        self.assertEqual(list(properties["caption_status"][: len(CLUSTERED_FEATURES)]), ["ok"] * 3)

    def test_the_per_feature_record_survives_on_disk(self):
        self._run()

        directory = self.sae / "exploration" / "feature_captions" / "feature_0"
        record = json.loads((directory / "caption.json").read_text())

        self.assertEqual(record["clustering"], CLUSTERING_MARKER)  # the marker the reuse check keys off
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["captioned_clusters"], ["cluster 1"])
        self.assertIn("cluster caption", (directory / "prompts.txt").read_text())
        self.assertFalse((self.sae / "exploration" / "feature_captions" / "feature_1").exists())

    def test_the_token_bill_covers_every_captioned_feature(self):
        self._run()

        # Two features captioned, two billed calls each (one cluster + one summary).
        usage = read_caption_usage(self.sae)["gpt-5.6-luna (medium)"]
        self.assertEqual(usage["input_tokens"], 2 * 2 * 10)
        self.assertEqual(usage["cached_input_tokens"], 2 * 2 * 2)
        self.assertEqual(usage["output_tokens"], 2 * 2 * 5)
        self.assertGreater(usage["estimated_usd"], 0)

    def test_a_failed_feature_still_bills_what_it_already_spent(self):
        """R4 regression, end to end through the stage: feature 0's real cluster call succeeds
        (billing tokens) and its summary call then fails, so no caption is produced -- but the
        cluster call's tokens must still show up in /captions and the report's cost table."""

        self.client = _FailsAtSummaryClient()
        # A single feature, single-threaded, so the failing summary call is unambiguously the
        # only one at stake -- nothing else in this run to blur it with.
        with self.assertLogs(captioning.stage_logger, level="ERROR"):
            caption_features.main(["--sae-path", str(self.sae), "--feature-ids", "0", "--concurrency", "1"])

        self.assertEqual(len(self.client.calls), 1)  # the one billed cluster call ("diverse" is never captioned)
        table, _shapes, _attrs = load_patch_clusters(self.sae)
        # No caption was produced -- the feature failed before a record could be written back.
        self.assertTrue((table.loc[table["feature_ids"] == 0, "caption"] == "").all())

        usage = read_caption_usage(self.sae)["gpt-5.6-luna (medium)"]
        self.assertEqual(usage["input_tokens"], 10)
        self.assertEqual(usage["cached_input_tokens"], 2)
        self.assertEqual(usage["output_tokens"], 5)
        self.assertGreater(usage["estimated_usd"], 0)

    def test_a_rerun_reuses_stored_captions_instead_of_re_buying_them(self):
        self._run()
        bought = len(self.client.calls)

        self._run()
        # Only the feature that failed the first time is retried; the successes cost nothing.
        self.assertEqual(len(self.client.calls) - bought, 1)

        self._run("--force")
        self.assertEqual(len(self.client.calls) - bought, 1 + 5)

    def test_a_stored_caption_survives_a_geometricity_rewrite_under_the_same_clustering(self):
        """R2 regression. measure-geometricity's `_write_patch_clusters` rewrites `/patch_clusters`
        from scratch on *every* run it does anything at all -- including one that only widens
        `--max-features` and resumes every already-clustered feature unchanged -- and
        `save_patch_clusters` always resets `caption`/`caption_group` to `""` when it does. The
        reuse decision must therefore not key off that column (it reads empty right after any such
        rewrite, whether or not the clustering itself changed); it must key off the `"clustering"`
        marker recorded in each cached `caption.json` instead, which still matches here."""
        self._run()
        bought = len(self.client.calls)

        # The same rewrite a same-clustering geometricity re-run would do: identical attrs,
        # identical rows, but `caption`/`caption_group` come back blank either way.
        _build_caption_fixture(self.sae)
        self.assertTrue((load_patch_clusters(self.sae)[0]["caption"] == "").all())

        self._run()

        # Only the feature with no caption.json to reuse (it failed the first time) is rebought;
        # features 0 and 2's stored captions still describe this unchanged clustering.
        self.assertEqual(len(self.client.calls) - bought, 1)
        captions = _captions(self.sae)
        for feature_id in CLUSTERED_FEATURES:
            failed = feature_id == _CountingStubClient.FAILING
            self.assertEqual(captions[(feature_id, "cluster 1")], "" if failed else "a flat line")

    def _record(self, feature_id: int) -> dict:
        return json.loads(self._record_path(feature_id).read_text())

    def _record_path(self, feature_id: int) -> Path:
        return self.sae / "exploration" / "feature_captions" / f"feature_{feature_id}" / "caption.json"

    def test_a_record_from_before_the_reuse_key_is_reused_once_and_upgraded(self):
        """Transition: records written before `shapes_sha256` existed (and with the old marker's
        `/mad=inf` tail) must not be re-bought; they are taken at their word and stamped."""
        self._run()
        bought = len(self.client.calls)
        for feature_id in (0, 2):
            record = self._record(feature_id)
            del record["shapes_sha256"]
            record["clustering"] = f"{CLUSTERING_MARKER}/mad=inf"
            self._record_path(feature_id).write_text(json.dumps(record))

        self._run()

        self.assertEqual(len(self.client.calls) - bought, 1)  # only feature 1, which never had a record
        for feature_id in (0, 2):
            record = self._record(feature_id)
            self.assertEqual(record["clustering"], CLUSTERING_MARKER)
            self.assertEqual(len(record["shapes_sha256"]), 64)

    def test_a_different_model_rebuys_instead_of_reusing(self):
        self._run()
        bought = len(self.client.calls)

        self._run("--model", "gpt-5.6-terra")

        # Features 0 and 2 (cluster + summary each) re-bought, plus feature 1's failing cluster call.
        self.assertEqual(len(self.client.calls) - bought, 2 * 2 + 1)
        self.assertEqual(self._record(0)["model"], "gpt-5.6-terra")

    def test_a_changed_shape_under_the_same_clustering_rebuys_that_feature(self):
        """Regression: after a rebuilt index and re-clustering, "cluster 1" of feature 2 can be a
        different shape under identical knobs; its old phrase must not land on the new row."""
        self._run()
        bought = len(self.client.calls)
        table, shapes, _attrs = load_patch_clusters(self.sae)
        medoids = shapes["medoids"].copy()
        medoids[(table["feature_ids"] == 2).to_numpy() & (table["cluster"] == "cluster 1").to_numpy()] = 7.0
        write_patch_clusters(
            self.sae,
            table["feature_ids"].to_numpy(),
            table["cluster"].tolist(),
            patch_size=PATCH_SIZE,
            n_patches=table["n_patches"].to_numpy(),
            fraction=table["fraction"].to_numpy(),
            spread=0.0,
            medoids=medoids,
            attrs=CLUSTERING_ATTRS,
        )

        self._run("--feature-ids", "0,2")

        self.assertEqual(len(self.client.calls) - bought, 2)  # feature 2's cluster + summary, nothing for 0
        self.assertIn("[7.0,", self.client.calls[-2])

    def test_the_written_columns_do_not_depend_on_completion_order(self):
        self._run()
        first = _caption_columns(self.sae)

        # Same work, reversed and staggered so the captions come back in a different order.
        shutil.rmtree(self.sae / "exploration")
        self.sae.joinpath("feature_analysis.h5").unlink()
        _build_caption_fixture(self.sae)
        self.client = _CountingStubClient()
        with unittest.mock.patch.object(captioning, "USAGE_LOG_EVERY", 1):
            self._run("--feature-ids", "2,1,0")

        self.assertEqual(first, _caption_columns(self.sae))
