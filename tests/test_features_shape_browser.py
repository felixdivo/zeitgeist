"""Tests for the report's inline shape-cluster browser.

Builds a tiny synthetic SAE analysis file (``/properties`` + ``/patch_clusters`` + ``/input_max``)
and checks the things that are easy to get wrong and expensive to discover in a 4 MB report: the
section is conditional on the geometricity stage having run, the embedded JSON is both valid and
un-closable (LLM captions carrying ``</script>`` must not escape their element), the payload stays
inside its size budget, and the three signals the reader navigates by — which latents the list
shows by default, which cluster lines are drawn as uncertain, and which color names which medoid —
are emitted the way the widget's CSS and JS expect. The JS itself is not executed here (the page was
checked in a real browser), so its source is pinned only where Python and JS must agree: the
payload's column indices, caption text going through ``textContent``, and the palette/dash CSS.
"""

import json
import re
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from conftest import sae_dir, write_patch_clusters

from zeitgeist.features import shape_browser
from zeitgeist.features.latent_groups import LatentGroups
from zeitgeist.features.shape_browser import build_shape_browser
from zeitgeist.io import (
    load_feature_properties,
    save_input_max_patches,
    upsert_patch_cluster_columns,
    upsert_properties_columns,
)
from zeitgeist.report_html import CLUSTER_COLORS, COMPOSITION_STRIP_CSS, COMPOSITION_STRIP_JS, load_asset

D_SAE = 6
PATCH_SIZE = 16

# One caption is hostile on purpose: it is LLM output, and each of its payloads — an
# element-closing end tag, an HTML comment-open, and a U+2028 line terminator — must survive as
# *text*, not as markup and not as a broken JS parse.
HOSTILE_CAPTION = "a spike </script><img src=x onerror=alert(1)> then a dip\u2028and a comment <!--"


def _properties(sae: Path) -> None:
    """Six latents: three clustered + captioned, one clustered but uncaptioned, two empty
    (a dead latent and one with too few patches) that must still get a payload row."""
    upsert_properties_columns(
        sae,
        {
            "frequency_class": np.array(["common", "common", "common", "common", "dead", "common"], dtype=object),
            "geometricity_label": np.array(["mono", "duo", "poly", "mono", "", ""], dtype=object),
            "geometricity_status": np.array(["ok", "ok", "ok", "ok", "dead", "too_few_patches"], dtype=object),
            "geometricity_n_patches": np.array([40, 30, 20, 10, -1, 3], dtype=np.int64),
            "scope_label": np.array(["hop 0", "hop 1", "nonlocal", "hop 2", "", "nonlocal"], dtype=object),
            "caption_title": np.array(["smooth downward slopes", "two-sided spikes", "", "", "", ""], dtype=object),
            "caption_status": np.array(["ok", "ok", "too_fragmented", "no_clusters", "", ""], dtype=object),
        },
    )


def _patch_clusters(sae: Path) -> None:
    """Four clustered latents; latent 0 also carries a sub-1% cluster that must be dropped."""
    rng = np.random.default_rng(0)
    write_patch_clusters(
        sae,
        [0, 0, 0, 1, 1, 2, 3],
        ["cluster 6", "cluster 2", "diverse", "cluster 0", "diverse", "cluster 1", "cluster 0"],
        patch_size=PATCH_SIZE,
        n_patches=[30, 9, 1, 25, 5, 20, 10],
        fraction=[0.73, 0.265, 0.005, 0.8, 0.2, 1.0, 1.0],
        spread=[1.2, 2.0, 4.0, 1.5, 3.0, 2.5, 1.0],
        medoids=rng.normal(size=(7, PATCH_SIZE)).astype(np.float32),
        envelope_lo=rng.normal(size=(7, PATCH_SIZE)).astype(np.float32) - 1,
        envelope_hi=rng.normal(size=(7, PATCH_SIZE)).astype(np.float32) + 1,
        attrs={"patch_size": PATCH_SIZE, "metric": "dtw"},
    )
    upsert_patch_cluster_columns(
        sae,
        {
            "caption": np.array(
                [HOSTILE_CAPTION, "a slow dip", "", "an upward trend", "", "a sharp spike", ""], dtype=object
            ),
            "caption_group": np.array(["slopes", "slopes", "", "trends", "", "spikes", ""], dtype=object),
        },
    )


def _input_max(sae: Path) -> None:
    """Latent 0 gets two seeds (so the UI has something to switch between), latent 2 one."""
    rng = np.random.default_rng(1)
    save_input_max_patches(
        sae,
        feature_ids=np.array([0, 0, 2], dtype=np.int64),
        seeds=np.array([0, 1, 0], dtype=np.int32),
        token_ids=np.array([3, 7, 1], dtype=np.int16),
        patches=rng.normal(size=(3, PATCH_SIZE)).astype(np.float32),
        best_objective=np.array([0.91, 0.88, 0.95], dtype=np.float32),
        attrs={"patch_size": PATCH_SIZE, "steps": 200},
    )


def _build(sae: Path) -> None:
    _properties(sae)
    _patch_clusters(sae)
    _input_max(sae)


_BLOB = re.compile(r'<script type="application/json" id="shape-data">(.*?)</script>', re.DOTALL)


def _blob(body: str) -> str:
    match = _BLOB.search(body)
    assert match is not None, "no shape-data script element in the body"
    return match.group(1)


def _payload(body: str) -> dict:
    """Parse the blob back out of the emitted HTML exactly as the browser's JSON.parse would."""
    return json.loads(_blob(body))


def _js_indices(script: str, prefix: str) -> dict[str, int]:
    """The ``F_*`` (latent row) or ``C_*`` (cluster row) column-index constants the script reads the
    payload with, parsed out of its ``var`` declaration whatever the formatting."""
    declaration = re.search(rf"var ({prefix}_\w+ ?= ?\d+(?:, ?{prefix}_\w+ ?= ?\d+)*);", script)
    assert declaration is not None, f"no {prefix}_* index declaration in the script"
    return {name: int(value) for name, value in re.findall(r"(\w+) ?= ?(\d+)", declaration.group(1))}


class TestShapeBrowser(unittest.TestCase):
    def test_absent_without_patch_clusters(self) -> None:
        with sae_dir() as sae:
            _properties(sae)
            self.assertIsNone(build_shape_browser(sae, load_feature_properties(sae)))

    def test_structure_and_rows(self) -> None:
        with sae_dir() as sae:
            _build(sae)
            result = build_shape_browser(sae, load_feature_properties(sae))
            self.assertIsNotNone(result)
            _style, body, script = result

            # The pieces the report needs, and the no-JS / ARIA scaffolding.
            self.assertIn('id="shape-data"', body)
            self.assertIn('role="tablist"', body)
            self.assertIn('role="listbox"', body)
            self.assertIn('role="tabpanel"', body)
            self.assertIn("<noscript>", body)
            self.assertIn("needs-js", body)
            self.assertIn("textContent", script)  # captions reach the DOM as text, never as markup

            payload = _payload(body)
            self.assertEqual(payload["patch_size"], PATCH_SIZE)
            self.assertTrue(payload["env"])
            self.assertTrue(payload["has_input_max"])

            # One row per /properties row — dead and too_few_patches latents included, so that
            # searching for them explains why they are empty instead of coming up blank.
            self.assertEqual(len(payload["features"]), D_SAE)
            self.assertEqual([f[0] for f in payload["features"]], list(range(D_SAE)))
            self.assertEqual(payload["features"][4][7], [])  # dead: no clusters
            self.assertEqual(payload["features"][5][7], [])  # too_few_patches: no clusters
            self.assertEqual(payload["status"][payload["features"][4][3]], "dead")

            # Enum dictionaries, with index 0 reserved for "absent".
            self.assertEqual(payload["geo"][0], "")
            self.assertEqual(sorted(payload["geo"]), ["", "duo", "mono", "poly"])
            local = [payload["scopes"][i] for i in payload["local_scopes"]]
            self.assertEqual(sorted(local), ["hop 0", "hop 1", "hop 2"])

            # Latent 0: "cluster 6" stored as the bare int, "diverse" as a literal, and its
            # 0.5%-of-patches cluster dropped by the size cap (and counted).
            feature0 = payload["features"][0]
            self.assertEqual([c[0] for c in feature0[7]], [6, 2])
            self.assertEqual(feature0[9], 1)
            self.assertEqual(feature0[6], 40)
            self.assertEqual(len(feature0[7][0][3]), PATCH_SIZE)
            self.assertEqual(len(feature0[7][0][7]), PATCH_SIZE)  # envelope lo
            self.assertEqual(len(feature0[7][0][8]), PATCH_SIZE)  # envelope hi
            self.assertEqual(payload["features"][1][7][1][0], "diverse")

            # Absent values are the 0 sentinel, never null.
            self.assertEqual(payload["features"][3][5], 0)  # no caption title
            self.assertEqual(payload["features"][3][7][0][4], 0)  # no cluster caption
            self.assertEqual(payload["features"][3][8], 0)  # no input-max runs
            self.assertNotIn("null", _blob(body))

            # Input-max rows: two seeds for latent 0, one for latent 2.
            self.assertEqual([run[0] for run in payload["features"][0][8]], [0, 1])
            self.assertEqual(len(payload["features"][2][8]), 1)
            self.assertEqual(len(payload["features"][0][8][0][3]), PATCH_SIZE)

            # Medoids are stored at the 2 dp the captioning LLM was shown.
            for value in feature0[7][0][3]:
                self.assertEqual(round(float(value), 2), float(value))

    def test_script_reads_the_payload_at_the_columns_python_writes(self) -> None:
        """The JS indexes each latent row and cluster row by hard-coded column constants, while the
        payload builder lays the rows out positionally: a column added on one side only would shift
        every field after it. Each index below is the one the payload assertions in this file use."""
        with sae_dir() as sae:
            _build(sae)
            _style, body, script = build_shape_browser(sae, load_feature_properties(sae))
            payload = _payload(body)

            latent = _js_indices(script, "F")
            self.assertEqual(latent["F_ID"], 0)
            self.assertEqual(payload["features"][3][latent["F_ID"]], 3)
            self.assertEqual(latent["F_TITLE"], 5)
            self.assertEqual(payload["features"][0][latent["F_TITLE"]], "smooth downward slopes")
            self.assertEqual(latent["F_CL"], 7)
            self.assertEqual(payload["features"][0][latent["F_CL"]][0][0], 6)
            self.assertEqual(latent["F_IM"], 8)
            self.assertEqual([run[0] for run in payload["features"][0][latent["F_IM"]]], [0, 1])
            self.assertEqual(latent["F_DROP"], 9)
            self.assertEqual(payload["features"][0][latent["F_DROP"]], 1)
            self.assertEqual(latent["F_FREQ"], 10)
            self.assertEqual(payload["freq"][payload["features"][4][latent["F_FREQ"]]], "dead")
            self.assertEqual(latent["F_GROUP"], len(payload["features"][0]) - 1)  # the trailing groupIdx

            cluster = _js_indices(script, "C")
            self.assertEqual(cluster["C_MED"], 3)
            self.assertEqual(len(payload["features"][0][7][0][cluster["C_MED"]]), PATCH_SIZE)
            self.assertEqual(cluster["C_CAP"], 4)
            self.assertEqual(payload["features"][0][7][0][cluster["C_CAP"]], HOSTILE_CAPTION)
            self.assertEqual(cluster["C_LO"], 7)
            self.assertEqual(cluster["C_HI"], 8)
            self.assertEqual(len(payload["features"][0][7][0][cluster["C_HI"]]), PATCH_SIZE)

    def test_hostile_caption_is_neutralized_but_round_trips(self) -> None:
        with sae_dir() as sae:
            _build(sae)
            _style, body, _script = build_shape_browser(sae, load_feature_properties(sae))

            # Escaping rule 1: the caption's end tag cannot close the script element, and its
            # comment-open cannot flip the tokenizer into the double-escaped state.
            self.assertNotIn("</script><img", body)
            self.assertIn("<\\/script>", body)
            self.assertIn("<\\u0021--", body)
            self.assertNotIn("\u2028", body)
            # Exactly one script element, so nothing broke out of the blob.
            self.assertEqual(body.count("<script"), 1)
            self.assertEqual(body.count("</script>"), 1)

            # ...and the escaping is lossless: JSON.parse (json.loads here) sees the original text.
            payload = _payload(body)
            self.assertEqual(payload["features"][0][7][0][4], HOSTILE_CAPTION)

    def test_envelope_switch_shrinks_payload(self) -> None:
        with sae_dir() as sae:
            _build(sae)
            frame = load_feature_properties(sae)
            _s, with_env, _js = build_shape_browser(sae, frame)
            _s, without_env, _js = build_shape_browser(sae, frame, with_envelope=False)

            full = _payload(with_env)
            lean = _payload(without_env)
            self.assertTrue(full["env"])
            self.assertFalse(lean["env"])
            self.assertEqual(len(full["features"][0][7][0]), 9)
            self.assertEqual(len(lean["features"][0][7][0]), 7)  # lo/hi simply absent
            self.assertLess(len(_blob(without_env)), len(_blob(with_env)))

    def test_max_features_caps_by_patch_count(self) -> None:
        with sae_dir() as sae:
            _build(sae)
            _s, body, _js = build_shape_browser(sae, load_feature_properties(sae), max_features=2)
            payload = _payload(body)
            self.assertTrue(payload["capped"])
            self.assertEqual(payload["n_total"], D_SAE)
            self.assertEqual([f[0] for f in payload["features"]], [0, 1])  # the two busiest
            self.assertIn("busiest", body)

    def test_payload_size_budget(self) -> None:
        """Size regression guard. The fixture is 6 latents x 16-point patches; the real budget is
        ~1.6 KB/latent with envelopes, so a change that inflates the encoding shows up here long
        before it costs megabytes on a 4608-latent SAE."""
        with sae_dir() as sae:
            _build(sae)
            _s, body, _js = build_shape_browser(sae, load_feature_properties(sae))
            per_feature = len(_blob(body).encode("utf-8")) / D_SAE
            self.assertLess(per_feature, 1400, f"payload grew to {per_feature:.0f} B/latent")

    def test_over_budget_build_degrades_in_order(self) -> None:
        """A payload past the budget rebuilds without envelopes, then without the leftover-cluster
        shapes, and says in prose what it gave up. The fixture is ~5.0 KB with envelopes and
        ~4.1 KB without (the latent-group table's empty-but-present ``groups[]`` key and each
        row's trailing sentinel ``groupIdx`` add a little to both, even for this groupless SAE),
        so budget 4500 takes exactly one step down and 3000 takes two."""
        with sae_dir() as sae:
            _build(sae)
            frame = load_feature_properties(sae)

            for budget, expected_omitted in ((4500, ["the min-max envelope bands"]), (3000, None)):
                with self.subTest(budget=budget):
                    with mock.patch.object(shape_browser, "PAYLOAD_BUDGET_BYTES", budget):
                        _s, body, _js = build_shape_browser(sae, frame)
                    payload = _payload(body)
                    self.assertFalse(payload["env"])
                    self.assertIn("not embedded", body)
                    if expected_omitted is not None:
                        self.assertEqual(payload["omitted"], expected_omitted)
                    else:
                        self.assertEqual(len(payload["omitted"]), 2)
                        # The diverse row survives (its fraction is the unexplained share);
                        # only its shape goes.
                        diverse = payload["features"][1][7][1]
                        self.assertEqual(diverse[0], "diverse")
                        self.assertEqual(diverse[3], 0)
                        self.assertNotEqual(payload["features"][1][7][0][3], 0)

    def test_non_frequent_latents_are_in_the_payload_but_off_by_default(self) -> None:
        """The frequency filter: dead/rare latents still ship (so #712 is findable) but the list
        starts on the common/dense ones, and the row-level ``freqIdx`` is what the select reads."""
        with sae_dir() as sae:
            _build(sae)
            _s, body, _js = build_shape_browser(sae, load_feature_properties(sae))

            # Fourth control, next to the other three.
            bar = body.split('<div class="sb-bar">')[1].split("</div>")[0]
            self.assertIn('<select id="sb-freq" aria-label="Filter by frequency class"></select>', bar)
            self.assertIn('id="sb-im-only"', bar)

            payload = _payload(body)
            self.assertTrue(payload["has_freq"])
            self.assertEqual(payload["n_frequent"], D_SAE - 1)
            # Fixture frequency is [common]*4 + [dead] + [common]; latent 4 is the dead one.
            freq_names = [payload["freq"][f[10]] for f in payload["features"]]
            self.assertEqual(freq_names, ["common", "common", "common", "common", "dead", "common"])
            self.assertEqual(len(payload["features"][0]), 12)  # ...+ trailing groupIdx (flat SAE: 0)

            # The filter reads frequency_class, not geometricity_status: latent 5 is
            # too_few_patches (so it has no clusters) but it is common, so it must stay in the
            # default list.
            self.assertEqual(payload["status"][payload["features"][5][3]], "too_few_patches")
            self.assertEqual(payload["freq"][payload["features"][5][10]], "common")

            # ...and "searching #712 says why it is empty": the rows the filter hides are counted
            # and named in a note under the list.
            self.assertIn('id="sb-freqnote"', body)
            self.assertIn("the other 1 are dead or rare", body)

    def test_without_frequency_class_everything_counts_as_frequent(self) -> None:
        """A frame with no ``frequency_class`` column means build-index never ran — not that the
        SAE is dead. Every latent stays listed and the section says so via ``has_freq``."""
        with sae_dir() as sae:
            _build(sae)
            frame = load_feature_properties(sae).drop(columns=["frequency_class"])
            _s, body, _js = build_shape_browser(sae, frame)
            payload = _payload(body)
            self.assertFalse(payload["has_freq"])
            self.assertEqual(payload["n_frequent"], D_SAE)
            self.assertEqual([f[10] for f in payload["features"]], [0] * D_SAE)
            self.assertNotIn("are dead or rare", body)

    def test_without_groups_the_filter_is_hidden_and_every_row_reads_0(self) -> None:
        """Regression guard: a flat SAE (no ``groups=`` passed, exactly how the report calls this
        today) must render exactly as it always has, plus the one inert ``groupIdx`` field every
        row now carries."""
        with sae_dir() as sae:
            _build(sae)
            _s, body, _js = build_shape_browser(sae, load_feature_properties(sae))
            payload = _payload(body)

            self.assertEqual(payload["groups"], [])
            self.assertEqual([f[11] for f in payload["features"]], [0] * D_SAE)

            # Hidden, not absent: the select tag is still emitted (so a report that later gets a
            # grouped checkpoint doesn't change its filter-bar layout) but carries the boolean
            # `hidden` attribute -- the same mechanism the input-max/dead-latent filters use to
            # hide a control whose stage never ran, just decided here in Python from the payload
            # rather than by the startup script, since `_browser_html` already has `payload` in
            # hand before any JS runs.
            self.assertIn('<select id="sb-group" aria-label="Filter by latent group" hidden></select>', body)
            self.assertNotIn('<select id="sb-group" aria-label="Filter by latent group"></select>', body)

    def test_uncaptioned_clusters_are_drawn_dotted(self) -> None:
        """Style is never the only signal, but an uncaptioned cluster's line must not read as a
        confident prototype — nor be confusable with the input-max overlay's coarser dashes."""
        with sae_dir() as sae:
            _build(sae)
            style, body, script = build_shape_browser(sae, load_feature_properties(sae))

            self.assertIn("sb-nocap { stroke-dasharray:2 2; }", style)
            self.assertIn("stroke-dasharray:5 3", style)  # the input-max rhythm, deliberately apart
            self.assertIn("sb-nocap", script)  # applied by the script off the caption slot
            # The text fallbacks stay, so the dash is never the only carrier of the fact.
            self.assertIn("(not captioned)", script)
            self.assertIn("(this cluster was not captioned)", script)

            # The fixture really does contain an uncaptioned cluster to draw dotted (latent 3).
            payload = _payload(body)
            self.assertEqual(payload["features"][3][7][0][4], 0)

    def test_cluster_headers_take_their_medoid_color(self) -> None:
        """``.sb-t{i}`` is the text twin of the ``.sb-c{i}`` stroke, darkened only as far as body
        text on the white card needs — the stroke/fill/swatch keep the plot's exact hex."""
        with sae_dir() as sae:
            _build(sae)
            style, _body, _script = build_shape_browser(sae, load_feature_properties(sae))

            for i, color in enumerate(CLUSTER_COLORS):
                self.assertIn(f".sb-c{i} {{ stroke:{color}; }}", style)
                self.assertIn(f".sb .sb-t{i} {{ color:", style)
                text_color = style.split(f".sb .sb-t{i} {{ color:")[1].split(";")[0]
                self.assertGreaterEqual(shape_browser._contrast(text_color, "#ffffff"), 4.5)
            self.assertEqual(style.count(".sb .sb-t"), len(CLUSTER_COLORS))

    def test_diverse_medoid_is_gray_everywhere_a_color_would_be(self) -> None:
        """The SVG line, its envelope band and the legend swatch take a diverse cluster's color
        from the same gray class as the strip and facts list, so a reader never sees the diverse
        medoid drawn in a numbered cluster's borrowed hue."""
        with sae_dir() as sae:
            _build(sae)
            style, body, _script = build_shape_browser(sae, load_feature_properties(sae))

            # sb-strip-div is the one shared gray: it must color more than just the strip
            # segment's background now, or the SVG stroke/fill would fall back to the default.
            self.assertIn("stroke:#bbb", style)
            self.assertIn("fill:#bbb", style)

            # Feature 1 carries a diverse cluster with a real medoid (see _patch_clusters), so
            # there is a drawn diverse line for that gray to color.
            payload = _payload(body)
            diverse = payload["features"][1][7][1]
            self.assertEqual(diverse[0], "diverse")
            self.assertIsInstance(diverse[3], list)  # a real medoid, not the 0 sentinel

    def test_every_script_template_placeholder_is_substituted(self) -> None:
        """``_BROWSER_SCRIPT`` is a template (page size, shared chart JS); a placeholder left in it
        is a ``ReferenceError`` at page load."""
        self.assertIsNone(re.search(r"__[A-Z_]+__|\{\{\w+\}\}", shape_browser._BROWSER_SCRIPT))
        self.assertIn(f"var PAGE = {shape_browser.LIST_PAGE_SIZE};", shape_browser._BROWSER_SCRIPT)
        self.assertIn("function xAt(", shape_browser._BROWSER_SCRIPT)  # report_html.SHAPE_CHART_JS spliced in

    def test_style_and_script_are_the_asset_files_plus_the_palette(self) -> None:
        with sae_dir() as sae:
            _build(sae)
            style, _body, script = build_shape_browser(sae, load_feature_properties(sae))
        self.assertTrue(style.startswith(COMPOSITION_STRIP_CSS + load_asset("shape_browser.css")))
        self.assertTrue(style.endswith(shape_browser._PALETTE_CSS))
        self.assertTrue(script.startswith(COMPOSITION_STRIP_JS))


class TestPayloadIsKeyedByFeatureId(unittest.TestCase):
    """Every per-latent field must be looked up by ``feature_id``, never by row position.

    ``load_feature_properties`` happens to number its rows ``0..d_sae-1`` today, which made the
    two indistinguishable. If that ever stops holding -- a filtered frame, a sharded one -- a
    positional lookup silently gives every latent another latent's class, scope, status and
    title, and the old ``if fid < len(labels)`` guards turned the loud version of that failure
    into the silent one.
    """

    def test_offset_feature_ids_still_carry_their_own_labels(self) -> None:
        properties = pd.DataFrame(
            {
                "feature_id": [100, 101, 102],
                "geometricity_label": ["mono", "duo", "poly"],
                "geometricity_status": ["ok", "ok", "too_few_patches"],
                "scope_label": ["hop 0", "hop 1", "nonlocal"],
                "caption_title": ["first", "second", "third"],
                "caption_status": ["ok", "ok", ""],
                "geometricity_n_patches": [40, 30, 3],
                "frequency_class": ["common", "common", "common"],
            }
        )
        clusters = pd.DataFrame(
            {
                "feature_id": [100, 101],
                "cluster": ["cluster 0", "cluster 0"],
                "rank": [0, 0],
                "n_patches": [40, 30],
                "fraction": [1.0, 1.0],
                "spread": [1.0, 2.0],
                "caption": ["a", "b"],
                "caption_group": ["g", "g"],
            }
        )
        shapes = {"medoids": np.zeros((2, PATCH_SIZE), dtype=np.float32)}
        payload = shape_browser._build_payload(
            properties, clusters, shapes, None, patch_size=PATCH_SIZE, with_envelope=False, max_features=None
        )
        geo, scopes, titles = payload["geo"], payload["scopes"], payload["features"]
        by_id = {row[0]: row for row in titles}
        self.assertEqual(sorted(by_id), [100, 101, 102])
        self.assertEqual(geo[by_id[100][1]], "mono")
        self.assertEqual(geo[by_id[102][1]], "poly")
        self.assertEqual(scopes[by_id[101][2]], "hop 1")
        self.assertEqual(by_id[102][5], "third")
        # ...and the latent with no clusters is still in the payload, with its own status.
        self.assertEqual(payload["status"][by_id[102][3]], "too_few_patches")


class TestLatentGroupsInBrowser(unittest.TestCase):
    """Matryoshka/T-SAE latent-group labelling and filtering — the counterpart of the flat-SAE
    regression guard in ``TestShapeBrowser.test_without_groups_the_filter_is_hidden_and_every_row_reads_0``."""

    _GROUPS = LatentGroups(architecture="tsae", d_sae=3072, boundaries=(614, 3072), k=None, extra={})

    def test_payload_group_table_and_index_match_group_of(self) -> None:
        """Direct ``_build_payload`` unit test at the real d_sae, so the boundary pin below means
        what it says rather than being an artifact of a tiny fixture."""
        properties = pd.DataFrame(
            {
                "feature_id": [0, 613, 614, 3071],
                "geometricity_label": ["mono", "mono", "mono", "mono"],
                "geometricity_status": ["ok", "ok", "ok", "ok"],
                "scope_label": ["hop 0", "hop 0", "hop 0", "hop 0"],
                "caption_title": ["", "", "", ""],
                "caption_status": ["", "", "", ""],
                "geometricity_n_patches": [1, 1, 1, 1],
                "frequency_class": ["common", "common", "common", "common"],
            }
        )
        clusters = pd.DataFrame({"feature_id": np.array([], dtype=np.int64)})
        shapes = {"medoids": np.zeros((0, PATCH_SIZE), dtype=np.float32)}

        payload = shape_browser._build_payload(
            properties,
            clusters,
            shapes,
            None,
            patch_size=PATCH_SIZE,
            with_envelope=False,
            max_features=None,
            groups=self._GROUPS,
        )

        self.assertEqual(payload["groups"], ["", *self._GROUPS.labels])
        by_id = {row[0]: row for row in payload["features"]}
        expected = self._GROUPS.group_of(np.array([0, 613, 614, 3071]))
        for fid, exp_group in zip([0, 613, 614, 3071], expected, strict=True):
            self.assertEqual(by_id[fid][-1], int(exp_group) + 1)

        # Pin the boundary exactly: 613 is the last latent of group 0, 614 the first of group 1.
        self.assertEqual(by_id[613][-1], 1)
        self.assertEqual(by_id[614][-1], 2)

    def test_build_shape_browser_renders_visible_populated_select(self) -> None:
        with sae_dir() as sae:
            _build(sae)
            groups = LatentGroups(architecture="tsae", d_sae=D_SAE, boundaries=(2, D_SAE), k=None, extra={})
            _s, body, _js = build_shape_browser(sae, load_feature_properties(sae), groups=groups)
            payload = _payload(body)

            self.assertEqual(payload["groups"], ["", *groups.labels])
            self.assertIn('<select id="sb-group" aria-label="Filter by latent group"></select>', body)
            self.assertNotIn('<select id="sb-group" aria-label="Filter by latent group" hidden></select>', body)
            # The <option>s themselves are written by client-side JS (fillSelect), which the tests
            # here cannot run -- but every label it would use is already in the emitted blob.
            for label in groups.labels:
                self.assertIn(label, body)
            self.assertIn("g0 [0:2] · temporal", body)  # T-SAE's group 0 says so in its own label

            # Every feature row's groupIdx matches LatentGroups.group_of for its id.
            expected = groups.group_of(np.array([f[0] for f in payload["features"]]))
            self.assertEqual([f[-1] for f in payload["features"]], [int(g) + 1 for g in expected])
