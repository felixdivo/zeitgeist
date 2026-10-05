"""The shared report machinery in ``zeitgeist.report_html``.

Its one convention for a number that was never measured (``n/a``, never ``nan`` or an unguarded
``nan% (0)``), its NaN-tolerant formatting and plotting helpers, and the stylesheet's class
coverage across every report module that emits markup.
"""

import importlib.util
import re
import subprocess
import sys
import tomllib
import unittest
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from zeitgeist import report_html
from zeitgeist.clustering import sweep_report
from zeitgeist.features import latent_groups_report, report, shape_browser
from zeitgeist.locality import study_report
from zeitgeist.report_html import (
    COMPOSITION_STRIP_CSS,
    STYLE,
    Page,
    annotate_bar_percentages,
    draw_boxplot,
    draw_stacked_hist,
    fill_template,
    fmt_duration,
    fmt_number,
    fmt_percent,
    fmt_sci,
    fmt_threshold,
    fmt_value,
    kv_table,
    load_asset,
    model_display_name,
)


def _source(module_name: str) -> str:
    """A module's source text, located without importing it (a CLI module would pull in torch)."""
    spec = importlib.util.find_spec(module_name)
    assert spec is not None and spec.origin is not None, module_name
    return Path(spec.origin).read_text()


def _emitted_classes(source: str) -> set[str]:
    """Every CSS class a module's source writes as a literal ``class='...'`` attribute."""
    return {name for match in re.findall(r"""class=['"]([A-Za-z0-9 _-]+)['"]""", source) for name in match.split()}


class TestMissingValueFormatting(unittest.TestCase):
    """One convention for "this was never measured", spelled per report rather than per helper."""

    def test_fmt_number_collapses_every_kind_of_missing(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf"), None, "not a number"):
            with self.subTest(value=value):
                self.assertEqual(fmt_number(value), "n/a")
        self.assertEqual(fmt_number(1234.5678), "1235")
        self.assertEqual(fmt_number(0.5, ".3f"), "0.500")
        self.assertEqual(fmt_number(float("nan"), ".3f", missing="--"), "--")

    def test_fmt_percent_scales_and_keeps_the_missing_spelling_bare(self) -> None:
        self.assertEqual(fmt_percent(0.5), "50.0%")
        self.assertEqual(fmt_percent(float("nan")), "n/a")
        self.assertEqual(fmt_percent(float("nan"), missing="--"), "--")

    def test_tables_never_print_nan_or_inf(self) -> None:
        """`fmt_value` is what every `kv_table`/`dataframe_table` cell goes through."""
        self.assertEqual(fmt_value(float("nan")), "n/a")
        self.assertEqual(fmt_value(float("inf")), "n/a")
        self.assertIn("n/a", kv_table({"seconds": float("nan")}))
        self.assertNotIn("nan", kv_table({"seconds": float("nan")}))


class TestReportHtmlGuards(unittest.TestCase):
    """The shared helpers are public, so they have to survive a caller that hands them a NaN."""

    def test_fmt_duration_does_not_take_down_the_report_build(self) -> None:
        # Every caller reads its seconds from an HDF5 attr; an unguarded NaN reached int(nan).
        self.assertEqual(fmt_duration(float("nan")), "n/a")
        self.assertEqual(fmt_duration(float("inf")), "n/a")
        self.assertEqual(fmt_duration(30.0), "30.0s")
        self.assertEqual(fmt_duration(3661.0), "1h 1m")

    def test_bar_annotation_skips_missing_counts(self) -> None:
        fig, ax = plt.subplots()
        ax.bar(["a", "b"], [3.0, 1.0])
        annotate_bar_percentages(ax, np.array([3.0, np.nan]))  # used to raise on set_ylim(nan)
        labels = [str(child.get_text()) for child in ax.texts]
        plt.close(fig)
        self.assertEqual(labels, ["100.0%"])
        self.assertNotIn("nan%", labels)

    def test_bar_annotation_with_nothing_to_annotate_is_a_no_op(self) -> None:
        fig, ax = plt.subplots()
        ax.bar(["a"], [0.0])
        annotate_bar_percentages(ax, np.array([np.nan, np.nan]))
        self.assertEqual(len(ax.texts), 0)
        plt.close(fig)

    def test_kv_table_renders_an_array_valued_attr(self) -> None:
        """`v != ""` is ambiguous for an ndarray; an HDF5 attr can decode to one."""
        html = kv_table({"scope_labels": np.array(["hop 0", "hop 1"]), "empty": "", "absent": None})
        self.assertIn("hop 0", html)
        self.assertNotIn("absent", html)
        self.assertNotIn("empty", html)


class TestReportStyleCoverage(unittest.TestCase):
    """A class name a report emits but nobody defines renders as bare body text, silently.

    ``study_report`` shipped ``callout`` and ``wide`` for months with zero definitions: its "Key
    findings" box read as plain paragraphs and a 10-column table overflowed ``main`` with no
    scrollbar. It calls ``assemble`` without ``extra_style``, so ``report_html.STYLE`` is the whole
    stylesheet and this comparison is exact. ``latent_groups_report`` is checked the same way even
    though it is a section of ``features.report``: the shape browser's ``extra_style`` is only
    present when that report has ``/patch_clusters``, so a class it needs must come from ``STYLE``.

    The other direction -- a rule nobody references any more -- is covered separately below,
    across every module that shares ``report_html``'s stylesheets (``features.report`` and
    ``sweep_report`` each add their own ``extra_style`` on top of ``STYLE``, so a single-module
    scan would false-positive on classes styled by a sibling report). The plotting-only comparison
    modules (``compare/checkpoints.py``, ``compare/studies.py``, ``features/input_max.py``) import
    ``report_html`` for figure helpers and emit no ``class='...'`` markup, so they are not scanned.
    """

    def test_style_only_reports_use_only_classes_the_shared_stylesheet_defines(self) -> None:
        defined = set(re.findall(r"\.([A-Za-z][\w-]*)", STYLE))
        for module in (study_report, latent_groups_report):
            with self.subTest(module=module.__name__):
                used = _emitted_classes(_source(module.__name__))
                self.assertTrue(used, "the class-name scan found nothing, so it is not testing anything")
                self.assertEqual(used - defined, set())

    def test_no_report_module_carries_a_dead_composition_strip_rule(self) -> None:
        """``COMPOSITION_STRIP_CSS`` is exactly the situation where a stale selector goes
        unnoticed: it used to be hand-copied per report (``.sb-strip``, ``.cs-strip``, ...,
        each with its own box model) and was just centralized here, shared by
        ``shape_browser`` (embedded in ``features.report``) and ``sweep_report``. A
        literal ``class='...'`` regex can't see it -- every one of its classes is assigned from
        JavaScript (``el(tag, cls)``, ``'strip-seg ' + seg.cls``, ``classList.add(...)``), so
        this checks whether each selector's *name* appears anywhere in the combined source of
        every module that can ship it, catching both a rule nothing references any more and a
        class a report assigns that the shared sheet no longer styles.

        Deliberately scoped to ``STYLE`` + ``COMPOSITION_STRIP_CSS`` only, not each report's own
        extra ``_BROWSER_STYLE`` -- those additionally template per-cluster classes at runtime
        (``'sb-c' + (i % 6)``, ``'cs-seg-' + (index % RAMP)``), which a static scan can't
        resolve without false positives.

        ``report_html`` is scanned alongside the reports because it emits markup of its own
        (``figures_block``, ``figures_block_stacked``, ``section``), so a class only it writes
        is live even though no report module names it.
        """
        modules = [
            m.__name__ for m in (report_html, study_report, report, shape_browser, sweep_report, latent_groups_report)
        ]
        modules.append("zeitgeist.locality.examples")  # the study's example-gallery section
        # The report scripts moved out of the modules into ``report_assets/*.js``: still sources of class names.
        scripts = (Path(report_html.__file__).parent / "report_assets").glob("*.js")
        combined_source = "\n".join([*(_source(name) for name in modules), *(p.read_text() for p in scripts)])
        defined = set(re.findall(r"\.([A-Za-z][\w-]*)", STYLE + COMPOSITION_STRIP_CSS))
        dead = {name for name in defined if not re.search(rf"\b{re.escape(name)}\b", combined_source)}
        self.assertEqual(dead, set())


class TestMathtextNumbers(unittest.TestCase):
    """A threshold rendered to one significant digit misstates itself: 1/1024 is not 10^-3."""

    def test_two_significant_digits(self) -> None:
        self.assertEqual(fmt_sci(2.5e-6), r"$\mathdefault{2.5} \times 10^{-6}$")
        self.assertEqual(fmt_sci(1 / 1024), r"$\mathdefault{9.8} \times 10^{-4}$")

    def test_powers_of_ten_and_whole_mantissas_stay_clean(self) -> None:
        self.assertEqual(fmt_sci(1e-6), "$10^{-6}$")
        self.assertEqual(fmt_sci(3e-6), r"$\mathdefault{3} \times 10^{-6}$")

    def test_threshold_no_longer_rounds_to_the_next_power_of_ten(self) -> None:
        rendered = fmt_threshold(">", 1 / 1024)
        self.assertEqual(rendered, r"$> \mathdefault{9.8} \times 10^{-4}$ (1 per 1,024 tokens)")
        self.assertEqual(fmt_threshold(">=", 1e-6), r"$\geq 10^{-6}$ (1 per 1,000,000 tokens)")


class TestPage(unittest.TestCase):
    def test_sections_and_nav_stay_in_step(self) -> None:
        page = Page()
        page.add("a", "Alpha", "<p>one</p>", badge="12s")
        page.add("skipped", "Skipped", "")  # an empty body adds neither a section nor a nav link
        page.add("b", "Beta & co", "<p>two</p>")
        document = page.render("<h1>Head</h1>")
        self.assertEqual(re.findall(r"<a href='#(\w+)'>", document), ["a", "b"])
        self.assertEqual(re.findall(r"<section id='(\w+)'>", document), ["a", "b"])
        self.assertIn("Beta &amp; co", document)
        self.assertIn("<span class='badge'>12s</span>", document)
        self.assertRegex(page.generated, r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC$")


class TestPlotHelpers(unittest.TestCase):
    def test_stacked_hist_skips_empty_and_unlisted_layers(self) -> None:
        fig, ax = plt.subplots()
        try:
            values = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
            keys = np.array(["a", "a", "b", "b", "dead"], dtype=object)
            draw_stacked_hist(ax, values, keys, ["a", "b", "c"], colors=["r", "g", "b"], labels=["A", "B", "C"])
            labels = [handle.get_label() for handle in ax.get_legend_handles_labels()[0]]
            self.assertEqual(labels, ["A", "B"])  # "c" is empty, "dead" not in the order
            self.assertLess(ax.get_xlim()[1], 100.0)  # the unlisted value does not stretch the bins
        finally:
            plt.close(fig)

    def test_stacked_hist_accepts_explicit_shared_edges(self) -> None:
        """Given edges, every panel bins identically -- the bars' edges are exactly those passed in."""
        fig, ax = plt.subplots()
        try:
            edges = np.array([0.0, 1.0, 2.0, 5.0])
            draw_stacked_hist(
                ax, np.array([0.5, 1.5, 4.0]), np.array(["a", "a", "a"]), ["a"], colors=["r"], labels=["A"], bins=edges
            )
            lefts = sorted({round(patch.get_x(), 9) for patch in ax.patches})
            self.assertEqual(lefts, [0.0, 1.0, 2.0])
        finally:
            plt.close(fig)

    def test_boxplot_emits_no_deprecation_warning(self) -> None:
        fig, ax = plt.subplots()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                draw_boxplot(ax, [np.arange(5.0), np.arange(3.0)], ["x", "y"], ["#4C78A8", "#888888"])
        finally:
            plt.close(fig)


def test_importing_report_html_keeps_an_already_selected_backend() -> None:
    """The notebook helpers import ``report_html``; it must not force Agg on a kernel that already
    picked a backend (Jupyter's inline one would stop displaying figures)."""
    code = (
        "import matplotlib; matplotlib.use('svg'); import zeitgeist.notebook; "
        "assert matplotlib.get_backend() == 'svg', matplotlib.get_backend()"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_model_display_name_comes_from_the_adapter_and_falls_back_to_the_raw_id() -> None:
    assert model_display_name("amazon/chronos-2") == "Chronos-2"
    assert model_display_name("autogluon/chronos-2-synth") == "Chronos-2 Synth"  # the radar's spelling
    assert model_display_name("tirex2") == "TiRex-2"  # a slug resolves too
    assert model_display_name("/some/local/finetune") == "/some/local/finetune"


def test_report_html_stays_torch_free_until_a_model_name_is_looked_up() -> None:
    """The notebook helpers import ``report_html``; the adapter registry (torch) is loaded lazily."""
    code = (
        "import sys; import zeitgeist.report_html as r; assert 'torch' not in sys.modules; "
        "assert r.model_display_name('amazon/chronos-2') == 'Chronos-2'"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


class TestReportAssets:
    """The CSS/JS live in ``zeitgeist/report_assets`` and are inlined at render time."""

    ASSET_DIR = Path(report_html.__file__).parent / "report_assets"

    def test_every_asset_loads_and_is_registered_as_package_data(self) -> None:
        pyproject = tomllib.loads((Path(report_html.__file__).parents[1] / "pyproject.toml").read_text())
        globs = pyproject["tool"]["setuptools"]["package-data"]["zeitgeist"]
        files = sorted(path for path in self.ASSET_DIR.iterdir() if path.is_file())
        assert files
        for path in files:
            assert load_asset(path.name) == path.read_text(encoding="utf-8")
            assert any(path.match(glob) for glob in globs), f"{path.name} is not covered by package-data"

    def test_the_shared_constants_are_the_asset_files(self) -> None:
        assert load_asset("report.css") == report_html.STYLE
        assert load_asset("nav.js") == report_html.NAV_SCRIPT
        assert load_asset("shape_chart.js") == report_html.SHAPE_CHART_JS

    def test_fill_template_replaces_every_placeholder_and_refuses_a_mismatch(self) -> None:
        assert fill_template("a {{x}} b {{x}} {{y}}", x=1, y="z") == "a 1 b 1 z"
        with pytest.raises(KeyError, match=r"no .*placeholder"):
            fill_template("a {{x}}", x=1, y=2)
        with pytest.raises(KeyError, match="unfilled"):
            fill_template("a {{x}} {{y}}", x=1)

    def test_a_page_is_self_contained(self) -> None:
        page = Page()
        page.add("a", "Alpha", "<p>one</p>")
        document = page.render("<h1>Head</h1>")
        assert "<style>" in document and "<script>" in document
        assert "<link" not in document and "<script src" not in document
        assert STYLE in document and report_html.NAV_SCRIPT in document
