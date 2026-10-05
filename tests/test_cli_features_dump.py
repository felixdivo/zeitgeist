"""``zeitgeist features dump``: reads back the tables behind the report (which writes none itself).

Each test goes through ``dump_main`` -- the real CLI entry point, argv and all -- rather than the
loader underneath, on the synthetic analysis file ``test_features_report.py`` builds.
"""

import io
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from conftest import sae_dir
from test_features_report import PATCH_SIZE, _build_analysis_file

from zeitgeist.cli.features.dump import main as dump_main
from zeitgeist.io import load_feature_properties, load_patch_clusters


class TestDump(unittest.TestCase):
    def _dump(self, sae: Path, group: str, fmt: str | None = None) -> str:
        out = sae / f"{group}.dumped"
        argv = [group, "--sae-path", str(sae), "--output", str(out)]
        dump_main([*argv, "--format", fmt] if fmt else argv)
        return out.read_text()

    def test_dump_properties_round_trips_the_properties_table(self) -> None:
        with sae_dir() as sae:
            _build_analysis_file(sae)
            expected = load_feature_properties(sae)
            # Byte-for-byte `frame.to_csv(index=False)` of exactly this frame. Comparing the text,
            # not a re-parse, is the point -- a re-parse would hide (or invent) the CSV's own ""
            # vs NaN ambiguity for the object columns.
            self.assertEqual(self._dump(sae, "properties"), expected.to_csv(index=False))
            dumped = pd.read_csv(io.StringIO(self._dump(sae, "properties")))
            self.assertEqual((len(dumped), list(dumped.columns)), (len(expected), list(expected.columns)))
            # ... and the same rows come back as JSON records.
            self.assertEqual(len(json.loads(self._dump(sae, "properties", "json"))), len(expected))

    def test_dump_patch_clusters_carries_the_medoids_and_captions(self) -> None:
        """An optional group, and the one whose export flattened a 2-D dataset into columns."""
        with sae_dir() as sae:
            feat_a, feat_b = _build_analysis_file(sae)
            dumped = pd.read_csv(io.StringIO(self._dump(sae, "patch_clusters")))
            table, shapes, _ = load_patch_clusters(sae)
            self.assertEqual(len(dumped), len(table))
            self.assertIn("caption", dumped.columns)
            self.assertEqual(sorted(set(dumped["feature_ids"])), sorted({feat_a, feat_b}))
            np.testing.assert_allclose(
                dumped[[f"medoid_{i}" for i in range(PATCH_SIZE)]].to_numpy(), shapes["medoids"], rtol=1e-6
            )

    def test_dump_captions_consolidates_the_per_feature_records(self) -> None:
        """The one output that is not a view of the HDF5: the per-feature caption records.

        Those files live on disk (they double as the captioning resume cache); ``dump captions``
        consolidates them on demand.
        """
        with sae_dir() as sae:
            feat_a, feat_b = _build_analysis_file(sae)
            consolidated = json.loads(self._dump(sae, "captions"))
            self.assertEqual(set(consolidated), {str(feat_a), str(feat_b)})
            self.assertEqual(consolidated[str(feat_a)]["title"], "a smooth downward slope")

    def test_a_mapping_group_refuses_csv_rather_than_writing_nonsense(self) -> None:
        with sae_dir() as sae:
            _build_analysis_file(sae)
            with self.assertRaises(SystemExit):
                self._dump(sae, "timings", "csv")

    def test_an_absent_optional_group_fails_with_a_message_not_a_traceback(self) -> None:
        with sae_dir() as sae:
            _build_analysis_file(sae)  # writes no /input_max
            with self.assertRaises(SystemExit) as caught:
                self._dump(sae, "input_max")
            self.assertIn("input_max", str(caught.exception))
