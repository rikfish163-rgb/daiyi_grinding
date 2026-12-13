"""Frozen scoring order and actual-CAD admission for discovered roots."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import trimesh

from daiyi_grinding.company_discovery import freeze_prediction
from daiyi_grinding.company_discovery_run import (
    audit_predicted_roots,
    load_frozen_prediction,
    score_frozen_prediction,
)


class CompanyDiscoveryRunTests(unittest.TestCase):
    def test_score_requires_valid_frozen_bytes_before_opening_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prediction = {
                "candidates": [],
                "paths": [],
                "missing_surface_pixels": 0,
            }
            path = root / "prediction.json"
            freeze_prediction(path, prediction)
            self.assertEqual(load_frozen_prediction(path)[0], prediction)
            path.write_text(path.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                score_frozen_prediction(
                    path,
                    root / "nonexistent_truth",
                    case="process",
                    prefix="before_",
                )

    def test_scoring_does_not_modify_prediction_or_choose_another_region(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prediction = {
                "candidates": [
                    {
                        "id": 1,
                        "center_m": [0.01, 0.02, 0.03],
                        "hold_reason": "near_hole",
                    },
                    {"id": 2, "center_m": [-0.2, 0, 0], "hold_reason": None},
                ],
                "paths": [{"discovery_id": 2}],
                "missing_surface_pixels": 3,
            }
            path = root / "prediction.json"
            digest = freeze_prediction(path, prediction)
            (root / "synthetic_process_input.json").write_text(
                json.dumps(
                    {
                        "nominal_xyz": [[0.01, 0.02, 0.03]] * 3,
                        "footprint_radius_mm": 1.5,
                    }
                )
            )
            result = score_frozen_prediction(
                path, root, case="process", prefix="before_"
            )
            self.assertEqual(result["true_positive_regions"], 1)
            self.assertEqual(result["false_positive_regions"], 1)
            self.assertEqual(result["discovered_but_not_admitted"], 1)
            self.assertEqual(result["center_error_mm"], 0)
            self.assertEqual(load_frozen_prediction(path), (prediction, digest))

    def test_actual_cad_root_ring_rejects_edge_without_moving_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "normal.stl"
            trimesh.creation.box(extents=[0.1, 0.1, 0.01]).export(path)
            package = SimpleNamespace(mesh_path=path)
            safe = {
                "paths": [
                    {
                        "segment_id": 1,
                        "nominal_xyz": [[0.03, 0, 0.005], [0.03, 0.001, 0.005]],
                        "normal": [0, 0, 1],
                    }
                ]
            }
            self.assertTrue(audit_predicted_roots(package, safe)["passed"])
            near_edge = copy.deepcopy(safe)
            for point in near_edge["paths"][0]["nominal_xyz"]:
                point[0] = 0.0495
            original = copy.deepcopy(near_edge)
            report = audit_predicted_roots(package, near_edge)
            self.assertFalse(report["passed"])
            self.assertLess(report["rows"][0]["root_ring_support_fraction"], 1)
            self.assertEqual(near_edge, original)


if __name__ == "__main__":
    unittest.main()
