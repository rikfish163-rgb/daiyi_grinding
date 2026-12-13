"""Camera visibility, missing returns and the 18+10 sample accounting."""

import unittest

import numpy as np
import trimesh

from daiyi_grinding.sample_acquisition import (
    CameraCalibration,
    Condition,
    NoiseModel,
    SurfaceReference,
    acquisition_schedule,
    camera_transform,
    evaluate_coverage,
    independent_seed,
    observe_surface,
    render_mesh,
    repeat_statistics,
)


def _plane(z, *, half_extent=0.09, slope=0.0, reverse=False):
    vertices = np.array(
        [
            [-half_extent, -half_extent, z - slope * half_extent],
            [half_extent, -half_extent, z + slope * half_extent],
            [half_extent, half_extent, z + slope * half_extent],
            [-half_extent, half_extent, z - slope * half_extent],
        ]
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    if reverse:
        faces = faces[:, ::-1]
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _clean_noise():
    return NoiseModel(0, 0, 0, 0, 0, 0)


class SampleAcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.camera = CameraCalibration(width=97, height=73)
        self.transform = np.eye(4)

    def test_eighteen_conditions_and_ten_additional_repeats_are_not_28_parts(
        self,
    ):
        schedule = acquisition_schedule()
        self.assertEqual(len(schedule), 28)
        base = [
            (condition, repeat) for condition, repeat in schedule if not repeat
        ]
        repeats = [
            (condition, repeat) for condition, repeat in schedule if repeat
        ]
        self.assertEqual(len(base), 18)
        self.assertEqual(
            len({condition.condition_id for condition, _ in base}), 18
        )
        self.assertEqual(
            {condition.sample_id for condition, _ in schedule},
            {"s01", "s02", "s03"},
        )
        self.assertEqual(
            {condition.condition_id for condition, _ in repeats},
            {"s03_d450_oblique"},
        )
        self.assertEqual([repeat for _, repeat in repeats], list(range(1, 11)))
        seeds = [independent_seed(20261202, 1, index) for index in range(28)]
        self.assertEqual(len(set(seeds)), 28)
        self.assertNotEqual(seeds[0], independent_seed(20261202, 2, 0))

    def test_both_documented_fov_dimensions_survive_resolution_scaling(self):
        for camera in (
            self.camera,
            CameraCalibration(),
            CameraCalibration(1936, 1464),
        ):
            intrinsic = camera.intrinsic
            fov = (
                np.array([camera.width, camera.height])
                * 0.450
                / np.diag(intrinsic)[:2]
            )
            np.testing.assert_allclose(fov, [0.435, 0.260])
            self.assertNotEqual(intrinsic[0, 0], intrinsic[1, 1])
        with self.assertRaises(ValueError):
            CameraCalibration(width=True)

    def test_camera_standoff_is_nearest_camera_z_and_fixed_pose_is_identical(
        self,
    ):
        mesh = trimesh.creation.box(extents=(0.17, 0.15, 0.15))
        condition = Condition("s03", 300, "oblique")
        transform = camera_transform(mesh, condition)
        transformed = mesh.vertices @ transform[:3, :3].T + transform[:3, 3]
        self.assertAlmostEqual(transformed[:, 2].min(), 0.300)
        np.testing.assert_array_equal(
            transform, camera_transform(mesh, condition)
        )
        self.assertFalse(
            np.allclose(
                transform, camera_transform(mesh, condition, opposite=True)
            )
        )

    def test_z_buffer_retains_nearest_surface_even_if_it_is_outside_range(self):
        front = _plane(0.25)
        rear = _plane(0.45)
        mesh = trimesh.util.concatenate([front, rear])
        surface = render_mesh(mesh, self.transform, self.camera)
        centre = (self.camera.height // 2, self.camera.width // 2)
        self.assertAlmostEqual(surface.depth_m[centre], 0.25)
        observation = observe_surface(
            surface, self.transform, self.camera, _clean_noise(), 1
        )
        self.assertTrue(np.isnan(observation.depth_m[centre]))
        self.assertEqual(observation.missing_reason[centre], 2)
        self.assertFalse(
            np.isclose(observation.points_camera_m[:, 2], 0.45).any()
        )

    def test_slanted_plane_uses_perspective_correct_depth(self):
        mesh = _plane(0.45, slope=0.7)
        surface = render_mesh(mesh, self.transform, self.camera)
        row, col = np.nonzero(np.isfinite(surface.depth_m))
        ray_x = (col - self.camera.intrinsic[0, 2]) / self.camera.intrinsic[
            0, 0
        ]
        expected = 0.45 / (1 - 0.7 * ray_x)
        np.testing.assert_allclose(
            surface.depth_m[row, col], expected, atol=1e-12
        )

    def test_completely_offscreen_geometry_produces_empty_returns(self):
        mesh = _plane(0.45)
        mesh.apply_translation([2.0, 0, 0])
        surface = render_mesh(mesh, self.transform, self.camera)
        observation = observe_surface(
            surface, self.transform, self.camera, _clean_noise(), 1
        )
        self.assertTrue(np.isnan(observation.depth_m).all())
        self.assertEqual(observation.points_camera_m.shape, (0, 3))
        self.assertEqual(observation.points_workpiece_m.shape, (0, 3))
        self.assertEqual(observation.pixels_uv.shape, (0, 2))
        self.assertTrue((observation.missing_reason == 1).all())

    def test_all_dropout_remains_missing_and_seeded_noise_is_independent(self):
        surface = render_mesh(_plane(0.45), self.transform, self.camera)
        missing = observe_surface(
            surface,
            self.transform,
            self.camera,
            NoiseModel(dropout_probability=1),
            10,
        )
        self.assertEqual(len(missing.points_camera_m), 0)
        self.assertTrue(np.isnan(missing.depth_m).all())
        first = observe_surface(
            surface, self.transform, self.camera, NoiseModel(), 10
        )
        replay = observe_surface(
            surface, self.transform, self.camera, NoiseModel(), 10
        )
        different = observe_surface(
            surface, self.transform, self.camera, NoiseModel(), 11
        )
        np.testing.assert_array_equal(first.depth_m, replay.depth_m)
        self.assertFalse(
            np.array_equal(first.depth_m, different.depth_m, equal_nan=True)
        )
        self.assertFalse(
            np.array_equal(first.missing_reason, different.missing_reason)
        )

    def test_point_cloud_is_backprojected_noisy_depth_not_truth_surface_points(
        self,
    ):
        surface = render_mesh(_plane(0.45), self.transform, self.camera)
        observation = observe_surface(
            surface, self.transform, self.camera, NoiseModel(), 22
        )
        col, row = observation.pixels_uv.T
        measured_depth = observation.depth_m[row, col]
        np.testing.assert_array_equal(
            observation.points_camera_m[:, 2], measured_depth
        )
        self.assertGreater(np.std(measured_depth - 0.45), 0.00003)
        projected = observation.points_camera_m @ self.camera.intrinsic.T
        projected = projected[:, :2] / projected[:, 2, None]
        np.testing.assert_allclose(projected, observation.pixels_uv, atol=1e-12)
        np.testing.assert_array_equal(
            observation.points_workpiece_m, observation.points_camera_m
        )

    def test_hidden_sheet_backside_is_not_covered_by_nearby_front_returns(self):
        mesh = trimesh.util.concatenate(
            [_plane(0.45, reverse=True), _plane(0.4504)]
        )
        surface = render_mesh(mesh, self.transform, self.camera)
        observation = observe_surface(
            surface, self.transform, self.camera, _clean_noise(), 1
        )
        reference = SurfaceReference(
            points_m=np.array([[0.002, 0, 0.45], [0.002, 0, 0.4504]]),
            face_index=np.array([0, 2]),
            regions={
                "front": np.array([True, False]),
                "hidden_back": np.array([False, True]),
            },
            region_definitions={},
        )
        covered, visible, metrics = evaluate_coverage(
            mesh, reference, surface, observation, self.transform, self.camera
        )
        np.testing.assert_array_equal(visible, [True, False])
        self.assertFalse(covered[1])
        self.assertEqual(metrics["hidden_back"]["status"], "missing")

    def test_missing_segment_does_not_resample_or_fill_pixels(self):
        surface = render_mesh(_plane(0.45), self.transform, self.camera)
        mask = np.zeros(surface.depth_m.shape, bool)
        mask[:, 40:50] = True
        complete = observe_surface(
            surface, self.transform, self.camera, _clean_noise(), 2
        )
        fragment = observe_surface(
            surface,
            self.transform,
            self.camera,
            _clean_noise(),
            2,
            missing_mask=mask,
        )
        self.assertTrue(np.isnan(fragment.depth_m[mask]).all())
        np.testing.assert_array_equal(
            complete.depth_m[~mask], fragment.depth_m[~mask]
        )
        removed = np.isfinite(complete.depth_m) & mask
        self.assertTrue(removed.any())
        self.assertTrue((fragment.missing_reason[removed] == 5).all())

    def test_repeat_statistics_keep_never_observed_pixels_and_sample_variance(
        self,
    ):
        frames = np.array(
            [
                [[0.45, np.nan, 0.45]],
                [[0.4501, np.nan, np.nan]],
                [[0.4502, np.nan, np.nan]],
            ]
        )
        summary, arrays = repeat_statistics(frames)
        self.assertEqual(summary["frames"], 3)
        self.assertEqual(summary["all_frame_common_pixels"], 1)
        self.assertAlmostEqual(
            summary["repeat_depth_std_common_median_mm"], 0.1
        )
        self.assertTrue(np.isnan(arrays["mean_depth_m"][0, 1]))
        self.assertTrue(np.isnan(arrays["depth_std_mm"][0, 2]))
        np.testing.assert_array_equal(arrays["valid_frame_count"], [[3, 0, 1]])


if __name__ == "__main__":
    unittest.main()
