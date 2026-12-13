"""Physical-frame and visibility controls for synthetic protected-volume labels."""

import unittest

import numpy as np

from daiyi_grinding.company_datum_masks import label_returns


class DatumMaskTests(unittest.TestCase):
    def test_uses_original_pixel_and_inverts_instance_deformation(self):
        # Ideal rays hit x=0,1,2 at z=1. Registration swaps pixels 0 and 2.
        # The master coordinate of the first observed return is (2-1)/2 = .5.
        args = (
            np.ones((1, 3)),
            np.array([[2, 0, -1]]),
            np.array([[True, True, False]]),
            dict(K=np.eye(3), T_workpiece_from_camera=np.eye(4)),
            np.diag([2, 1, 1]),
            np.array([1, 0, 0]),
        )
        zones = [dict(bounds_m=[[0.49, -0.1, 0.9], [0.51, 0.1, 1.1]])]
        np.testing.assert_equal(label_returns(*args, zones), [[1, 0, 255]])
        np.testing.assert_equal(label_returns(*args, []), [[255, 255, 255]])

    def test_missing_return_is_unknown_and_an_invalid_index_is_rejected(self):
        camera = dict(K=np.eye(3), T_workpiece_from_camera=np.eye(4))
        args = (
            np.ones((1, 1), bool),
            camera,
            np.eye(3),
            np.zeros(3),
            [dict(bounds_m=[[-2] * 3, [2] * 3])],
        )
        np.testing.assert_equal(
            label_returns(np.array([[np.nan]]), np.array([[0]]), *args), [[255]]
        )
        with self.assertRaisesRegex(ValueError, "source pixel"):
            label_returns(np.ones((1, 1)), np.array([[-1]]), *args)
