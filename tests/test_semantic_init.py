"""Tests for utils.semantic_init (SfM-track x binary-mask semantic initialisation).

All inputs are SYNTHETIC fixtures: hand-built COLMAP records (the real
read_write_model namedtuples) and small mask images written to a temp dir.

Run:
    PYTHONPATH=. ~/miniconda3/envs/gaussian_splatting/bin/python -m unittest tests.test_semantic_init -v
"""
import os
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image as PILImage

from utils.read_write_model import Camera, Image, Point3D
from utils.semantic_init import (sfm_mask_votes, semantic_values_from_votes,
                                 match_cloud_to_sfm)


def _write_mask(path, h, w, on_box):
    """Binary mask (0/255) with the box (x0, y0, x1, y1) set to object."""
    m = np.zeros((h, w), dtype=np.uint8)
    x0, y0, x1, y1 = on_box
    m[y0:y1, x0:x1] = 255
    PILImage.fromarray(m).save(path)


class SemanticInitTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        # Camera frames are 100x80; masks are stored at HALF resolution (50x40)
        # to exercise keypoint -> mask pixel scaling. Object = left half.
        self.cameras = {1: Camera(id=1, model="PINHOLE", width=100, height=80, params=np.array([50, 50, 50, 40]))}
        for name in ("a", "b", "c"):
            _write_mask(os.path.join(self.tmp, name + ".png"), 40, 50, (0, 0, 25, 40))
        # keypoint x < 50 (camera px) is on the object, x >= 50 is not
        IN, OUT = [10.0, 20.0], [80.0, 20.0]
        self.images = {
            1: Image(id=1, qvec=np.array([1, 0, 0, 0.]), tvec=np.zeros(3), camera_id=1, name="a.png",
                     xys=np.array([IN, IN, OUT, IN, OUT]), point3D_ids=np.array([10, 11, 12, 13, 14])),
            2: Image(id=2, qvec=np.array([1, 0, 0, 0.]), tvec=np.zeros(3), camera_id=1, name="b.png",
                     xys=np.array([IN, OUT, OUT, OUT]), point3D_ids=np.array([10, 11, 12, 13])),
            3: Image(id=3, qvec=np.array([1, 0, 0, 0.]), tvec=np.zeros(3), camera_id=1, name="c.png",
                     xys=np.array([OUT, IN]), point3D_ids=np.array([13, 15])),
            # image without a mask file: its observations must be ignored
            4: Image(id=4, qvec=np.array([1, 0, 0, 0.]), tvec=np.zeros(3), camera_id=1, name="nomask.png",
                     xys=np.array([OUT]), point3D_ids=np.array([10])),
        }

        def P(pid, obs, xyz):
            return Point3D(id=pid, xyz=np.array(xyz, float), rgb=np.zeros(3), error=0.0,
                           image_ids=np.array([o[0] for o in obs]), point2D_idxs=np.array([o[1] for o in obs]))
        self.points3D = {
            10: P(10, [(1, 0), (2, 0), (4, 0)], [0, 0, 1]),   # in, in (+ unmasked image)   -> 1
            11: P(11, [(1, 1), (2, 1)], [1, 0, 1]),           # in, out = 0.5 vote          -> 1 at threshold 0.5
            12: P(12, [(1, 2), (2, 2)], [2, 0, 1]),           # out, out                    -> 0
            13: P(13, [(1, 3), (2, 3), (3, 0)], [3, 0, 1]),   # in, out, out (1/3)          -> 0
            14: P(14, [(1, 4)], [4, 0, 1]),                   # out in train image a only   -> 0
            15: P(15, [(3, 1)], [5, 0, 1]),                   # only in image c             -> depends on split
        }

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def _values(self, train_names, **kw):
        ids, inside, total, _ = sfm_mask_votes(self.points3D, self.images, self.cameras, self.tmp, train_names)
        return dict(zip(ids.tolist(), semantic_values_from_votes(inside, total, **kw).tolist())), \
            dict(zip(ids.tolist(), total.tolist()))

    def test_votes_and_values(self):
        # default: in-mask points -> 1, every other point keeps the standard 0.5
        values, total = self._values(["a.png", "b.png", "c.png", "nomask.png"])
        self.assertEqual(values, {10: 1.0, 11: 1.0, 12: 0.5, 13: 0.5, 14: 0.5, 15: 1.0})
        self.assertEqual(total[10], 2)   # the unmasked image does not count

    def test_test_images_are_excluded(self):
        values, total = self._values(["a", "b"])       # c is a test image here (stems accepted)
        self.assertEqual(total[15], 0)
        self.assertEqual(values[15], 0.5)               # never seen in a masked training image
        self.assertEqual(values[13], 1.0)               # 1/2 without c (1/3 -> 0.5 when c is training)
        values_strict, _ = self._values(["a", "b"], vote_threshold=0.6)
        self.assertEqual(values_strict[11], 0.5)

    def test_outside_value_configurable(self):
        values, _ = self._values(["a", "b", "c"], outside_value=0.0)
        self.assertEqual(values[12], 0.0)               # observed, off the mask
        self.assertEqual(values[10], 1.0)

    def test_no_masked_training_image_raises(self):
        with self.assertRaises(RuntimeError):
            sfm_mask_votes(self.points3D, self.images, self.cameras, self.tmp, ["nomask"])

    def test_non_binary_mask_raises(self):
        PILImage.fromarray(np.full((40, 50), 128, dtype=np.uint8)).save(os.path.join(self.tmp, "a.png"))
        with self.assertRaises(ValueError):
            sfm_mask_votes(self.points3D, self.images, self.cameras, self.tmp, ["a"])

    def test_cloud_matching_is_by_position(self):
        rng = np.random.RandomState(0)
        sfm = rng.rand(200, 3) * 10.0
        perm = rng.permutation(200)
        cloud = sfm[perm].astype(np.float32).astype(np.float64)   # PLY stores float32
        self.assertTrue(np.array_equal(match_cloud_to_sfm(cloud, sfm), perm))
        with self.assertRaises(ValueError):
            match_cloud_to_sfm(np.vstack([cloud, [[50.0, 50.0, 50.0]]]), sfm)


if __name__ == "__main__":
    unittest.main()
