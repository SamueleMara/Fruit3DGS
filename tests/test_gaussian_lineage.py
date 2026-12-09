"""Tests for the debug per-Gaussian lineage (utils/gaussian_lineage.py) and its
hooks in GaussianModel densify / prune, plus the trace tool's per-bin breakdown.

All inputs are SYNTHETIC fixtures (a 4-point cloud, hand-set gradients and
hand-written lineage dicts). Needs CUDA (distCUDA2 and the model live on the GPU).

Run:
    PYTHONPATH=.:submodules/diff-gaussian-rasterization ~/miniconda3/envs/gaussian_splatting/bin/python -m unittest tests.test_gaussian_lineage -v
"""
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from scene.gaussian_model import GaussianModel
from utils.gaussian_lineage import (GaussianLineage, KIND_CLONE, KIND_INIT, KIND_NEW, KIND_SPLIT,
                                    load_lineage)
from utils.graphics_utils import BasicPointCloud

TRAIN_ARGS = SimpleNamespace(percent_dense=0.01, position_lr_init=1e-4, position_lr_final=1e-6,
                             position_lr_delay_mult=0.01, position_lr_max_steps=10,
                             feature_lr=0.0025, opacity_lr=0.025, scaling_lr=0.005,
                             rotation_lr=0.001, exposure_lr_init=0.01, exposure_lr_final=0.001,
                             exposure_lr_delay_steps=0, exposure_lr_delay_mult=0.0, iterations=10)
SEM = [0.9, 0.2, 0.6, 0.4]


def _model():
    """render_sigmoid GaussianModel on a synthetic 4-point cloud, optimizer set up, lineage on at iter 0."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    pcd = BasicPointCloud(points=pts, colors=np.full_like(pts, 0.5), normals=np.zeros_like(pts))
    g = GaussianModel(0, semantic_activation="render_sigmoid")
    g.create_from_pcd(pcd, [SimpleNamespace(image_name="cam0")], 1.0, semantic_init=np.array(SEM))
    g.training_setup(TRAIN_ARGS)
    g.tmp_radii = torch.zeros(4, device="cuda")
    g.enable_lineage(0)
    return g


def _np(t):
    return t.detach().cpu().numpy()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class LineageUnitTests(unittest.TestCase):

    def test_append_and_keep_track_ids_parents_birth(self):
        lin = GaussianLineage(4, 0, torch.tensor(SEM, device="cuda"))
        lin.iteration = 5
        lin.append(2, torch.tensor([1, 3], device="cuda"), KIND_CLONE, torch.tensor([0.2, 0.4], device="cuda"))
        lin.keep(torch.tensor([True, False, True, True, True, True], device="cuda"))
        np.testing.assert_array_equal(_np(lin.id), [0, 2, 3, 4, 5])
        np.testing.assert_array_equal(_np(lin.parent), [-1, -1, -1, 1, 3])
        np.testing.assert_array_equal(_np(lin.birth_iter), [0, 0, 0, 5, 5])
        np.testing.assert_array_equal(_np(lin.kind), [KIND_INIT] * 3 + [KIND_CLONE] * 2)
        # ids are never reused after a prune
        lin.append(1, None, KIND_NEW, None)
        self.assertEqual(int(lin.id[-1]), 6)
        self.assertEqual(int(lin.parent[-1]), -1)
        self.assertTrue(np.isnan(_np(lin.sem_birth)[-1]))

    def test_keep_rejects_misaligned_mask(self):
        lin = GaussianLineage(4, 0, None)
        with self.assertRaises(ValueError):
            lin.keep(torch.ones(3, dtype=torch.bool, device="cuda"))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class LineageModelTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_clone_records_parent_and_inherited_probability(self):
        g = _model()
        g.lineage.iteration = 7
        grads = torch.tensor([[1.0], [0.0], [1.0], [0.0]], device="cuda")
        g.densify_and_clone(grads, 0.5, scene_extent=1e6)   # huge extent: every Gaussian counts as small
        lin = g.lineage
        self.assertEqual(len(lin), 6)
        np.testing.assert_array_equal(_np(lin.id), [0, 1, 2, 3, 4, 5])
        np.testing.assert_array_equal(_np(lin.parent), [-1, -1, -1, -1, 0, 2])
        np.testing.assert_array_equal(_np(lin.kind), [KIND_INIT] * 4 + [KIND_CLONE] * 2)
        np.testing.assert_array_equal(_np(lin.birth_iter), [0, 0, 0, 0, 7, 7])
        np.testing.assert_allclose(_np(lin.sem_birth), [0.9, 0.2, 0.6, 0.4, 0.9, 0.6], atol=1e-6)
        # rows stay aligned with the model: a clone sits on its parent's position
        np.testing.assert_allclose(_np(g.get_xyz)[4:], _np(g.get_xyz)[[0, 2]])

    def test_split_replaces_parents_with_two_children_each(self):
        g = _model()
        g.lineage.iteration = 9
        grads = torch.tensor([[0.0], [1.0], [0.0], [1.0]], device="cuda")
        g.densify_and_split(grads, 0.5, scene_extent=1e-9)  # tiny extent: every Gaussian counts as large
        lin = g.lineage
        self.assertEqual(len(lin), g.get_xyz.shape[0])
        np.testing.assert_array_equal(_np(lin.id), [0, 2, 4, 5, 6, 7])
        np.testing.assert_array_equal(_np(lin.parent), [-1, -1, 1, 3, 1, 3])
        np.testing.assert_array_equal(_np(lin.kind), [KIND_INIT] * 2 + [KIND_SPLIT] * 4)
        np.testing.assert_allclose(_np(lin.sem_birth), [0.9, 0.6, 0.2, 0.4, 0.2, 0.4], atol=1e-6)
        np.testing.assert_allclose(_np(lin.sem_birth), _np(g.get_sem), atol=1e-6)

    def test_save_is_row_aligned_with_current_probabilities(self):
        g = _model()
        with torch.no_grad():
            g.semantic_mask.copy_(torch.tensor([3.0, -0.2, 0.0, -4.0], device="cuda"))
        g.prune_points(torch.tensor([False, True, False, False], device="cuda"))
        path = os.path.join(self.tmp, "lineage.npz")
        g.lineage.save(path, g.get_sem, 12)
        d = load_lineage(path)
        np.testing.assert_array_equal(d["id"], [0, 2, 3])
        np.testing.assert_allclose(d["sem_now"], _np(g.get_sem), atol=1e-7)
        np.testing.assert_allclose(d["sem_birth"], [0.9, 0.6, 0.4], atol=1e-6)
        self.assertEqual(int(d["saved_iteration"]), 12)

    def test_reloading_the_model_drops_lineage(self):
        g = _model()
        path = os.path.join(self.tmp, "pc.ply")
        g.save_ply(path)
        g.load_ply(path)
        self.assertIsNone(g.lineage)


class TraceLineageBinTests(unittest.TestCase):

    def test_bin_stats_split_by_kind_and_previous_checkpoint(self):
        from tools.trace_mask_gradient import lineage_bin_stats
        lineage = {"id": np.array([0, 1, 4, 5]), "kind": np.array([KIND_INIT, KIND_INIT, KIND_CLONE, KIND_SPLIT]),
                   "birth_iter": np.array([0, 0, 600, 900]), "sem_birth": np.array([0.9, 0.8, 0.9, 0.7])}
        prev = {"id": np.array([4, 1, 0, 2]), "sem_now": np.array([0.85, 0.7, 0.95, 0.1]),
                "iteration": np.int64(700)}
        sel = np.array([True, True, True, True])
        miss = np.array([1.0, 0.0, 2.0, 1.0])
        prob = np.array([0.5, 0.6, 0.4, 0.3])
        out = lineage_bin_stats(sel, miss, prob, lineage, prev)
        self.assertAlmostEqual(out["init_frac"], 0.5)
        self.assertAlmostEqual(out["clone_miss_share"], 0.5)
        self.assertAlmostEqual(out["split_miss_share"], 0.25)
        self.assertAlmostEqual(out["born_after_prev_frac"], 0.25)       # id 5 did not exist at 700
        self.assertAlmostEqual(out["born_after_prev_miss_share"], 0.25)
        self.assertAlmostEqual(out["mean_prob_at_prev"], (0.95 + 0.7 + 0.85) / 3)
        self.assertAlmostEqual(out["mean_prob_now_alive_at_prev"], (0.5 + 0.6 + 0.4) / 3)
        self.assertAlmostEqual(out["miss_weighted_prob_birth"], (0.9 + 1.8 + 0.7) / 4)
        self.assertAlmostEqual(out["miss_weighted_prob_now"], (0.5 + 0.8 + 0.3) / 4)


if __name__ == "__main__":
    unittest.main()
