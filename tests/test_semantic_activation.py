"""Tests for the semantic field activation of GaussianModel (scene/gaussian_model.py).

All inputs are SYNTHETIC fixtures (a 4-point cloud and dummy camera infos).
Needs CUDA (distCUDA2 and the model live on the GPU).

Run:
    PYTHONPATH=.:submodules/diff-gaussian-rasterization ~/miniconda3/envs/gaussian_splatting/bin/python -m unittest tests.test_semantic_activation -v
"""
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from scene.gaussian_model import GaussianModel
from utils.graphics_utils import BasicPointCloud


def _model(activation, init=None):
    """GaussianModel built from a fixed synthetic 4-point cloud."""
    pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    pcd = BasicPointCloud(points=pts, colors=np.full_like(pts, 0.5), normals=np.zeros_like(pts))
    g = GaussianModel(0, semantic_activation=activation)
    g.create_from_pcd(pcd, [SimpleNamespace(image_name="cam0")], 1.0, semantic_init=init)
    return g


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class SemanticActivationTests(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_sigmoid_init_is_logit_with_clamped_certainty(self):
        g = _model("render_sigmoid", np.array([1.0, 0.5, 0.5, 0.0]))
        p = g.get_sem.detach().cpu().numpy()
        np.testing.assert_allclose(p, [0.99, 0.5, 0.5, 0.01], atol=1e-6)
        self.assertAlmostEqual(float(g.semantic_mask[1]), 0.0, places=6)  # logit(0.5) = 0

    def test_none_keeps_legacy_values(self):
        g = _model("none", np.array([1.0, 0.5, 0.5, 0.0]))
        np.testing.assert_allclose(g.get_sem.detach().cpu().numpy(), [1.0, 0.5, 0.5, 0.0])
        self.assertIs(g.get_sem, g.semantic_mask)

    def test_get_sem_is_differentiable_and_bounded(self):
        g = _model("render_sigmoid")
        with torch.no_grad():
            g.semantic_mask.copy_(torch.tensor([-50.0, -1.0, 2.0, 50.0], device="cuda"))
        s = g.get_sem
        self.assertTrue(bool(((s >= 0) & (s <= 1)).all()))
        s.sum().backward()
        expected = torch.sigmoid(g.semantic_mask.detach()) * (1 - torch.sigmoid(g.semantic_mask.detach()))
        torch.testing.assert_close(g.semantic_mask.grad, expected)

    def test_ply_stores_probabilities_and_round_trips(self):
        g = _model("render_sigmoid", np.array([1.0, 0.5, 0.5, 0.0]))
        with torch.no_grad():
            g.semantic_mask.copy_(torch.tensor([3.0, -0.2, 0.0, -4.0], device="cuda"))
        expected = torch.sigmoid(g.semantic_mask.detach()).cpu().numpy()
        path = os.path.join(self.tmp, "pc.ply")
        g.save_ply(path)
        # a "none" model (what render/filter/cluster tools build) sees probabilities
        plain = GaussianModel(0)
        plain.load_ply(path)
        np.testing.assert_allclose(plain.get_sem.detach().cpu().numpy(), expected, atol=1e-6)
        # a "render_sigmoid" model recovers the same probabilities through its logits
        logit = GaussianModel(0, semantic_activation="render_sigmoid")
        logit.load_ply(path)
        np.testing.assert_allclose(logit.get_sem.detach().cpu().numpy(), expected, atol=1e-5)

    def test_densification_default_is_probability_half(self):
        g = _model("render_sigmoid", np.array([1.0, 0.5, 0.5, 0.0]))
        g.training_setup(SimpleNamespace(percent_dense=0.01, position_lr_init=1e-4, position_lr_final=1e-6,
                                         position_lr_delay_mult=0.01, position_lr_max_steps=10,
                                         feature_lr=0.0025, opacity_lr=0.025, scaling_lr=0.005,
                                         rotation_lr=0.001, exposure_lr_init=0.01, exposure_lr_final=0.001,
                                         exposure_lr_delay_steps=0, exposure_lr_delay_mult=0.0, iterations=10))
        g.densification_postfix(g._xyz[:2].detach(), g._features_dc[:2].detach(), g._features_rest[:2].detach(),
                                g._opacity[:2].detach(), g._scaling[:2].detach(), g._rotation[:2].detach(),
                                torch.zeros(2, device="cuda"))
        np.testing.assert_allclose(g.get_sem.detach().cpu().numpy()[-2:], [0.5, 0.5], atol=1e-6)

    def test_semantic_field_stays_trainable_after_prune(self):
        """Regression: prune_points used to re-index the old Parameter, leaving a
        non-leaf copy the optimizer never updated (field frozen after densification)."""
        for activation in ("sigmoid", "render_sigmoid", "none"):
            g = _model(activation, np.array([1.0, 0.5, 0.5, 0.0]))
            g.training_setup(SimpleNamespace(percent_dense=0.01, position_lr_init=1e-4, position_lr_final=1e-6,
                                             position_lr_delay_mult=0.01, position_lr_max_steps=10,
                                             feature_lr=0.0025, opacity_lr=0.025, scaling_lr=0.005,
                                             rotation_lr=0.001, exposure_lr_init=0.01, exposure_lr_final=0.001,
                                             exposure_lr_delay_steps=0, exposure_lr_delay_mult=0.0, iterations=10))
            g.prune_points(torch.tensor([False, True, False, False], device="cuda"))
            group = [x for x in g.optimizer.param_groups if x["name"] == "semantic_mask"][0]
            self.assertIs(g.semantic_mask, group["params"][0])
            before = g.semantic_mask.detach().clone()
            g.semantic_mask.sum().backward()
            g.optimizer.step()
            self.assertGreater(float((g.semantic_mask.detach() - before).abs().max()), 0.0)

    def test_per_gaussian_sigmoid_renders_probabilities(self):
        g = _model("sigmoid", np.array([1.0, 0.5, 0.5, 0.0]))
        np.testing.assert_allclose(g.get_sem.detach().cpu().numpy(), [0.99, 0.5, 0.5, 0.01], atol=1e-6)
        with torch.no_grad():
            g.semantic_mask.copy_(torch.tensor([-50.0, -1.0, 2.0, 50.0], device="cuda"))
        field = g.semantic_render_field
        torch.testing.assert_close(field, torch.sigmoid(g.semantic_mask.detach()))
        self.assertTrue(bool(((field >= 0) & (field <= 1)).all()))
        self.assertTrue(g.semantic_render_bounded)
        self.assertFalse(g.semantic_render_logits)
        field.sum().backward()                     # gradient reaches the stored logits
        self.assertGreater(float(g.semantic_mask.grad.abs().max()), 0.0)

    def test_render_field_per_activation(self):
        r = _model("render_sigmoid")
        self.assertIs(r.semantic_render_field, r.semantic_mask)
        self.assertTrue(r.semantic_render_logits)
        self.assertFalse(r.semantic_render_bounded)
        n = _model("none")
        self.assertIs(n.semantic_render_field, n.semantic_mask)
        self.assertFalse(n.semantic_render_logits)
        self.assertFalse(n.semantic_render_bounded)

    def test_unknown_activation_raises(self):
        with self.assertRaises(ValueError):
            GaussianModel(0, semantic_activation="softplus")


if __name__ == "__main__":
    unittest.main()
