"""Regression tests for masked RGB training (utils/rgb_masking.py).

All inputs are synthetic fixtures built inside the tests.

Run from the repository root (Python 3.7 env with Fruit3DGS's rasterizer):
    PYTHONPATH=.:submodules/diff-gaussian-rasterization python -m unittest tests.test_rgb_masking -v
"""
import math
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from utils import rgb_masking as rm

CUDA = torch.cuda.is_available()


def _write(path, array):
    Image.fromarray(array).save(path)


class MaskLookupTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_same_lookup_order_as_semantic_masks(self):
        # png is searched before jpg, exactly like the old Camera code.
        mask = np.zeros((4, 4), np.uint8)
        _write(os.path.join(self.dir, "rgb_000.jpg"), mask)
        _write(os.path.join(self.dir, "rgb_000.png"), mask)
        self.assertEqual(rm.find_mask_path(self.dir, "rgb_000.png"),
                         os.path.join(self.dir, "rgb_000.png"))
        self.assertIsNone(rm.find_mask_path(self.dir, "rgb_001.png"))

    def test_missing_mask_is_an_error_not_all_ones(self):
        cam = SimpleNamespace(image_name="rgb_007.png", image_height=4, image_width=4,
                              data_device="cpu")
        img = Image.fromarray(np.zeros((4, 4, 3), np.uint8))
        with self.assertRaises(FileNotFoundError):
            rm.attach_object_alpha(cam, img, "rgb_007.png", self.dir, (4, 4))

    def test_not_a_directory(self):
        with self.assertRaises(FileNotFoundError):
            rm.resolve_rgb_mask_dir(os.path.join(self.dir, "nope"))
        self.assertIsNone(rm.resolve_rgb_mask_dir(""))


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        rng = np.random.RandomState(0)
        self.rgb = rng.randint(0, 256, (16, 24, 3)).astype(np.uint8)
        self.mask = np.zeros((16, 24), np.uint8)
        self.mask[3:11, 5:17] = 255
        self.mask_path = os.path.join(self.dir, "m.png")
        _write(self.mask_path, self.mask)
        self.image = Image.fromarray(self.rgb)

    def tearDown(self):
        shutil.rmtree(self.dir)

    def test_native_resolution_is_exact_premultiplication(self):
        premult, alpha = rm.load_object_alpha_premult(self.image, "i", self.mask_path, (24, 16))
        rgb = torch.from_numpy(self.rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
        a = torch.from_numpy(self.mask.astype(np.float32) / 255.0)[None]
        self.assertTrue(torch.allclose(alpha, a))
        self.assertTrue(torch.allclose(premult, rgb * a, atol=1e-6))

    def test_downsampled_composite_equals_area_average(self):
        # P + (1 - A) b must equal the 2x2 area average of the full-res composite.
        premult, alpha = rm.load_object_alpha_premult(self.image, "i", self.mask_path, (12, 8))
        b = torch.tensor([0.2, 0.7, 0.4])
        got = rm.composite_over_background(premult, alpha, b)
        rgb = torch.from_numpy(self.rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
        a = torch.from_numpy(self.mask.astype(np.float32) / 255.0)[None]
        full = rgb * a + (1 - a) * b.view(3, 1, 1)
        want = torch.nn.functional.avg_pool2d(full[None], 2)[0]
        self.assertLess(float((got - want).abs().max()), 1e-5)

    def test_non_binary_mask_rejected(self):
        bad = self.mask.copy()
        bad[0, 0] = 128
        _write(self.mask_path, bad)
        with self.assertRaises(ValueError):
            rm.load_object_alpha_premult(self.image, "i", self.mask_path, (24, 16))

    def test_size_mismatch_rejected(self):
        _write(self.mask_path, np.zeros((8, 8), np.uint8))
        with self.assertRaises(ValueError):
            rm.load_object_alpha_premult(self.image, "i", self.mask_path, (24, 16))


@unittest.skipUnless(CUDA, "needs CUDA")
class LossPairTests(unittest.TestCase):
    def _camera(self):
        h, w = 6, 8
        alpha = torch.zeros(1, h, w)
        alpha[:, 2:4, 3:6] = 1.0
        rgb = torch.rand(3, h, w)
        return SimpleNamespace(object_alpha=alpha, object_rgb_premult=rgb * alpha,
                               alpha_mask=torch.ones(1, h, w), original_image=rgb,
                               image_name="c")

    def test_legacy_path_unchanged(self):
        cam = self._camera()
        cam.alpha_mask[:, :, :2] = 0
        image = torch.rand(3, 6, 8, device="cuda")
        pred, target = rm.rgb_loss_pair(cam, image, torch.zeros(3, device="cuda"), carving=False)
        self.assertTrue(torch.equal(pred, image * cam.alpha_mask.cuda()))
        self.assertTrue(torch.equal(target, cam.original_image.cuda()))

    def test_carving_target_is_background_outside_object(self):
        cam = self._camera()
        image = torch.rand(3, 6, 8, device="cuda")
        b = torch.tensor([0.1, 0.5, 0.9], device="cuda")
        pred, target = rm.rgb_loss_pair(cam, image, b, carving=True)
        self.assertTrue(torch.equal(pred, image))           # prediction is NOT masked
        outside = cam.object_alpha[0] == 0
        inside = ~outside
        self.assertTrue(torch.allclose(target[:, outside.cuda()],
                                       b.view(3, 1).expand(3, int(outside.sum()))))
        self.assertTrue(torch.allclose(target[:, inside.cuda()],
                                       cam.original_image.cuda()[:, inside.cuda()]))

    def test_depth_restricted_to_object_only_under_carving(self):
        cam = self._camera()
        dm = torch.ones(1, 6, 8, device="cuda")
        self.assertTrue(torch.equal(rm.object_depth_mask(dm, cam, False), dm))
        self.assertTrue(torch.equal(rm.object_depth_mask(dm, cam, True), cam.object_alpha.cuda()))


@unittest.skipUnless(CUDA, "needs CUDA")
class SetupTests(unittest.TestCase):
    def test_off_without_mask_dir(self):
        self.assertIsNone(rm.setup_rgb_carving(SimpleNamespace(rgb_mask_dir=""),
                                               SimpleNamespace(random_background=True), []))

    def test_refuses_random_background(self):
        with self.assertRaises(ValueError):
            rm.setup_rgb_carving(SimpleNamespace(rgb_mask_dir="m"),
                                 SimpleNamespace(random_background=True, rgb_bg_seed=1), [])

    def test_refuses_camera_without_mask(self):
        cams = [SimpleNamespace(image_name="a", object_alpha=None)]
        with self.assertRaises(ValueError):
            rm.setup_rgb_carving(SimpleNamespace(rgb_mask_dir="m"),
                                 SimpleNamespace(random_background=False, rgb_bg_seed=1), cams)

    def test_backgrounds_reproducible_and_do_not_touch_global_rng(self):
        cams = [SimpleNamespace(image_name="a", object_alpha=torch.ones(1, 2, 2))]
        ds = SimpleNamespace(rgb_mask_dir="m")
        op = SimpleNamespace(random_background=False, rgb_bg_seed=7)
        like = torch.zeros(3, device="cuda")
        torch.manual_seed(0)
        g1 = rm.setup_rgb_carving(ds, op, cams)
        seq1 = [rm.sample_background(g1, like) for _ in range(3)]
        after1 = torch.rand(1, device="cuda")
        torch.manual_seed(0)
        g2 = rm.setup_rgb_carving(ds, op, cams)
        seq2 = [rm.sample_background(g2, like) for _ in range(3)]
        after2 = torch.rand(1, device="cuda")
        for a, b in zip(seq1, seq2):
            self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(after1, after2))
        torch.manual_seed(0)
        self.assertTrue(torch.equal(torch.rand(1, device="cuda"), after1))


def _rasterize_one_gaussian(opacity_logit, bg, size=32):
    """Render one isotropic Gaussian at the image centre with Fruit3DGS's rasterizer."""
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    tan = math.tan(math.radians(30))
    znear, zfar = 0.01, 100.0
    view = torch.eye(4, device="cuda")
    proj = torch.zeros(4, 4, device="cuda")
    proj[0, 0] = 1 / tan
    proj[1, 1] = 1 / tan
    proj[3, 2] = 1.0
    proj[2, 2] = zfar / (zfar - znear)
    proj[2, 3] = -(zfar * znear) / (zfar - znear)
    full = (view.unsqueeze(0).bmm(proj.T.unsqueeze(0))).squeeze(0)
    settings = GaussianRasterizationSettings(
        image_height=size, image_width=size, tanfovx=tan, tanfovy=tan, bg=bg,
        scale_modifier=1.0, viewmatrix=view, projmatrix=full, sh_degree=0,
        campos=torch.zeros(3, device="cuda"), prefiltered=False, debug=False,
        antialiasing=False)
    rasterizer = GaussianRasterizer(settings)
    means3D = torch.tensor([[0.0, 0.0, 3.0]], device="cuda")
    image, _, _ = rasterizer(
        means3D=means3D, means2D=torch.zeros_like(means3D, requires_grad=True),
        opacities=torch.sigmoid(opacity_logit).view(1, 1),
        colors_precomp=torch.tensor([[0.8, 0.3, 0.1]], device="cuda"),
        scales=torch.full((1, 3), 0.15, device="cuda"),
        rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda"))
    return image


@unittest.skipUnless(CUDA, "needs CUDA")
class RasterizerGradientTests(unittest.TestCase):
    """A Gaussian sitting entirely on background pixels (mask = 0)."""

    def setUp(self):
        try:
            import diff_gaussian_rasterization  # noqa: F401
        except ImportError:
            self.skipTest("Fruit3DGS rasterizer not importable")
        size = 32
        self.cam = SimpleNamespace(
            object_alpha=torch.zeros(1, size, size),
            object_rgb_premult=torch.zeros(3, size, size),
            alpha_mask=torch.zeros(1, size, size),       # legacy: background masked out
            original_image=torch.zeros(3, size, size),
            image_name="bg")

    def _opacity_grad(self, carving, bg):
        logit = torch.tensor(0.0, device="cuda", requires_grad=True)
        image = _rasterize_one_gaussian(logit, bg)
        self.assertGreater(float(image.sum()), 0.0)  # the Gaussian is on screen
        pred, target = rm.rgb_loss_pair(self.cam, image, bg, carving)
        (pred - target).abs().mean().backward()
        return float(logit.grad)

    def test_legacy_masking_gives_no_gradient_on_background(self):
        self.assertEqual(self._opacity_grad(False, torch.zeros(3, device="cuda")), 0.0)

    def test_carving_pushes_background_opacity_down(self):
        # Over many random backgrounds, gradient descent lowers the opacity.
        g = torch.Generator(device="cuda")
        g.manual_seed(2026)
        like = torch.zeros(3, device="cuda")
        grads = [self._opacity_grad(True, rm.sample_background(g, like)) for _ in range(64)]
        self.assertGreater(float(np.mean(grads)), 0.0)


if __name__ == "__main__":
    unittest.main()
