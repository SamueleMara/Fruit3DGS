"""Tests for the full-contributor feature rasterizer and the semantic loss.

All scenes here are SYNTHETIC fixtures (random or hand-placed Gaussians in
front of an identity camera); they test the rasterizer's algebra, not any
dataset result.

Run (Fruit3DGS's in-tree build, gaussian_splatting env):
    PYTHONPATH=.:submodules/diff-gaussian-rasterization \
        ~/miniconda3/envs/gaussian_splatting/bin/python -m unittest tests.test_feature_rasterizer -v
"""
import math
import types
import unittest

import torch
import torch.nn.functional as F

CUDA = torch.cuda.is_available()

try:
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
    HAVE_FEATURES = CUDA and hasattr(__import__("diff_gaussian_rasterization")._C, "rasterize_gaussian_features")
except ImportError:
    HAVE_FEATURES = False

from utils.loss_utils import semantic_full_render_loss


TAN = math.tan(math.radians(30))


def _proj():
    """Identity view and a standard perspective projection (fixture camera)."""
    zn, zf = 0.01, 100.0
    view = torch.eye(4, device="cuda")
    proj = torch.zeros(4, 4, device="cuda")
    proj[0, 0] = proj[1, 1] = 1 / TAN
    proj[3, 2] = 1.0
    proj[2, 2] = zf / (zf - zn)
    proj[2, 3] = -(zf * zn) / (zf - zn)
    return view, view.unsqueeze(0).bmm(proj.T.unsqueeze(0)).squeeze(0)


def _settings(bg, H=48, W=56):
    view, full = _proj()
    return GaussianRasterizationSettings(
        image_height=H, image_width=W, tanfovx=TAN, tanfovy=TAN, bg=bg,
        scale_modifier=1.0, viewmatrix=view, projmatrix=full, sh_degree=0,
        campos=torch.zeros(3, device="cuda"), prefiltered=False, debug=False,
        antialiasing=False)


def _random_scene(n, seed, spread=2.0):
    """Random Gaussians in a frustum-ish box in front of the camera."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    means = torch.cat([(torch.rand(n, 2, generator=g) - 0.5) * spread,
                       2.0 + torch.rand(n, 1, generator=g) * 3.0], 1)
    return dict(
        means=means.cuda(),
        opac=(torch.rand(n, 1, generator=g) * 0.7 + 0.1).cuda(),
        scales=(torch.rand(n, 3, generator=g) * 0.08 + 0.02).cuda(),
        rots=F.normalize(torch.randn(n, 4, generator=g), dim=1).cuda(),
        gen=g)


def _feature_render(sc, feats, bg, H=48, W=56, grad=True):
    """Render features; returns (out, invdepth, leaves dict with grads after backward)."""
    leaves = {k: sc[k].clone().requires_grad_(grad) for k in ("means", "opac", "scales", "rots")}
    leaves["feats"] = feats.clone().requires_grad_(grad)
    leaves["m2d"] = torch.zeros_like(sc["means"], requires_grad=grad)
    out, radii, invd = GaussianRasterizer(_settings(bg, H, W)).render_features(
        means3D=leaves["means"], means2D=leaves["m2d"], features=leaves["feats"],
        opacities=leaves["opac"], scales=leaves["scales"], rotations=leaves["rots"])
    return out, invd, radii, leaves


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer with rasterize_gaussian_features")
class FeatureRasterizerTests(unittest.TestCase):

    def test_three_channels_match_rgb_rasterizer(self):
        """C=3 features == RGB colors_precomp render (forward exactly; gradients up to atomicAdd order)."""
        sc = _random_scene(2000, seed=1)
        colors = torch.rand(2000, 3, generator=sc["gen"]).cuda()
        bg = torch.tensor([0.2, 0.5, 0.9], device="cuda")
        w = torch.randn(3, 48, 56, generator=sc["gen"]).cuda()
        wd = torch.randn(1, 48, 56, generator=sc["gen"]).cuda()

        out, invd, radii, lf = _feature_render(sc, colors, bg)
        ((out * w).sum() + (invd * wd).sum()).backward()

        lr = {k: sc[k].clone().requires_grad_(True) for k in ("means", "opac", "scales", "rots")}
        lr["cols"] = colors.clone().requires_grad_(True)
        lr["m2d"] = torch.zeros_like(sc["means"], requires_grad=True)
        img, radii_rgb, invd_rgb = GaussianRasterizer(_settings(bg))(
            means3D=lr["means"], means2D=lr["m2d"], opacities=lr["opac"], colors_precomp=lr["cols"],
            scales=lr["scales"], rotations=lr["rots"])
        ((img * w).sum() + (invd_rgb * wd).sum()).backward()

        self.assertTrue(torch.equal(out, img))
        self.assertTrue(torch.equal(invd, invd_rgb))
        self.assertTrue(torch.equal(radii, radii_rgb))
        pairs = [("feats", "cols"), ("opac", "opac"), ("m2d", "m2d"), ("means", "means"),
                 ("scales", "scales"), ("rots", "rots")]
        for a, b in pairs:
            ga, gb = lf[a].grad, lr[b].grad
            tol = 1e-5 + 1e-4 * gb.abs().max().item()
            self.assertLess((ga - gb).abs().max().item(), tol, msg=a)

    def test_front_to_back_order_two_gaussians(self):
        """Front (opacity 0.3) before back (0.9): semantic weight of the front one is alpha_front."""
        sc = dict(means=torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 4.0]], device="cuda"),
                  opac=torch.tensor([[0.3], [0.9]], device="cuda"),
                  scales=torch.full((2, 3), 0.3, device="cuda"),
                  rots=torch.tensor([[1.0, 0, 0, 0]] * 2, device="cuda"))
        sem = torch.tensor([[1.0], [0.0]], device="cuda")  # only the FRONT Gaussian is "fruit"
        out, _, _, _ = _feature_render(sc, sem, torch.zeros(1, device="cuda"), H=32, W=32, grad=False)

        r = GaussianRasterizer(_settings(torch.zeros(3, device="cuda"), 32, 32))
        img, _, _, idx, alph = r(means3D=sc["means"], means2D=torch.zeros_like(sc["means"]),
                                 opacities=sc["opac"], scales=sc["scales"], rotations=sc["rots"],
                                 colors_precomp=torch.tensor([[1.0, 0, 0], [0, 1.0, 0]], device="cuda"),
                                 contrib=True, K=8)
        c = 16
        alpha_front = alph[c, c][idx[c, c] == 0].item()
        # full-contributor semantic == RGB red channel == alpha of the front Gaussian
        self.assertAlmostEqual(out[0, c, c].item(), img[0, c, c].item(), places=6)
        self.assertAlmostEqual(out[0, c, c].item(), alpha_front, places=6)

        # Characterisation of the top-K path on the same scene: its alpha-sorted
        # record puts the back Gaussian first, so the front one is under-weighted.
        H, W, K = idx.shape
        valid = (idx >= 0).float()
        f = sem[:, 0][idx.clamp(min=0).long()] * valid
        a = alph * valid
        T = torch.cat([torch.ones(H, W, 1, device="cuda"), torch.cumprod(1 - a, 2)[:, :, :-1]], 2)
        topk_value = (f * a * T).sum(2)[c, c].item()
        self.assertGreater(abs(topk_value - alpha_front), 0.1)

    def test_ones_channel_is_coverage_and_background_term(self):
        """[s, 1] with bg 0 gives A = 1 - T_final; a nonzero bg adds (1 - A) * bg per channel."""
        sc = _random_scene(1500, seed=2)
        s = torch.rand(1500, 1, generator=sc["gen"]).cuda()
        feats = torch.cat([s, torch.ones_like(s)], 1)
        out0, _, _, _ = _feature_render(sc, feats, torch.zeros(2, device="cuda"), grad=False)
        A = out0[1]
        # coverage from the RGB rasterizer: white Gaussians over black
        white, _, _ = GaussianRasterizer(_settings(torch.zeros(3, device="cuda")))(
            means3D=sc["means"], means2D=torch.zeros_like(sc["means"]), opacities=sc["opac"],
            colors_precomp=torch.ones(1500, 3, device="cuda"), scales=sc["scales"], rotations=sc["rots"])
        self.assertLess((A - white[0]).abs().max().item(), 1e-6)
        self.assertGreater(A.max().item(), 0.5)
        self.assertLess(A.min().item(), 0.5)

        bg = torch.tensor([0.7, 0.25], device="cuda")
        out_bg, _, _, _ = _feature_render(sc, feats, bg, grad=False)
        expected = out0 + (1.0 - A)[None] * bg[:, None, None]
        self.assertLess((out_bg - expected).abs().max().item(), 1e-6)

    def test_many_channels_match_single_channel_renders(self):
        """C=70 (chunks 32+32+6) equals 70 one-channel renders, forward and backward."""
        n, C = 400, 70
        sc = _random_scene(n, seed=3)
        feats = torch.randn(n, C, generator=sc["gen"]).cuda()
        bg = torch.randn(C, generator=sc["gen"]).cuda()
        w = torch.randn(C, 48, 56, generator=sc["gen"]).cuda()

        out, _, _, lf = _feature_render(sc, feats, bg)
        (out * w).sum().backward()

        sum_opac = torch.zeros_like(sc["opac"])
        sum_m2d = torch.zeros_like(sc["means"])
        for c in range(C):
            oc, _, _, lc = _feature_render(sc, feats[:, c:c + 1], bg[c:c + 1])
            (oc * w[c:c + 1]).sum().backward()
            self.assertLess((oc[0] - out[c]).abs().max().item(), 1e-5, msg="channel %d" % c)
            self.assertLess((lc["feats"].grad[:, 0] - lf["feats"].grad[:, c]).abs().max().item(), 1e-4,
                            msg="dL/dfeature channel %d" % c)
            sum_opac += lc["opac"].grad
            sum_m2d += lc["m2d"].grad
        # geometry gradients are linear in the per-channel losses
        for got, ref in ((lf["opac"].grad, sum_opac), (lf["m2d"].grad, sum_m2d)):
            self.assertLess((got - ref).abs().max().item(), 1e-3 * ref.abs().max().item() + 1e-5)

    def test_inverse_depth_gradient_counted_once(self):
        """A loss on inverse depth only gives the same geometry gradient for C=1 and C=70."""
        n = 400
        sc = _random_scene(n, seed=4)
        wd = torch.randn(1, 48, 56, generator=sc["gen"]).cuda()
        grads = []
        for C in (1, 70):
            feats = torch.rand(n, C, generator=sc["gen"]).cuda()
            _, invd, _, lf = _feature_render(sc, feats, torch.zeros(C, device="cuda"))
            (invd * wd).sum().backward()
            grads.append(lf["opac"].grad.clone())
        self.assertGreater(grads[0].abs().max().item(), 0.0)
        self.assertLess((grads[0] - grads[1]).abs().max().item(), 1e-4 * grads[0].abs().max().item() + 1e-6)

    def test_gradients_match_finite_differences(self):
        """Analytic dL/dfeatures, dL/dopacity, dL/dmeans3D vs central differences (float32)."""
        n, C = 12, 2
        sc = _random_scene(n, seed=5, spread=0.8)
        sc["scales"] = sc["scales"] * 2.0
        feats = torch.rand(n, C, generator=sc["gen"]).cuda()
        bg = torch.tensor([0.3, 0.8], device="cuda")
        w = torch.randn(C, 32, 32, generator=sc["gen"]).cuda()

        def loss_of(means, opac, f):
            o, _, _ = GaussianRasterizer(_settings(bg, 32, 32)).render_features(
                means3D=means, means2D=torch.zeros_like(means), features=f, opacities=opac,
                scales=sc["scales"], rotations=sc["rots"])
            return (o * w).sum()

        means = sc["means"].clone().requires_grad_(True)
        opac = sc["opac"].clone().requires_grad_(True)
        f = feats.clone().requires_grad_(True)
        loss_of(means, opac, f).backward()

        def fd(tensor_name, eps):
            base = {"means": sc["means"], "opac": sc["opac"], "f": feats}
            ref = base[tensor_name]
            g = torch.zeros_like(ref)
            for i in range(ref.numel()):
                plus, minus = ref.clone(), ref.clone()
                plus.view(-1)[i] += eps
                minus.view(-1)[i] -= eps
                args_p = dict(base, **{tensor_name: plus})
                args_m = dict(base, **{tensor_name: minus})
                with torch.no_grad():
                    g.view(-1)[i] = (loss_of(args_p["means"], args_p["opac"], args_p["f"])
                                     - loss_of(args_m["means"], args_m["opac"], args_m["f"])) / (2 * eps)
            return g

        # The means step must be small: the loss is strongly curved in the means
        # and eps=1e-3 leaves ~10% truncation error even on the (unchanged) RGB
        # rasterizer; at 3e-4 RGB and feature paths both agree to ~0.2%.
        for name, analytic, eps in (("f", f.grad, 1e-2), ("opac", opac.grad, 1e-3), ("means", means.grad, 3e-4)):
            numeric = fd(name, eps)
            rel = (analytic - numeric).norm().item() / max(numeric.norm().item(), 1e-8)
            self.assertLess(rel, 0.03, msg="%s relative error %.4f" % (name, rel))

    def test_background_channel_mismatch_raises(self):
        sc = _random_scene(10, seed=6)
        with self.assertRaises(ValueError):
            _feature_render(sc, torch.rand(10, 2, device="cuda"), torch.zeros(3, device="cuda"), grad=False)


@unittest.skipUnless(HAVE_FEATURES, "needs CUDA and the rebuilt rasterizer")
class RenderSemanticCoverageTests(unittest.TestCase):
    """gaussian_renderer.render_semantic_coverage with a duck-typed model and camera."""

    def _fixture(self):
        sc = _random_scene(300, seed=7)
        view, full = _proj()
        cam = types.SimpleNamespace(FoVx=2 * math.atan(TAN), FoVy=2 * math.atan(TAN), image_height=40,
                                    image_width=44, world_view_transform=view, full_proj_transform=full,
                                    camera_center=torch.zeros(3, device="cuda"))
        xyz = sc["means"].clone().requires_grad_(True)
        opac = sc["opac"].clone().requires_grad_(True)
        pc = types.SimpleNamespace(get_xyz=xyz, get_opacity=opac, get_scaling=sc["scales"],
                                   get_rotation=sc["rots"], active_sh_degree=0)
        pipe = types.SimpleNamespace(debug=False, antialiasing=False, compute_cov3D_python=False)
        return cam, pc, pipe, xyz, opac

    def test_semantic_only_gradient_and_coverage(self):
        from gaussian_renderer import render_semantic_coverage
        cam, pc, pipe, xyz, opac = self._fixture()
        sem = torch.full((300,), 0.5, device="cuda", requires_grad=True)
        S, A = render_semantic_coverage(cam, pc, pipe, sem)
        self.assertEqual(tuple(S.shape), (40, 44))
        # uniform s = 0.5 -> S = 0.5 * A exactly (same weights, linear)
        self.assertLess((S - 0.5 * A).abs().max().item(), 1e-6)
        S.sum().backward()
        self.assertIsNotNone(sem.grad)
        self.assertGreater(sem.grad.abs().sum().item(), 0.0)
        self.assertIsNone(xyz.grad)   # geometry detached by default
        self.assertIsNone(opac.grad)

    def test_per_gaussian_sigmoid_render_stays_in_unit_range(self):
        """Activation "sigmoid": rendering p_i = sigmoid(logit_i) gives S/A in [0, 1]
        for any logits (no cancellation possible), and the unclamped loss reaches
        every logit that contributes to a covered pixel."""
        from gaussian_renderer import render_semantic_coverage
        from utils.loss_utils import semantic_full_render_loss
        cam, pc, pipe, _, _ = self._fixture()
        g = torch.Generator(device="cuda").manual_seed(3)
        logit = (torch.randn(300, device="cuda", generator=g) * 8.0).requires_grad_(True)
        S, A = render_semantic_coverage(cam, pc, pipe, torch.sigmoid(logit))
        covered = A > 1e-4
        z = S[covered] / A[covered]
        self.assertGreaterEqual(z.min().item(), -1e-5)
        self.assertLessEqual(z.max().item(), 1.0 + 1e-5)
        target = torch.ones_like(S)
        loss, _ = semantic_full_render_loss(S, A, target, bounded=True, min_valid_pixels=1)
        loss.backward()
        # every visible Gaussian is pushed towards the object label (gradient < 0)
        self.assertGreater(int((logit.grad < 0).sum()), 0)
        self.assertEqual(int((logit.grad > 0).sum()), 0)


class SemanticFullRenderLossTests(unittest.TestCase):
    """Pure tensor tests of utils.loss_utils.semantic_full_render_loss (CPU)."""

    def test_coverage_normalisation_removes_coverage_dependence(self):
        target = (torch.rand(20, 20) > 0.5).float()
        s = torch.full((20, 20), 0.8)
        losses = []
        for a in (1.0, 0.6, 0.2):
            A = torch.full((20, 20), a)
            loss, _ = semantic_full_render_loss(s * A, A, target)
            losses.append(loss.item())
        ref = F.binary_cross_entropy(s, target).item()
        for l in losses:
            self.assertAlmostEqual(l, ref, places=4)

    def test_uncovered_pixels_ignored_and_coverage_not_trained(self):
        target = torch.zeros(10, 10)
        target[:, :5] = 1.0
        A = torch.zeros(10, 10)
        A[:, :5] = 0.9                            # only the left half is covered
        A.requires_grad_(True)
        S = (0.9 * A).detach().requires_grad_(True)
        loss, stats = semantic_full_render_loss(S, A, target)
        self.assertEqual(stats["semantic_valid_pixels"], 50.0)
        loss.backward()
        self.assertIsNone(A.grad)
        self.assertTrue(torch.all(S.grad[:, 5:] == 0))

    def test_too_few_covered_pixels_returns_none(self):
        loss, _ = semantic_full_render_loss(torch.zeros(10, 10), torch.zeros(10, 10), torch.zeros(10, 10))
        self.assertIsNone(loss)

    def test_unnormalised_mode_is_bce_of_clamped_sum(self):
        S = torch.rand(8, 8) * 1.2
        target = (torch.rand(8, 8) > 0.5).float()
        loss, _ = semantic_full_render_loss(S, torch.ones(8, 8), target, normalize_by_coverage=False)
        self.assertAlmostEqual(loss.item(), F.binary_cross_entropy(S.clamp(0, 1), target).item(), places=6)

    def test_logits_mode_is_bce_of_sigmoid_of_mean_logit(self):
        target = (torch.rand(12, 12) > 0.5).float()
        z = torch.randn(12, 12) * 3
        A = torch.rand(12, 12) * 0.9 + 0.1
        loss, _ = semantic_full_render_loss(z * A, A, target, logits=True)
        # coverage-weighted mean of BCE(sigmoid(S/A), mask)
        bce = F.binary_cross_entropy_with_logits(z * A / (A + 1e-6), target, reduction="none")
        self.assertAlmostEqual(loss.item(), ((A * bce).sum() / (A.sum() + 1e-6)).item(), places=5)

    def test_clamp_kills_wrong_pixel_gradient_but_logits_do_not(self):
        # One background pixel whose field overshot to 1.3: wrong (should be 0).
        target = torch.zeros(4, 4)
        A = torch.ones(4, 4)
        S = torch.full((4, 4), 0.2)
        S[0, 0] = 1.3
        S.requires_grad_(True)
        loss, _ = semantic_full_render_loss(S, A, target, min_valid_pixels=1)
        loss.backward()
        self.assertEqual(float(S.grad[0, 0]), 0.0)            # probability field: clamped, no gradient
        S.grad = None
        loss, _ = semantic_full_render_loss(S, A, target, logits=True, min_valid_pixels=1)
        loss.backward()
        self.assertGreater(float(S.grad[0, 0]), 0.0)          # logit field: pushed down

    def test_bounded_mode_is_unclamped_bce_of_mean_probability(self):
        target = (torch.rand(12, 12) > 0.5).float()
        A = torch.rand(12, 12) * 0.9 + 0.1
        z = torch.rand(12, 12)                     # weighted mean of [0,1] values
        loss, _ = semantic_full_render_loss(z * A, A, target, bounded=True)
        zz = z * A / (A + 1e-6)
        bce = -(target * torch.log(zz + 1e-6) + (1 - target) * torch.log(1 - zz + 1e-6))
        self.assertAlmostEqual(loss.item(), ((A * bce).sum() / (A.sum() + 1e-6)).item(), places=5)

    def test_bounded_mode_keeps_gradient_where_the_clamp_kills_it(self):
        # Object pixel (target 1) whose contributors are all ~0: wrong, z far below eps.
        target = torch.ones(4, 4)
        A = torch.ones(4, 4)
        S = torch.full((4, 4), 0.8)
        S[0, 0] = 1e-9
        S.requires_grad_(True)
        loss, _ = semantic_full_render_loss(S, A, target, min_valid_pixels=1)
        loss.backward()
        self.assertEqual(float(S.grad[0, 0]), 0.0)            # clamped probability: no gradient
        S.grad = None
        loss, _ = semantic_full_render_loss(S, A, target, bounded=True, min_valid_pixels=1)
        loss.backward()
        self.assertLess(float(S.grad[0, 0]), 0.0)             # bounded: pushed up

    def test_bounded_unnormalised_mode_is_bce_of_sum(self):
        S = torch.rand(8, 8)
        target = (torch.rand(8, 8) > 0.5).float()
        loss, _ = semantic_full_render_loss(S, torch.ones(8, 8), target,
                                            normalize_by_coverage=False, bounded=True)
        bce = -(target * torch.log(S + 1e-6) + (1 - target) * torch.log(1 - S + 1e-6))
        self.assertAlmostEqual(loss.item(), bce.mean().item(), places=5)

    def test_logits_and_bounded_are_exclusive(self):
        with self.assertRaises(ValueError):
            semantic_full_render_loss(torch.zeros(4, 4), torch.ones(4, 4), torch.zeros(4, 4),
                                      logits=True, bounded=True)

    def test_logits_need_coverage_normalisation(self):
        with self.assertRaises(ValueError):
            semantic_full_render_loss(torch.zeros(4, 4), torch.ones(4, 4), torch.zeros(4, 4),
                                      normalize_by_coverage=False, logits=True)


if __name__ == "__main__":
    unittest.main()
