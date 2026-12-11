"""Trace where the binary-mask (semantic) loss sends its gradient, on a trained model.

For every masked training camera the production loss path is run once:
    full_semantic_mask_loss -> render_semantic_coverage -> CUDA feature rasterizer
and backpropagated. Reported (pooled over cameras):

  grad_norm_<param>        L2 norm of the gradient each GaussianModel parameter
                           receives from the mask loss alone (expected: only the
                           semantic field, geometry detached).
  pixels_*                 covered pixels (A > 0) split by the per-pixel
                           prediction that enters the BCE
                           (utils.loss_utils.semantic_pixel_prediction):
                             live        p strictly inside the clamp range
                                         -> gradient flows
                             dead_ok     p clamped AND on the correct side
                             dead_wrong  p clamped AND on the wrong side of the
                                         mask label -> the pixel is wrong but
                                         sends no gradient (cannot be fixed)
                           both as a fraction of covered pixels and of the total
                           loss weight (A).
  gaussians_*              Gaussians visible in at least one camera, and the
                           fraction of them whose semantic value got a zero
                           gradient over all cameras; fraction of visible
                           Gaussians whose value is outside [0, 1].

Breakdown of the dead (clamped) pixels, i.e. WHY a pixel loses its gradient
(the prediction z = S/A is the opacity-weighted mean of the field over the
pixel's contributors, so z leaves [0, 1] only if some contributors do):

  z_{fg,bg}_{below0,inside,above1}  distribution of z over covered object
                           (fg) / background (bg) pixels.
  dead_wrong_{fg_low,bg_high}_share  dead wrong pixels that are object pixels
                           with z <= 0 / background pixels with z >= 1.
  dead_wrong_boundary_{le2,le5}px_share, dead_wrong_boundary_median_px
                           distance of dead wrong pixels to the mask edge
                           (cv2.distanceTransform, pixels).
  dead_wrong_coverage_mean  mean A over dead wrong pixels.
  culprit_*                the Gaussians that make the dead wrong pixels:
                           exposure e_i = sum over dead wrong pixels of
                           alpha_i T_i (= gradient of sum S over those pixels,
                           from the production rasterizer); reported as
                           the number with e_i > 0 and the exposure-weighted
                           share of field values > 1, < 0, in [0, 1].

Per-Gaussian label exposure (both activations; the class of a pixel is
pred > 0.5 vs the mask):

  fg_pred_bg_frac / bg_pred_fg_frac  covered object pixels predicted background /
                           covered background pixels predicted object.
  exposure_*               for each Gaussian, e = sum over pixels of alpha_i T_i
                           (gradient of the summed render, production
                           rasterizer), split by pixel class: object (fg),
                           background (bg), fg predicted bg (miss), bg
                           predicted fg (false). Object share of a Gaussian:
                           f_i = e_fg / (e_fg + e_bg). Reported per f_i bin:
                           number of Gaussians, share of the total miss / false
                           exposure, and mean semantic probability (get_sem).

Per-Gaussian lineage (only if the model was trained with --track_lineage, i.e.
point_cloud/iteration_N/lineage.npz exists; utils.gaussian_lineage). For each
f_i bin above, with "prev" = the latest earlier iteration that also has a
lineage.npz:

  exposure_<bin>_{init,clone,split}_frac        share of the bin's Gaussians by
                           how they were born (initial cloud / clone / split).
  exposure_<bin>_{init,clone,split}_miss_share  share of the bin's miss
                           exposure carried by each kind.
  exposure_<bin>_born_after_prev_frac / _miss_share   Gaussians whose id did not
                           exist at prev (born since), share of count / of the
                           bin's miss exposure.
  exposure_<bin>_mean_birth_iter
  exposure_<bin>_mean_prob_at_birth        get_sem when the row was created
                           (a clone/split child inherits its parent's value).
  exposure_<bin>_mean_prob_at_prev         get_sem at prev, Gaussians alive at
                           prev only (NaN if none); _mean_prob_now_alive_at_prev
                           is the current value of the same Gaussians.
  exposure_<bin>_miss_weighted_prob_{birth,now}  miss-exposure-weighted means.

Usage:
  python tools/trace_mask_gradient.py -s <dataset> -m <model_dir> --mask_dir <masks> \
      [--iteration N] [--semantic_activation none|sigmoid|render_sigmoid] [--out trace.json]

Pass the activation the model was TRAINED with: it is read from the command
line, not from the model's cfg_args (default render_sigmoid). A model loaded
from a PLY holds probabilities: trace a legacy model with --semantic_activation
none. With sigmoid / render_sigmoid the stored probabilities are mapped back
to logits (clamped to 1e-6), i.e. the field the loss trained.

"field" below is the rendered per-Gaussian value (GaussianModel.
semantic_render_field): probabilities for sigmoid, raw values for none, logits
for render_sigmoid (for which the [0, 1] and z statistics are NaN).
"""
import json
import os
import sys
from argparse import ArgumentParser
from types import SimpleNamespace

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arguments import ModelParams, PipelineParams  # noqa: E402
from gaussian_renderer import render_semantic_coverage, render_feature_field  # noqa: E402
from scene import Scene, GaussianModel  # noqa: E402
from utils.gaussian_lineage import KIND_NAMES, LINEAGE_FILENAME, load_lineage  # noqa: E402
from utils.loss_utils import semantic_pixel_prediction  # noqa: E402
from utils.semantic_supervision import full_semantic_mask_loss  # noqa: E402

GEOMETRY_PARAMS = ("_xyz", "_features_dc", "_features_rest", "_opacity", "_scaling", "_rotation")


def find_lineage(model_path, iteration):
    """Lineage of `iteration` and of the latest earlier saved iteration, or None for either.

    Returns:
        (lineage, prev_lineage): dicts from utils.gaussian_lineage.load_lineage.
    """
    root = os.path.join(model_path, "point_cloud")
    its = []
    for d in os.listdir(root):
        if d.startswith("iteration_") and os.path.isfile(os.path.join(root, d, LINEAGE_FILENAME)):
            its.append(int(d.split("_")[1]))
    cur = load_lineage(os.path.join(root, "iteration_{}".format(iteration), LINEAGE_FILENAME)) \
        if iteration in its else None
    earlier = [i for i in its if i < iteration]
    prev = None
    if cur is not None and earlier:
        prev = load_lineage(os.path.join(root, "iteration_{}".format(max(earlier)), LINEAGE_FILENAME))
        prev["saved_iteration"] = np.int64(max(earlier))  # from the folder name (older files lack the field)
    return cur, prev


def lineage_bin_stats(sel, miss, prob, lineage, prev):
    """Lineage breakdown of one exposure bin (keys described in the module docstring).

    Args:
        sel: (N,) bool numpy, Gaussians in the bin (rows aligned with the PLY).
        miss: (N,) float numpy, per-Gaussian miss exposure.
        prob: (N,) float numpy, current get_sem.
        lineage: dict for the traced iteration (rows aligned with the PLY).
        prev: dict for the previous saved iteration, or None.
    """
    nan = float("nan")
    out = {}
    n = int(sel.sum())
    m_tot = float(miss[sel].sum())
    kind = lineage["kind"]
    for k, name in KIND_NAMES.items():
        if name == "new":
            continue
        ks = sel & (kind == k)
        out[name + "_frac"] = int(ks.sum()) / n if n else nan
        out[name + "_miss_share"] = float(miss[ks].sum()) / m_tot if m_tot > 0 else nan
    out["mean_birth_iter"] = float(lineage["birth_iter"][sel].mean()) if n else nan
    out["mean_prob_at_birth"] = float(lineage["sem_birth"][sel].mean()) if n else nan
    w = miss[sel]
    out["miss_weighted_prob_birth"] = float((w * lineage["sem_birth"][sel]).sum() / w.sum()) if m_tot > 0 else nan
    out["miss_weighted_prob_now"] = float((w * prob[sel]).sum() / w.sum()) if m_tot > 0 else nan
    if prev is not None:
        order = np.argsort(prev["id"])
        prev_ids = prev["id"][order]
        pos = np.clip(np.searchsorted(prev_ids, lineage["id"]), 0, len(prev_ids) - 1)
        alive_prev = prev_ids[pos] == lineage["id"]
        prob_prev = np.where(alive_prev, prev["sem_now"][order][pos], np.nan)
        born = sel & ~alive_prev
        old = sel & alive_prev
        out["born_after_prev_frac"] = int(born.sum()) / n if n else nan
        out["born_after_prev_miss_share"] = float(miss[born].sum()) / m_tot if m_tot > 0 else nan
        out["mean_prob_at_prev"] = float(prob_prev[old].mean()) if old.any() else nan
        out["mean_prob_now_alive_at_prev"] = float(prob[old].mean()) if old.any() else nan
    return out


def trace_mask_gradient(scene, gaussians, pipe, opt, lineage=None, prev_lineage=None):
    """Run the mask loss on every masked training camera and classify its gradient flow.

    Args:
        scene: loaded Scene (training cameras carry `.mask`).
        gaussians: GaussianModel whose parameters require grad.
        pipe: PipelineParams.
        opt: object with `semantic_norm`; the pixel classification assumes
            "coverage" (the default loss).
        lineage, prev_lineage: optional dicts from find_lineage; lineage rows
            must be aligned with the model rows (same saved iteration).

    Returns:
        dict of floats (see module docstring).
    """
    params = {name: getattr(gaussians, name) for name in GEOMETRY_PARAMS}
    params["semantic_mask"] = gaussians.semantic_mask
    sq_norm = {name: 0.0 for name in params}
    sem_grad_abs = torch.zeros_like(gaussians.semantic_mask)
    visible = torch.zeros_like(gaussians.semantic_mask, dtype=torch.bool)
    pix = {"live": [0.0, 0.0], "dead_ok": [0.0, 0.0], "dead_wrong": [0.0, 0.0]}  # [count, A-weight]
    n_wrong = n_mask = 0.0
    zhist = {k: 0.0 for k in ("fg_below0", "fg_inside", "fg_above1", "bg_below0", "bg_inside", "bg_above1")}
    dw = {"fg_low": 0.0, "bg_high": 0.0, "le2": 0.0, "le5": 0.0, "A_sum": 0.0}
    dw_dist = []
    exposure = torch.zeros_like(gaussians.semantic_mask)
    expo = {k: torch.zeros_like(gaussians.semantic_mask) for k in ("fg", "bg", "miss", "false")}
    n_fg_pred_bg = n_bg_pred_fg = n_fg = n_bg = 0.0
    logits = gaussians.semantic_render_logits
    cams = 0
    for cam in scene.getTrainCameras():
        if cam.mask is None:
            continue
        for p in params.values():
            p.grad = None
        loss, _ = full_semantic_mask_loss(cam, gaussians, pipe, opt)
        if loss is None:
            continue
        loss.backward()
        cams += 1
        for name, p in params.items():
            if p.grad is not None:
                sq_norm[name] += float(p.grad.double().pow(2).sum())
        sem_grad_abs += gaussians.semantic_mask.grad.abs()

        with torch.no_grad():
            S, A = render_semantic_coverage(cam, gaussians, pipe, gaussians.semantic_render_field)
            H, W = S.shape
            target = cam.mask.cuda().reshape(H, W) > 0.5
            covered = A > 1e-8
            _, pred, live = semantic_pixel_prediction(
                S, A, logits=gaussians.semantic_render_logits, bounded=gaussians.semantic_render_bounded)
            wrong = (pred > 0.5) != target
            n_wrong += float((covered & wrong).sum())
            n_mask += float((covered & target).sum())
            for name, sel in (("live", covered & live),
                              ("dead_ok", covered & ~live & ~wrong),
                              ("dead_wrong", covered & ~live & wrong)):
                pix[name][0] += float(sel.sum())
                pix[name][1] += float(A[sel].sum())
            # --- where z sits, per label ---
            z = S / (A + 1e-6)
            for lab, sel_lab in (("fg", covered & target), ("bg", covered & ~target)):
                zhist[lab + "_below0"] += float((sel_lab & (z <= 0)).sum())
                zhist[lab + "_inside"] += float((sel_lab & (z > 0) & (z < 1)).sum())
                zhist[lab + "_above1"] += float((sel_lab & (z >= 1)).sum())
            # --- dead wrong pixels: side, coverage, distance to the mask edge ---
            dead_wrong = covered & ~live & wrong
            dw["fg_low"] += float((dead_wrong & target).sum())
            dw["bg_high"] += float((dead_wrong & ~target).sum())
            dw["A_sum"] += float(A[dead_wrong].sum())
            m8 = target.cpu().numpy().astype(np.uint8)
            dist_in = cv2.distanceTransform(m8, cv2.DIST_L2, 5)        # fg pixel -> nearest bg
            dist_out = cv2.distanceTransform(1 - m8, cv2.DIST_L2, 5)   # bg pixel -> nearest fg
            dist = torch.from_numpy(np.where(m8 > 0, dist_in, dist_out)).cuda()
            d = dist[dead_wrong]
            dw["le2"] += float((d <= 2).sum())
            dw["le5"] += float((d <= 5).sum())
            dw_dist.append(d.cpu())

        # --- per-Gaussian exposure to object / background / wrong pixels ---
        sels = {"fg": covered & target, "bg": covered & ~target,
                "miss": covered & target & (pred <= 0.5), "false": covered & ~target & (pred > 0.5)}
        n_fg += float(sels["fg"].sum()); n_bg += float(sels["bg"].sum())
        n_fg_pred_bg += float(sels["miss"].sum()); n_bg_pred_fg += float(sels["false"].sum())
        # dS/d(field_i) = alpha_i T_i: a detached leaf, so the weights do not
        # pick up the activation's derivative (e.g. the sigmoid's p(1-p)).
        field = gaussians.semantic_render_field.detach().clone().requires_grad_(True)
        S_x, _ = render_semantic_coverage(cam, gaussians, pipe, field)
        for k, sel in sels.items():
            if bool(sel.any()):
                expo[k] += torch.autograd.grad(S_x[sel].sum(), field, retain_graph=True)[0]
        # --- culprits: per-Gaussian weight alpha_i T_i summed over dead wrong pixels ---
        if bool(dead_wrong.any()):
            exposure += torch.autograd.grad(S_x[dead_wrong].sum(), field)[0]
        del S_x, field

        with torch.no_grad():
            # visibility: any Gaussian with positive screen radius in this view
            radii = render_feature_field(cam, gaussians, pipe, gaussians.get_sem.reshape(-1, 1).detach(),
                                         detach_geometry=True)["radii"]
            visible |= radii > 0
    if cams == 0:
        raise RuntimeError("No masked training camera produced a mask loss")
    n_pix = sum(v[0] for v in pix.values())
    w_pix = sum(v[1] for v in pix.values())
    result = {"cameras": cams}
    result.update({"grad_norm_" + k.lstrip("_"): v ** 0.5 for k, v in sq_norm.items()})
    for name, (n, w) in pix.items():
        result["pixels_{}_frac".format(name)] = n / max(n_pix, 1.0)
        result["pixels_{}_weight_frac".format(name)] = w / max(w_pix, 1e-12)
    result["pixels_mask_frac"] = n_mask / max(n_pix, 1.0)
    result["pixels_wrong_frac"] = n_wrong / max(n_pix, 1.0)
    result["wrong_pixels_without_gradient_share"] = pix["dead_wrong"][0] / max(n_wrong, 1.0)
    n_vis = int(visible.sum())
    result["gaussians_visible"] = n_vis
    result["gaussians_visible_zero_grad_frac"] = float(((sem_grad_abs == 0) & visible).sum()) / max(n_vis, 1)
    with torch.no_grad():
        field = gaussians.semantic_render_field.detach()
        # [0,1] range / z bins only mean something for a probability field
        nan = float("nan")
        result["gaussians_visible_outside01_frac"] = (nan if logits else
            float((visible & ((field < 0) | (field > 1))).sum()) / max(n_vis, 1))
        result["fg_pred_bg_frac"] = n_fg_pred_bg / max(n_fg, 1.0)
        result["bg_pred_fg_frac"] = n_bg_pred_fg / max(n_bg, 1.0)
        prob = gaussians.get_sem.detach()
        e_lab = expo["fg"] + expo["bg"]
        frac_fg = expo["fg"] / e_lab.clamp_min(1e-12)
        exposed = e_lab > 0
        bins = ((0.0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.0001))
        tot_miss, tot_false = float(expo["miss"].sum()), float(expo["false"].sum())
        result["exposure_gaussians"] = int(exposed.sum())
        if lineage is not None:
            if lineage["id"].shape[0] != prob.shape[0]:
                raise ValueError("lineage has {} rows, model has {}".format(lineage["id"].shape[0], prob.shape[0]))
            # sem_now was saved with the PLY: a mismatch means the files are not from the same save
            result["lineage_max_abs_prob_diff_vs_ply"] = float(np.nanmax(np.abs(lineage["sem_now"] - prob.cpu().numpy())))
            miss_np, prob_np = expo["miss"].cpu().numpy(), prob.cpu().numpy()
        for lo, hi in bins:
            sel = exposed & (frac_fg >= lo) & (frac_fg < hi)
            tag = "f{:02d}_{:02d}".format(int(round(lo * 100)), min(int(round(hi * 100)), 100))
            result["exposure_{}_gaussians".format(tag)] = int(sel.sum())
            result["exposure_{}_miss_share".format(tag)] = float(expo["miss"][sel].sum()) / max(tot_miss, 1e-12)
            result["exposure_{}_false_share".format(tag)] = float(expo["false"][sel].sum()) / max(tot_false, 1e-12)
            result["exposure_{}_mean_prob".format(tag)] = float(prob[sel].mean()) if bool(sel.any()) else nan
            if lineage is not None:
                for k, v in lineage_bin_stats(sel.cpu().numpy(), miss_np, prob_np, lineage, prev_lineage).items():
                    result["exposure_{}_{}".format(tag, k)] = v

        for lab in ("fg", "bg"):
            tot = sum(v for k, v in zhist.items() if k.startswith(lab))
            for k, v in zhist.items():
                if k.startswith(lab):
                    result["z_" + k] = nan if logits else v / max(tot, 1.0)
        n_dw = pix["dead_wrong"][0]
        result["dead_wrong_fg_low_share"] = dw["fg_low"] / max(n_dw, 1.0)
        result["dead_wrong_bg_high_share"] = dw["bg_high"] / max(n_dw, 1.0)
        result["dead_wrong_boundary_le2px_share"] = dw["le2"] / max(n_dw, 1.0)
        result["dead_wrong_boundary_le5px_share"] = dw["le5"] / max(n_dw, 1.0)
        all_d = torch.cat(dw_dist) if dw_dist else torch.zeros(0)
        result["dead_wrong_boundary_median_px"] = float(all_d.median()) if all_d.numel() else float("nan")
        result["dead_wrong_coverage_mean"] = dw["A_sum"] / max(n_dw, 1.0)

        e = exposure.clamp_min(0)
        culprit = e > 0
        e_sum = float(e.sum())
        result["culprit_gaussians"] = int(culprit.sum())
        result["culprit_exposure_share_field_above1"] = float(e[field > 1].sum()) / max(e_sum, 1e-12)
        result["culprit_exposure_share_field_below0"] = float(e[field < 0].sum()) / max(e_sum, 1e-12)
        result["culprit_exposure_share_field_in01"] = float(e[(field >= 0) & (field <= 1)].sum()) / max(e_sum, 1e-12)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--mask_dir", required=True)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--semantic_norm", default="coverage")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    dataset = lp.extract(args)
    dataset.rgb_mask_dir = ""
    pipe = pp.extract(args)
    gaussians = GaussianModel(dataset.sh_degree, semantic_activation=dataset.semantic_activation)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False,
                  mask_dir=os.path.abspath(args.mask_dir))
    opt = SimpleNamespace(semantic_norm=args.semantic_norm)
    lineage, prev_lineage = find_lineage(dataset.model_path, scene.loaded_iter)
    print("[lineage] {}".format("none (model not trained with --track_lineage)" if lineage is None else
          "iteration {}, previous: {}".format(scene.loaded_iter,
                                               None if prev_lineage is None else int(prev_lineage["saved_iteration"]))))
    result = trace_mask_gradient(scene, gaussians, pipe, opt, lineage, prev_lineage)
    result["lineage_prev_iteration"] = None if prev_lineage is None else int(prev_lineage["saved_iteration"])
    result.update({"model_path": dataset.model_path, "iteration": scene.loaded_iter,
                   "semantic_activation": dataset.semantic_activation})
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
