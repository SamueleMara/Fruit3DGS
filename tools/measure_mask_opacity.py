"""Accumulated opacity of a trained model on mask background vs. mask object.

For every training camera, the accumulated alpha A = 1 - T is recovered from
two renders of the production renderer, over white and over black:
I_b = C + T * b, so T = mean_c(I_1 - I_0). Reported per model:

  background_alpha_mean  mean A on pixels with mask == 0 (leakage; lower is better)
  object_alpha_mean      mean A on pixels with mask == 1 (object coverage)
  num_gaussians

Semantic field (per-Gaussian `semantic_mask` s_i), same metrics for any model:

  semantic_iou_full      IoU(mask, {S/A > 0.5 and A > 0.5}), S and A from the
                         exact full-contributor render (render_semantic_coverage)
                         of the per-Gaussian probabilities s_i: the pixel
                         prediction the "sigmoid" (and "none") training loss uses
  semantic_iou_full_raw  IoU(mask, {S > 0.5})
  semantic_iou_full_logit IoU(mask, {sigmoid(S_l/A) > 0.5 and A > 0.5}), S_l the
                         render of the per-Gaussian logits logit(s_i) (s_i
                         clamped to [1e-6, 1-1e-6]): the pixel prediction the
                         "render_sigmoid" training loss uses. Only meaningful
                         for models trained with that activation.
  semantic_iou_topk      IoU(mask, {F_topK > 0.5}), F_topK = the top-K composite
                         the published loss trains (topk_semantic_composite)
  semantic_separation    mean S/A on covered mask pixels minus on covered
                         non-mask pixels (higher = better separated)
  semantic_frac_outside_01 / semantic_frac_saturated  fraction of Gaussians with
                         s outside [0, 1] / with s > 0.99
IoUs are pooled over all masked training cameras.

Usage:
  python tools/measure_mask_opacity.py -s <dataset> -m <model_dir> --mask_dir <masks> [--iteration N] [--topk_K 8]
"""
import json
import os
import sys
from argparse import ArgumentParser

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from arguments import ModelParams, PipelineParams  # noqa: E402
from gaussian_renderer import render, render_semantic_coverage  # noqa: E402
from scene import Scene, GaussianModel  # noqa: E402
from utils.general_utils import inverse_sigmoid  # noqa: E402
from utils.loss_utils import topk_semantic_composite, semantic_pixel_prediction  # noqa: E402


@torch.no_grad()
def accumulated_alpha(camera, gaussians, pipe):
    white = torch.ones(3, device="cuda")
    black = torch.zeros(3, device="cuda")
    i1 = render(camera, gaussians, pipe, white)["render"]
    i0 = render(camera, gaussians, pipe, black)["render"]
    transmittance = (i1 - i0).mean(0)
    return (1.0 - transmittance).clamp(0.0, 1.0)


@torch.no_grad()
def measure(scene, gaussians, pipe):
    bg_sum = bg_n = obj_sum = obj_n = 0.0
    used = 0
    for cam in scene.getTrainCameras():
        if cam.mask is None:
            continue
        alpha = accumulated_alpha(cam, gaussians, pipe)
        mask = cam.mask.cuda() > 0.5
        bg_sum += float(alpha[~mask].sum())
        bg_n += float((~mask).sum())
        obj_sum += float(alpha[mask].sum())
        obj_n += float(mask.sum())
        used += 1
    if used == 0:
        raise RuntimeError("No camera has a mask in --mask_dir")
    return {
        "cameras": used,
        "background_alpha_mean": bg_sum / max(bg_n, 1.0),
        "object_alpha_mean": obj_sum / max(obj_n, 1.0),
        "num_gaussians": int(gaussians.get_xyz.shape[0]),
    }


@torch.no_grad()
def semantic_metrics(scene, gaussians, pipe, topk_K=8):
    """Semantic-field agreement with the masks (see module docstring)."""
    sem = gaussians.get_sem.detach()
    black = torch.zeros(3, device="cuda")
    counts = {name: [0.0, 0.0] for name in ("full", "full_raw", "full_logit", "topk")}  # [intersection, union]
    sem_logit = inverse_sigmoid(sem.clamp(1e-6, 1.0 - 1e-6))
    on_sum = on_n = off_sum = off_n = 0.0
    for cam in scene.getTrainCameras():
        if cam.mask is None:
            continue
        mask = cam.mask.cuda().reshape(int(cam.image_height), int(cam.image_width)) > 0.5
        S, A = render_semantic_coverage(cam, gaussians, pipe, sem)
        shat = S / (A + 1e-6)
        covered = A > 0.5
        out = render(cam, gaussians, pipe, black, contrib=True, K=topk_K)
        f_topk = topk_semantic_composite(sem, out["contrib_indices"], out["contrib_opacities"])
        S_l, _ = render_semantic_coverage(cam, gaussians, pipe, sem_logit)
        _, p_logit, _ = semantic_pixel_prediction(S_l, A, logits=True)
        preds = {"full": (shat > 0.5) & covered, "full_raw": S > 0.5,
                 "full_logit": (p_logit > 0.5) & covered, "topk": f_topk > 0.5}
        for name, pred in preds.items():
            counts[name][0] += float((pred & mask).sum())
            counts[name][1] += float((pred | mask).sum())
        on, off = mask & covered, (~mask) & covered
        on_sum += float(shat[on].sum()); on_n += float(on.sum())
        off_sum += float(shat[off].sum()); off_n += float(off.sum())
    result = {"semantic_iou_" + n: c[0] / max(c[1], 1.0) for n, c in counts.items()}
    result["semantic_separation"] = on_sum / max(on_n, 1.0) - off_sum / max(off_n, 1.0)
    result["semantic_frac_outside_01"] = float(((sem < 0) | (sem > 1)).float().mean())
    result["semantic_frac_saturated"] = float((sem > 0.99).float().mean())
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--mask_dir", required=True)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--out", default=None, help="optional JSON output path")
    parser.add_argument("--topk_K", type=int, default=8, help="K of the top-K semantic composite")
    args = parser.parse_args()

    dataset = lp.extract(args)
    dataset.rgb_mask_dir = ""  # measuring only; never changes how cameras load
    pipe = pp.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False,
                  mask_dir=os.path.abspath(args.mask_dir))
    result = measure(scene, gaussians, pipe)
    if gaussians.semantic_mask is not None:
        result.update(semantic_metrics(scene, gaussians, pipe, args.topk_K))
    result.update({"model_path": dataset.model_path, "iteration": scene.loaded_iter})
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
