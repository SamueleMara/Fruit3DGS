#
# Semantic mask supervision: selects between the top-K contributor loss and the
# full-contributor loss, and evaluates the latter for one training view.
#
"""Semantic mask supervision for train_sem.py.

Two renderers of the per-Gaussian semantic value s_i are available
(``--semantic_render``):

``topk``  (used for the published Fruit3DGS results)
    The rasterizer records the K most opaque Gaussians per pixel; Python
    composites s_i over that list (utils.loss_utils.binary_mask_render_loss).
    Non-differentiable record, alpha-sorted, truncated at K.

``full``  (default)
    The full-contributor CUDA feature rasterizer composites [s_i, 1] over every
    contributor in depth order (gaussian_renderer.render_semantic_coverage),
    giving S = sum s_i alpha_i T_i and coverage A = 1 - T_final exactly; the
    loss is utils.loss_utils.semantic_full_render_loss. The semantic background
    is 0 and independent of the (possibly random, masked-RGB) RGB background.
"""

from gaussian_renderer import render_semantic_coverage
from utils.loss_utils import semantic_full_render_loss

SEMANTIC_RENDERERS = ("topk", "full")
SEMANTIC_NORMS = ("coverage", "none")


def validate_semantic_options(opt):
    """Check --semantic_render / --semantic_norm and return the renderer name.

    Args:
        opt: OptimizationParams namespace.

    Returns:
        "topk" or "full".

    Raises:
        ValueError on an unknown value.
    """
    mode = str(getattr(opt, "semantic_render", "full"))
    norm = str(getattr(opt, "semantic_norm", "coverage"))
    if mode not in SEMANTIC_RENDERERS:
        raise ValueError("--semantic_render must be one of {}, got '{}'".format(SEMANTIC_RENDERERS, mode))
    if norm not in SEMANTIC_NORMS:
        raise ValueError("--semantic_norm must be one of {}, got '{}'".format(SEMANTIC_NORMS, norm))
    return mode


def full_semantic_mask_loss(viewpoint_cam, gaussians, pipe, opt):
    """Full-contributor semantic mask loss for one camera.

    Args:
        viewpoint_cam: training Camera with a binary `mask` (and optional
            `alpha_mask`, used as a per-pixel weight like the top-K loss).
        gaussians: GaussianModel; its `semantic_render_field` [N] is rendered:
            "sigmoid" -> per-Gaussian probabilities sigmoid(logit_i), loss
            unclamped (bounded); "render_sigmoid" -> raw logits, sigmoid applied
            to the rendered pixel (sigmoid(S/A)); "none" -> raw values, clamped.
        pipe: PipelineParams.
        opt: OptimizationParams (reads `semantic_norm`).

    Returns:
        (loss or None, stats dict). None means no covered pixel to supervise.
    """
    S, A = render_semantic_coverage(viewpoint_cam, gaussians, pipe, gaussians.semantic_render_field,
                                    detach_geometry=True)
    pixel_weight = viewpoint_cam.alpha_mask.cuda() if getattr(viewpoint_cam, "alpha_mask", None) is not None else None
    return semantic_full_render_loss(
        S, A, viewpoint_cam.mask.cuda(), pixel_weight=pixel_weight,
        normalize_by_coverage=(str(opt.semantic_norm) == "coverage"),
        logits=gaussians.semantic_render_logits,
        bounded=gaussians.semantic_render_bounded)
