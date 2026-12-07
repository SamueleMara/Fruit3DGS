# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh


def _raster_settings(viewpoint_camera, pc: GaussianModel, pipe, bg: torch.Tensor, scaling_modifier=1.0):
    """Build the rasterizer settings for one camera.

    Args:
        viewpoint_camera: Camera with FoV, image size and world->view / full
            projection transforms.
        pc: GaussianModel (only its active SH degree is read).
        pipe: PipelineParams (debug / antialiasing flags).
        bg: background on the GPU, one value per rendered channel
            (3 for RGB, C for a C-channel feature render).
        scaling_modifier: global scale multiplier for the Gaussians.
    """
    return GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=math.tan(viewpoint_camera.FoVx * 0.5),
        tanfovy=math.tan(viewpoint_camera.FoVy * 0.5),
        bg=bg,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing
    )


def render_feature_field(viewpoint_camera, pc: GaussianModel, pipe, features: torch.Tensor,
                         bg_feature=None, scaling_modifier=1.0, detach_geometry=False):
    """Composite a per-Gaussian feature tensor over ALL contributors.

    Uses the full-contributor CUDA feature rasterizer (front-to-back, every
    Gaussian that passes the alpha tests, exactly like RGB):
        out[c, p] = sum_i features[i, c] * alpha_i(p) * T_i(p) + T_final(p) * bg_feature[c]

    Args:
        viewpoint_camera: Camera to render from.
        pc: GaussianModel supplying geometry and opacity.
        pipe: PipelineParams.
        features: [N, C] float tensor, one row per Gaussian, any C >= 1.
        bg_feature: [C] background per feature channel (default zeros). It is
            independent of the RGB background used for the colour loss.
        scaling_modifier: global scale multiplier.
        detach_geometry: if True, means / opacity / covariance are detached so
            the loss on this render trains only `features`.

    Returns:
        dict with "render" [C, H, W], "radii" [N], "visibility_filter",
        "depth" [1, H, W] (inverse depth).
    """
    if features.ndim != 2 or features.shape[0] != pc.get_xyz.shape[0]:
        raise ValueError("features must have shape [N, C] with N = number of Gaussians")
    features = features.float()
    if bg_feature is None:
        bg_feature = torch.zeros(features.shape[1], device=features.device, dtype=features.dtype)
    bg_feature = bg_feature.to(device=features.device, dtype=features.dtype).reshape(-1)
    if bg_feature.numel() != features.shape[1]:
        raise ValueError("bg_feature must have {} entries, got {}".format(features.shape[1], bg_feature.numel()))

    def geo(t):
        return t.detach() if detach_geometry else t

    rasterizer = GaussianRasterizer(raster_settings=_raster_settings(
        viewpoint_camera, pc, pipe, bg_feature, scaling_modifier))
    scales, rotations, cov3D_precomp = None, None, None
    if pipe.compute_cov3D_python:
        cov3D_precomp = geo(pc.get_covariance(scaling_modifier))
    else:
        scales = geo(pc.get_scaling)
        rotations = geo(pc.get_rotation)
    # Screen-space gradients are only meaningful (for densification) when the
    # geometry is trainable through this render.
    means2D = torch.zeros_like(pc.get_xyz, requires_grad=not detach_geometry)

    rendered, radii, invdepth = rasterizer.render_features(
        means3D=geo(pc.get_xyz),
        means2D=means2D,
        features=features,
        opacities=geo(pc.get_opacity),
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp)
    return {
        "render": rendered,
        "radii": radii,
        "visibility_filter": (radii > 0).nonzero(),
        "depth": invdepth,
    }


def render_semantic_coverage(viewpoint_camera, pc: GaussianModel, pipe, semantic: torch.Tensor,
                             scaling_modifier=1.0, detach_geometry=True):
    """Render the semantic sum S and the accumulated opacity A in one pass.

    Two channels [semantic_i, 1] are composited over all contributors with a
    zero background, so
        S(p) = sum_i s_i alpha_i T_i      (semantic, background semantic = 0)
        A(p) = sum_i     alpha_i T_i = 1 - T_final(p)   (coverage)
    both from the same front-to-back weights.

    Args:
        semantic: [N] (or [N, 1]) per-Gaussian semantic value.
        detach_geometry: default True, so the semantic loss trains only the
            semantic values (as the top-K loss and RigEuler3DGS do).

    Returns:
        (S [H, W], A [H, W]); only S carries a gradient (to `semantic`).
    """
    semantic = semantic.reshape(-1, 1).float()
    features = torch.cat([semantic, torch.ones_like(semantic)], dim=1)
    out = render_feature_field(viewpoint_camera, pc, pipe, features,
                               bg_feature=torch.zeros(2, device=semantic.device),
                               scaling_modifier=scaling_modifier,
                               detach_geometry=detach_geometry)["render"]
    return out[0], out[1]


def render(viewpoint_camera, pc: GaussianModel, pipe, bg_color: torch.Tensor,
           scaling_modifier=1.0, separate_sh=False, override_color=None,
           use_trained_exp=False, contrib=False, K=8):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    With contrib=True the top-K contributor record (K most opaque Gaussians
    per pixel, non-differentiable) is returned too; for a differentiable
    full-contributor semantic render use render_semantic_coverage().
    """
    # Create zero tensor for screen-space points (for gradients)
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda")
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Setup rasterization configuration
    raster_settings = _raster_settings(viewpoint_camera, pc, pipe, bg_color, scaling_modifier)

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # Covariance or scale/rotation
    scales, rotations, cov3D_precomp = None, None, None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # SHs or precomputed colors
    shs, colors_precomp = None, None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1)
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            if separate_sh:
                dc, shs = pc.get_features_dc, pc.get_features_rest
            else:
                shs = pc.get_features
    else:
        colors_precomp = override_color

    # ---------------- RASTERIZATION ---------------- #
    if separate_sh:
        if contrib:
            # Call the updated rasterizer with top-K contributor tracking
            rendered_image, radii, depth_image, contrib_indices, contrib_opacities = rasterizer(
                means3D=means3D,
                means2D=means2D,
                dc=dc,
                shs=shs,
                colors_precomp=colors_precomp,
                opacities=opacity,
                scales=scales,
                rotations=rotations,
                cov3D_precomp=cov3D_precomp,
                contrib=True,
                K=K
            )
        else:
            rendered_image, radii, depth_image = rasterizer(
                means3D=means3D,
                means2D=means2D,
                dc=dc,
                shs=shs,
                colors_precomp=colors_precomp,
                opacities=opacity,
                scales=scales,
                rotations=rotations,
                cov3D_precomp=cov3D_precomp
            )
    else:
        if contrib:
            # Call the updated rasterizer with top-K contributor tracking
            rendered_image, radii, depth_image, contrib_indices, contrib_opacities = rasterizer(
                means3D=means3D,
                means2D=means2D,
                shs=shs,
                colors_precomp=colors_precomp,
                opacities=opacity,
                scales=scales,
                rotations=rotations,
                cov3D_precomp=cov3D_precomp,
                contrib=True,
                K=K
            )
        else:
            rendered_image, radii, depth_image = rasterizer(
                means3D=means3D,
                means2D=means2D,
                shs=shs,
                colors_precomp=colors_precomp,
                opacities=opacity,
                scales=scales,
                rotations=rotations,
                cov3D_precomp=cov3D_precomp
            )

    # Apply exposure if training
    if use_trained_exp and rendered_image is not None:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        rendered_image = torch.matmul(rendered_image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3, None, None]

    # Clamp and package outputs
    if rendered_image is not None:
        rendered_image = rendered_image.clamp(0, 1)
        visibility_filter = (radii > 0).nonzero() if radii is not None else None
    else:
        visibility_filter = None

    out = {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": visibility_filter,
        "radii": radii,
        "depth": depth_image
    }

    # Include contributor outputs if requested
    if contrib:
        out["contrib_indices"] = contrib_indices
        out["contrib_opacities"] = contrib_opacities

    return out
