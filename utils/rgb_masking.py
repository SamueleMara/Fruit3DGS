#
# Masked RGB training: object masks as ground-truth alpha, composited over a
# per-iteration random background ("transparency carving").
#
# Ported from RigEuler3DGS (train.py::_static_visual_loss and
# utils/camera_utils.py::load_object_alpha_premult). The CUDA rasterizer needs
# no change: it already composites C + T * bg in the forward pass and carries
# the matching -T_final / (1 - alpha) * (bg . dL/dpix) term in the backward
# pass, so a background that changes every iteration is differentiated
# correctly as long as the SAME tensor is used for the render and the target.
#
# Why not "render * mask" (the legacy path): multiplying the prediction by the
# mask leaves background pixels unscored, so any geometry can sit there for
# free. Here the full image is scored. Over background the target is exactly
# the random colour of this iteration; no fixed albedo can reproduce a colour
# that changes every step, so the only way to lower the loss there is to take
# the opacity to zero. The object itself is supervised as before.
#
# Kept Python 3.7 compatible (the gaussian_splatting env).
#

import glob
import os

import cv2
import numpy as np
import torch
from PIL import Image

MASK_EXTENSIONS = ["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
MASK_EXTENSIONS = MASK_EXTENSIONS + [e.upper() for e in MASK_EXTENSIONS]


def find_mask_path(mask_dir, image_name):
    """First mask in `mask_dir` named like the image (any extension), or None.

    Same lookup the semantic masks have always used (basename + extension, in
    MASK_EXTENSIONS order), so one directory works for both.
    """
    base_name = os.path.splitext(image_name)[0]
    for ext in MASK_EXTENSIONS:
        matches = glob.glob(os.path.join(mask_dir, base_name + "." + ext))
        if matches:
            return matches[0]
    return None


def resolve_rgb_mask_dir(rgb_mask_dir):
    """Absolute mask directory, or None when masked RGB training is off."""
    if not rgb_mask_dir:
        return None
    root = os.path.abspath(rgb_mask_dir)
    if not os.path.isdir(root):
        raise FileNotFoundError(
            "--rgb_mask_dir points at {}, which is not a directory.".format(root))
    return root


def read_binary_mask(mask_path):
    """Read a binary mask (0 = background, 255 = object) as uint8 [H, W].

    Nothing is thresholded: a mask holding any other value is rejected,
    because a guessed cut silently decides which pixels count as object.

    Raises:
        ValueError if the mask is not strictly 0 / 255.
    """
    mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    off_binary = np.unique(mask[(mask != 0) & (mask != 255)])
    if off_binary.size:
        shown = ", ".join(str(int(v)) for v in off_binary[:8])
        raise ValueError(
            "{} is not binary: it also holds {}{}. White is object, black is "
            "background.".format(mask_path, shown, ", and more" if off_binary.size > 8 else ""))
    return mask


def load_object_alpha_premult(image, image_path, mask_path, resolution):
    """Ground-truth alpha and premultiplied colour at the training resolution.

    Colour is premultiplied by the mask BEFORE resizing, and colour and
    coverage are resized with the same kernel. Resizing the blacked-out RGB
    and the mask separately would average background colour into the object's
    edge (a dark halo the border Gaussians then learn); premultiplying first
    keeps `premult + (1 - alpha) * b` equal to the area average of the
    per-pixel composite.

    The mask must be binary (0 / 255): nothing is thresholded here, because a
    guessed cut silently decides which pixels are supervised as object.

    Returns (premultiplied RGB [3,H,W], alpha [1,H,W]), float32 in [0, 1].
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    mask = read_binary_mask(mask_path)
    if mask.shape != rgb.shape[:2]:
        raise ValueError(
            "Mask and image disagree on size: image {} is {}x{}, mask {} is {}x{}. "
            "They must match at source resolution; both are resized together."
            .format(image_path, rgb.shape[1], rgb.shape[0],
                    mask_path, mask.shape[1], mask.shape[0]))

    alpha0 = mask.astype(np.float32) / 255.0
    premult0 = rgb * alpha0[..., None]

    target_w, target_h = int(resolution[0]), int(resolution[1])
    src_h, src_w = alpha0.shape
    if (target_w, target_h) == (src_w, src_h):
        premult, alpha = premult0, alpha0
    else:
        # INTER_AREA when shrinking so edge alpha means coverage; never
        # INTER_NEAREST, which snaps half-covered edge pixels to 0 or 1.
        interp = cv2.INTER_AREA if (target_w < src_w or target_h < src_h) else cv2.INTER_LINEAR
        premult = cv2.resize(premult0, (target_w, target_h), interpolation=interp)
        alpha = cv2.resize(alpha0, (target_w, target_h), interpolation=interp)

    premult_t = torch.from_numpy(np.ascontiguousarray(premult.transpose(2, 0, 1))).float().clamp_(0.0, 1.0)
    alpha_t = torch.from_numpy(np.ascontiguousarray(alpha[None])).float().clamp_(0.0, 1.0)
    if not (torch.isfinite(premult_t).all() and torch.isfinite(alpha_t).all()):
        raise ValueError("Non-finite values after resizing {}".format(mask_path))
    return premult_t, alpha_t


def attach_object_alpha(cam, image, image_path, rgb_mask_dir, resolution):
    """Load this camera's object mask into cam.object_alpha / object_rgb_premult.

    Every image needs a mask: there is no all-ones fallback, because a silent
    one would supervise the whole background as object.
    """
    mask_path = find_mask_path(rgb_mask_dir, cam.image_name)
    if mask_path is None:
        raise FileNotFoundError(
            "No RGB mask for image {} in {}. --rgb_mask_dir needs one mask per "
            "image (same basename).".format(cam.image_name, rgb_mask_dir))
    premult, alpha = load_object_alpha_premult(image, image_path, mask_path, resolution)
    if tuple(alpha.shape[-2:]) != (cam.image_height, cam.image_width):
        raise ValueError("{} resized to {} but the camera is {}".format(
            mask_path, tuple(alpha.shape[-2:]), (cam.image_height, cam.image_width)))
    cam.object_rgb_premult = premult.to(cam.data_device)
    cam.object_alpha = alpha.to(cam.data_device)
    cam.object_mask_path = mask_path


def composite_over_background(rgb_premult, alpha, background):
    """Premultiplied colour over a constant RGB background: P + (1 - A) * b."""
    return rgb_premult + (1.0 - alpha) * background.view(-1, 1, 1)


def setup_rgb_carving(dataset, opt, train_cameras):
    """Validate the option combination; return the dedicated background generator.

    Returns None when masked RGB training is off (legacy path, unchanged).
    """
    if not getattr(dataset, "rgb_mask_dir", ""):
        return None
    if getattr(opt, "random_background", False):
        raise ValueError(
            "--rgb_mask_dir and --random_background cannot be combined: masked "
            "RGB training needs the render background and the composited target "
            "to be the SAME sample, and --random_background draws its own.")
    missing = [c.image_name for c in train_cameras if getattr(c, "object_alpha", None) is None]
    if missing:
        raise ValueError(
            "{} of {} training cameras have no RGB mask, first: {}".format(
                len(missing), len(train_cameras), missing[:3]))
    # Own generator: drawing from the global RNG would change camera order and
    # densification decisions relative to a run without masks.
    generator = torch.Generator(device="cuda")
    generator.manual_seed(int(opt.rgb_bg_seed))
    print("[rgb-mask] masked RGB training ACTIVE on {} cameras (masks: {}, background seed {})"
          .format(len(train_cameras), dataset.rgb_mask_dir, int(opt.rgb_bg_seed)))
    return generator


def sample_background(generator, like):
    """One random RGB background in [0, 1)^3, used by BOTH render and target."""
    return torch.rand(3, device=like.device, dtype=like.dtype, generator=generator)


def rgb_loss_pair(camera, image, background, carving):
    """(prediction, target) for the RGB loss.

    carving=True : full image vs. the object composited over `background`,
                   the same background the image was rendered with.
    carving=False: legacy 3DGS behaviour, prediction * alpha_mask vs. image.
    """
    if carving:
        target = composite_over_background(
            camera.object_rgb_premult.cuda(), camera.object_alpha.cuda(), background)
        return image, target
    if camera.alpha_mask is not None:
        image = image * camera.alpha_mask.cuda()
    return image, camera.original_image.cuda()


def rgb_eval_target(camera, background, carving):
    """Ground truth for evaluation, over the same background the render used."""
    if carving and getattr(camera, "object_alpha", None) is not None:
        return composite_over_background(
            camera.object_rgb_premult.cuda(), camera.object_alpha.cuda(), background)
    return camera.original_image.cuda()


def object_depth_mask(depth_mask, camera, carving):
    """Restrict depth supervision to the object under masked RGB training.

    Background pixels are driven transparent by the RGB term; depth measured
    there would demand opaque geometry at that depth, and the two terms would
    leave semi-transparent splats over the background.
    """
    if not carving or getattr(camera, "object_alpha", None) is None:
        return depth_mask
    obj = camera.object_alpha.cuda()
    return depth_mask * (obj > 0.5).to(depth_mask.dtype)
