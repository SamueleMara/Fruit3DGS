#
# Initial per-Gaussian semantic value from the binary masks, using the SfM
# observations of every COLMAP point.
#
"""Semantic-field initialisation of the SfM seed Gaussians.

Every COLMAP 3D point carries its track: the images that observed it and the
2D keypoint it was triangulated from in each. A point is labelled with the
BINARY semantic mask (one per image; instance masks are not used) of those
images at those pixels -- no reprojection and no occlusion guess, since a
track entry is a real observation of that point.

For point i with n_i observations in TRAINING images that have a mask, of
which k_i fall on mask == 255:

    s_i = inside_value   if n_i > 0 and k_i / n_i >= vote_threshold
          outside_value  if n_i > 0 and k_i / n_i <  vote_threshold
          unknown_value  if n_i == 0  (never seen in a masked training image)

Only the in-mask points are certain, so by default they get 1 and every other
point keeps the standard 0.5 (outside_value = unknown_value = 0.5).

Test images are excluded so the held-out masks cannot leak into the model.
"""

import os

import numpy as np

from utils.read_write_model import read_model
from utils.rgb_masking import find_mask_path, read_binary_mask

SEMANTIC_INIT_MODES = ("sfm_mask", "constant")
# Value used by GaussianModel before this existed (and for "constant").
NEUTRAL_SEMANTIC = 0.5


def _stem(name):
    return os.path.splitext(os.path.basename(name))[0]


def sfm_mask_votes(points3D, images, cameras, mask_dir, train_image_names):
    """Count, per COLMAP point, its masked-training observations on the object.

    Args:
        points3D: dict point_id -> Point3D (read_write_model), with image_ids
            and point2D_idxs (the track).
        images: dict image_id -> Image, with name, camera_id and xys [M, 2]
            (COLMAP pixel coordinates, origin at the top-left image corner).
        cameras: dict camera_id -> Camera, with width / height of the frame
            the keypoints were detected in.
        mask_dir: directory of binary masks named like the images.
        train_image_names: names (with or without extension) of the training
            images; observations in other images are ignored.

    Returns:
        (point_ids [P] int64, inside [P] int32, total [P] int32, stats dict)
    """
    train_stems = set(_stem(n) for n in train_image_names)
    # Per image: is each of its keypoints on the mask? (None = no mask / not train)
    keypoint_inside = {}
    used_images = 0
    for image_id, image in images.items():
        if _stem(image.name) not in train_stems:
            continue
        mask_path = find_mask_path(mask_dir, image.name)
        if mask_path is None:
            continue
        mask = read_binary_mask(mask_path) == 255
        cam = cameras[image.camera_id]
        mh, mw = mask.shape
        # Masks may be stored at a different resolution than the SfM frames:
        # scale keypoints from camera pixels to mask pixels, then take the
        # pixel that contains the point (floor; COLMAP's origin is the corner).
        xy = np.asarray(image.xys, dtype=np.float64).reshape(-1, 2)
        px = np.floor(xy[:, 0] * (mw / float(cam.width))).astype(np.int64)
        py = np.floor(xy[:, 1] * (mh / float(cam.height))).astype(np.int64)
        in_frame = (px >= 0) & (px < mw) & (py >= 0) & (py < mh)
        inside = np.zeros(xy.shape[0], dtype=bool)
        inside[in_frame] = mask[py[in_frame], px[in_frame]]
        keypoint_inside[image_id] = (inside, in_frame)
        used_images += 1
    if used_images == 0:
        raise RuntimeError(
            "No training image has a mask in {}: cannot initialise semantics from masks".format(mask_dir))

    point_ids = np.fromiter(points3D.keys(), dtype=np.int64, count=len(points3D))
    inside_count = np.zeros(len(point_ids), dtype=np.int32)
    total_count = np.zeros(len(point_ids), dtype=np.int32)
    for row, pid in enumerate(point_ids):
        pt = points3D[pid]
        for image_id, kp_idx in zip(pt.image_ids, pt.point2D_idxs):
            entry = keypoint_inside.get(int(image_id))
            if entry is None or not entry[1][kp_idx]:
                continue
            total_count[row] += 1
            inside_count[row] += int(entry[0][kp_idx])
    return point_ids, inside_count, total_count, {"masked_train_images": used_images}


def semantic_values_from_votes(inside_count, total_count, vote_threshold=0.5,
                               inside_value=1.0, outside_value=NEUTRAL_SEMANTIC, unknown_value=NEUTRAL_SEMANTIC):
    """Map vote counts to per-point semantic values (see module docstring)."""
    if not 0.0 < vote_threshold <= 1.0:
        raise ValueError("vote_threshold must be in (0, 1], got {}".format(vote_threshold))
    values = np.full(inside_count.shape, unknown_value, dtype=np.float32)
    seen = total_count > 0
    frac = np.zeros(inside_count.shape, dtype=np.float64)
    frac[seen] = inside_count[seen] / total_count[seen].astype(np.float64)
    values[seen & (frac >= vote_threshold)] = inside_value
    values[seen & (frac < vote_threshold)] = outside_value
    return values


def match_cloud_to_sfm(cloud_xyz, sfm_xyz, tol=1e-3):
    """Row of `sfm_xyz` for every point of `cloud_xyz` (nearest neighbour).

    The training cloud is points3D.ply, written from the COLMAP points in
    float32; matching by position (not file order) keeps the labels attached
    to the right points whatever order the PLY was written in.

    Raises:
        ValueError if any cloud point has no SfM point within `tol` (relative
        to the scene extent) -- the cloud then is not this SfM model.
    """
    from scipy.spatial import cKDTree
    extent = float(np.ptp(sfm_xyz, axis=0).max()) if len(sfm_xyz) else 1.0
    dist, idx = cKDTree(sfm_xyz).query(cloud_xyz, k=1)
    bad = dist > tol * max(extent, 1e-12)
    if np.any(bad):
        raise ValueError(
            "{} of {} initial points have no COLMAP point within {:.2e} (max distance {:.3e}): "
            "the point cloud does not come from this sparse model".format(
                int(bad.sum()), len(cloud_xyz), tol * extent, float(dist.max())))
    return idx


def init_semantics_from_sfm_masks(source_path, cloud_xyz, mask_dir, train_image_names,
                                  vote_threshold=0.5, outside_value=NEUTRAL_SEMANTIC, log=print):
    """Per-point initial semantic values for the seed cloud of a COLMAP scene.

    Args:
        source_path: dataset root containing sparse/0 (.bin or .txt model).
        cloud_xyz: [N, 3] positions of the initial point cloud (BasicPointCloud.points).
        mask_dir: binary mask directory (same as --mask_dir).
        train_image_names: training image names.
        vote_threshold: fraction of masked observations that must be on the
            object for the point to be labelled 1.
        outside_value: value of points observed but not on the object
            (default: the standard 0.5, i.e. only in-mask points are changed).
        log: print-like logger.

    Returns:
        np.float32 [N] initial semantic values.
    """
    sparse_dir = os.path.join(source_path, "sparse", "0")
    model = read_model(sparse_dir)
    if model is None:
        raise FileNotFoundError("No COLMAP model (cameras/images/points3D) in {}".format(sparse_dir))
    cameras, images, points3D = model
    point_ids, inside, total, stats = sfm_mask_votes(points3D, images, cameras, mask_dir, train_image_names)
    sfm_xyz = np.stack([np.asarray(points3D[int(pid)].xyz, dtype=np.float64) for pid in point_ids])
    rows = match_cloud_to_sfm(np.asarray(cloud_xyz, dtype=np.float64), sfm_xyz)
    inside, total = inside[rows], total[rows]
    values = semantic_values_from_votes(inside, total, vote_threshold, 1.0, outside_value, NEUTRAL_SEMANTIC)
    seen = total > 0
    on = seen & (inside >= vote_threshold * total)
    log("[semantic-init] {} points, {} masked training images: {} on object (=1), "
        "{} off object (={}), {} never seen in a masked training image (={})".format(
            len(values), stats["masked_train_images"], int(on.sum()), int((seen & ~on).sum()),
            outside_value, int((~seen).sum()), NEUTRAL_SEMANTIC))
    return values
