import cv2
import numpy as np
import open3d as o3d
from dataclasses import dataclass, field
from typing import Optional
from sklearn.cluster import DBSCAN

MAX_SCENE_PTS_DISPLAY = 60_000
MAX_DEBUG_STAGE_PTS = 90_000

@dataclass
class BBox3DResult:
    points: np.ndarray
    colors: np.ndarray
    width: float
    height: float
    depth: float
    center: np.ndarray
    obb_corners: np.ndarray
    scene_points: np.ndarray
    scene_colors: np.ndarray
    n_points: int
    debug_stages: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    debug_polygons: dict[str, np.ndarray] = field(default_factory=dict)


# ── helpers ───────────────────────────────────────────────────────────────────

def _to_o3d(pts, cols):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(
        (cols.astype(np.float64) / 255.0).clip(0, 1)
    )
    return pcd


def _from_o3d(pcd):
    pts = np.asarray(pcd.points, dtype=np.float32)
    cols = (np.asarray(pcd.colors) * 255).clip(0, 255).astype(np.uint8)
    return pts, cols


def _subsample(pts, cols, n):
    if len(pts) <= n:
        return pts, cols
    rng = np.random.default_rng(seed=0)
    idx = rng.choice(len(pts), n, replace=False)
    return pts[idx], cols[idx]


def _debug_stage(
    debug: dict[str, tuple[np.ndarray, np.ndarray]],
    name: str,
    pts: np.ndarray | None,
    cols: np.ndarray | None = None,
    max_points: int = MAX_DEBUG_STAGE_PTS,
) -> None:
    if pts is None or len(pts) == 0:
        debug[name] = (
            np.zeros((0, 3), np.float32),
            np.zeros((0, 3), np.uint8),
        )
        return
    pts = np.asarray(pts, dtype=np.float32)
    if cols is None:
        cols = np.full((len(pts), 3), 255, dtype=np.uint8)
    else:
        cols = np.asarray(cols, dtype=np.uint8)
    pts_s, cols_s = _subsample(pts, cols, max_points)
    debug[name] = (pts_s.copy(), cols_s.copy())


def _resize_like_fast3r(mask: np.ndarray, target_hw: tuple[int, int],
                        image_size: int | None = None) -> np.ndarray:
    """Map an original-image mask to Fast3R's resized+center-cropped pointmap."""
    if mask is None:
        return np.zeros(target_hw, dtype=np.uint8)
    if tuple(mask.shape[:2]) == tuple(target_hw):
        return mask.astype(np.uint8)

    H1, W1 = mask.shape[:2]
    target_h, target_w = target_hw
    size = int(image_size or max(target_h, target_w))

    if size == 224:
        long_edge = int(round(size * max(W1 / H1, H1 / W1)))
    else:
        long_edge = size

    scale = long_edge / max(W1, H1)
    W = max(1, int(round(W1 * scale)))
    H = max(1, int(round(H1 * scale)))
    resized = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)

    cx, cy = W // 2, H // 2
    if size == 224:
        half = min(cx, cy)
        left, right = cx - half, cx + half
        top, bottom = cy - half, cy + half
    else:
        halfw = ((2 * cx) // 16) * 8
        halfh = ((2 * cy) // 16) * 8
        if W == H:
            halfh = int(round(3 * halfw / 4))
        left, right = cx - halfw, cx + halfw
        top, bottom = cy - halfh, cy + halfh

    cropped = resized[max(0, top):min(H, bottom), max(0, left):min(W, right)]
    if cropped.shape[:2] != tuple(target_hw):
        cropped = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
    return cropped.astype(np.uint8)


def _plane_quad_from_inliers(
    pts: np.ndarray,
    plane_model,
    margin: float = 0.08,
) -> np.ndarray:
    """Return 4 corners of a rectangle lying on the RANSAC plane."""
    if len(pts) < 4:
        return np.zeros((0, 3), np.float32)

    a, b, c, d = plane_model
    normal = np.array([a, b, c], dtype=np.float64)
    n_norm = np.linalg.norm(normal)
    if n_norm < 1e-9:
        return np.zeros((0, 3), np.float32)
    normal /= n_norm
    d = d / n_norm

    center = pts.astype(np.float64).mean(axis=0)
    center = center - (np.dot(normal, center) + d) * normal
    centered = pts.astype(np.float64) - center
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        axis1 = vh[0]
    except Exception:
        axis1 = np.array([1.0, 0.0, 0.0])

    axis1 = axis1 - np.dot(axis1, normal) * normal
    axis1_norm = np.linalg.norm(axis1)
    if axis1_norm < 1e-9:
        ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis1 = ref - np.dot(ref, normal) * normal
        axis1_norm = np.linalg.norm(axis1)
    axis1 /= axis1_norm
    axis2 = np.cross(normal, axis1)
    axis2 /= np.linalg.norm(axis2)

    p1 = centered @ axis1
    p2 = centered @ axis2
    lo1, hi1 = np.percentile(p1, [1.0, 99.0])
    lo2, hi2 = np.percentile(p2, [1.0, 99.0])
    span1 = hi1 - lo1
    span2 = hi2 - lo2
    lo1 -= span1 * margin
    hi1 += span1 * margin
    lo2 -= span2 * margin
    hi2 += span2 * margin

    return np.array([
        center + lo1 * axis1 + lo2 * axis2,
        center + hi1 * axis1 + lo2 * axis2,
        center + hi1 * axis1 + hi2 * axis2,
        center + lo1 * axis1 + hi2 * axis2,
    ], dtype=np.float32)


# ── step 1: collect raw object cloud ─────────────────────────────────────────

def _collect_object_cloud(pts3d_list, colors_list, masks_list,
                          erode_iter: int = 2,
                          exclude_masks_list=None,
                          exclude_dilate_iter: int = 1,
                          image_size: int | None = None,
                          return_frame_ids: bool = False):
    all_pts, all_cols, all_frame_ids = [], [], []
    kernel = np.ones((3, 3), np.uint8) if erode_iter > 0 else None

    for i, (pts3d, colors_rgb, mask) in enumerate(zip(pts3d_list, colors_list, masks_list)):
        if mask is None:
            continue

        mask_u8 = mask.astype(np.uint8)

        if erode_iter > 0:
            eroded = cv2.erode(mask_u8, kernel, iterations=erode_iter)
            mask_u8 = eroded if eroded.sum() >= 30 else mask_u8

        H, W = pts3d.shape[:2]
        mask_r = _resize_like_fast3r(mask_u8, (H, W), image_size=image_size).astype(bool)
        if exclude_masks_list is not None and i < len(exclude_masks_list):
            exclude_r = _mask_to_shape(
                exclude_masks_list[i], (H, W), dilate_iter=exclude_dilate_iter,
                image_size=image_size)
            mask_r &= ~exclude_r
        if not mask_r.any():
            continue

        cols_r  = cv2.resize(colors_rgb, (W, H), interpolation=cv2.INTER_LINEAR)
        pts_obj = pts3d[mask_r]
        col_obj = cols_r[mask_r]
        valid = np.isfinite(pts_obj).all(axis=1)
        if valid.any():
            all_pts.append(pts_obj[valid])
            all_cols.append(col_obj[valid])
            if return_frame_ids:
                all_frame_ids.append(
                    np.full(valid.sum(), i, dtype=np.int32)
                )

    if not all_pts:
        empty_pts = np.zeros((0,3), np.float32)
        empty_cols = np.zeros((0,3), np.uint8)
        if return_frame_ids:
            return empty_pts, empty_cols, np.zeros((0,), np.int32)
        return empty_pts, empty_cols
    pts = np.concatenate(all_pts)
    cols = np.concatenate(all_cols)
    if return_frame_ids:
        return pts, cols, np.concatenate(all_frame_ids)
    return pts, cols


def _filter_masks_by_area(
    masks_list,
    object_masks_list=None,
    min_ratio: float = 0.25,
    max_ratio: float = 1.8,
    label: str = "reference",
) -> list:
    if masks_list is None:
        return []
    raw_areas = [
        int(np.count_nonzero(m)) if m is not None else 0
        for m in masks_list
    ]
    areas = np.array([a for a in raw_areas if a > 0], dtype=np.float32)
    if len(areas) < 3:
        print(f"[MaskFilter:{label}] not enough non-empty masks for area filtering: "
              f"areas={raw_areas}")
        return list(masks_list)
    med = float(np.median(areas))
    if med <= 0:
        return list(masks_list)

    print(f"[MaskFilter:{label}] median area={med:.0f} px; raw areas={raw_areas}")
    out = []
    kept, rejected = [], []
    for i, mask in enumerate(masks_list):
        area = raw_areas[i]
        reason = None
        if area == 0:
            reason = "empty"
        elif area < med * min_ratio:
            reason = f"area<{min_ratio:.2f}x median"
        elif area > med * max_ratio:
            reason = f"area>{max_ratio:.2f}x median"

        if reason is not None:
            out.append(None)
            rejected.append((i, area, reason))
        else:
            out.append(mask)
            kept.append((i, area))
    print(f"[MaskFilter:{label}] kept areas="
          f"{[(i, a) for i, a in kept]}")
    print(f"[MaskFilter:{label}] rejected="
          f"{[(i, a, r) for i, a, r in rejected]}")
    return out


def _mask_to_shape(mask, shape_hw: tuple[int, int], dilate_iter: int = 0,
                   image_size: int | None = None) -> np.ndarray:
    if mask is None:
        return np.zeros(shape_hw, dtype=bool)
    mask_u8 = _resize_like_fast3r(mask.astype(np.uint8), shape_hw, image_size=image_size)
    if dilate_iter > 0 and mask_u8.any():
        kernel = np.ones((3, 3), np.uint8)
        mask_u8 = cv2.dilate(mask_u8, kernel, iterations=dilate_iter)
    return mask_u8.astype(bool)


def _collect_background_cloud(
    pts3d_list,
    colors_list,
    object_masks_list,
    reference_masks_list=None,
    target_total: int = 200_000,
    dilate_iter: int = 2,
    image_size: int | None = None,
):
    """Collect class-3 points: neither object nor valid reference masks."""
    ref_masks = reference_masks_list or []
    per_frame = max(500, target_total // max(len(pts3d_list), 1))
    rng = np.random.default_rng(seed=1)
    all_pts, all_cols = [], []

    for i, (pts3d, colors_rgb) in enumerate(zip(pts3d_list, colors_list)):
        H, W = pts3d.shape[:2]
        obj_mask = object_masks_list[i] if i < len(object_masks_list) else None
        ref_mask = ref_masks[i] if i < len(ref_masks) else None
        blocked = (
            _mask_to_shape(obj_mask, (H, W), dilate_iter=dilate_iter, image_size=image_size)
            | _mask_to_shape(ref_mask, (H, W), dilate_iter=dilate_iter, image_size=image_size)
        )
        keep = ~blocked
        if not keep.any():
            continue

        cols_r = cv2.resize(colors_rgb, (W, H), interpolation=cv2.INTER_LINEAR)
        pts_flat = pts3d[keep]
        cols_flat = cols_r[keep]
        valid = np.isfinite(pts_flat).all(axis=1)
        pts_v = pts_flat[valid]
        cols_v = cols_flat[valid]
        if len(pts_v) > per_frame:
            idx = rng.choice(len(pts_v), per_frame, replace=False)
            pts_v = pts_v[idx]
            cols_v = cols_v[idx]
        if len(pts_v):
            all_pts.append(pts_v)
            all_cols.append(cols_v)

    if not all_pts:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    return np.concatenate(all_pts).astype(np.float32), np.concatenate(all_cols).astype(np.uint8)


def _focus_background_near_object(
    bg_pts: np.ndarray,
    bg_cols: np.ndarray,
    raw_obj_pts: np.ndarray,
    seed_mean: np.ndarray | None,
    radius_factor: float = 3.0,
):
    if len(bg_pts) == 0 or seed_mean is None or len(raw_obj_pts) == 0:
        return bg_pts, bg_cols
    obj_scale = float(np.ptp(raw_obj_pts, axis=0).max())
    if obj_scale < 1e-6:
        return bg_pts, bg_cols
    d = np.linalg.norm(bg_pts - seed_mean, axis=1)
    keep = d <= obj_scale * radius_factor
    return (bg_pts[keep], bg_cols[keep]) if keep.sum() >= 100 else (bg_pts, bg_cols)


# ── step 2: seed points from mask centroids ───────────────────────────────────

def _get_seed_points(pts3d_list, masks_list, image_size: int | None = None):
    seeds = []
    for pts3d, mask in zip(pts3d_list, masks_list):
        if mask is None:
            continue
        H, W = pts3d.shape[:2]
        mask_pm = _resize_like_fast3r(mask, (H, W), image_size=image_size)
        ys, xs = np.where(mask_pm > 0)
        if len(ys) == 0:
            continue
        cy, cx = int(np.mean(ys)), int(np.mean(xs))
        py, px = cy, cx
        py, px = np.clip(py, 0, H-1), np.clip(px, 0, W-1)
        pt = pts3d[py, px]
        if np.isfinite(pt).all():
            seeds.append(pt)
        else:
            # Search a small neighbourhood for a finite point
            for dy, dx in [(-3,0),(3,0),(0,-3),(0,3),(-3,-3),(3,3)]:
                p2 = pts3d[np.clip(py+dy,0,H-1), np.clip(px+dx,0,W-1)]
                if np.isfinite(p2).all():
                    seeds.append(p2)
                    break
    return np.array(seeds, dtype=np.float32) if seeds else None


# ── step 3+4: downsample + DBSCAN, pick cluster by seed ───────────────────────

def _find_object_cluster(pts_all, cols_all, seed_mean, target_pts=15_000):
    """
    Voxel-downsample to ~target_pts, DBSCAN, pick closest cluster to seed.
    Returns mask (bool) over pts_all indicating cluster membership.
    """
    scale = float(np.ptp(pts_all, axis=0).max())
    if scale < 1e-6:
        return np.ones(len(pts_all), bool)

    voxel = scale / (target_pts ** (1/3))
    pcd = _to_o3d(pts_all, cols_all)
    pcd_down = pcd.voxel_down_sample(voxel)
    pts_down = np.asarray(pcd_down.points, dtype=np.float32)

    if len(pts_down) < 10:
        return np.ones(len(pts_all), bool)

    eps = scale * 0.05
    labels = DBSCAN(eps=eps, min_samples=5, n_jobs=-1).fit_predict(pts_down)

    if labels.max() < 0:
        return np.ones(len(pts_all), bool)

    unique = np.unique(labels[labels >= 0])
    best_lbl = unique[0]
    if seed_mean is not None:
        best_dist = np.inf
        for lbl in unique:
            centroid = pts_down[labels == lbl].mean(axis=0)
            d = np.linalg.norm(centroid - seed_mean)
            if d < best_dist:
                best_dist, best_lbl = d, lbl

    cluster_pts = pts_down[labels == best_lbl]
    cluster_cols = np.zeros((len(cluster_pts), 3), np.uint8)
    pcd_cluster = _to_o3d(cluster_pts, cluster_cols)
    obb_coarse = pcd_cluster.get_oriented_bounding_box()

    obb_coarse.extent = np.asarray(obb_coarse.extent) * 1.15

    R      = np.asarray(obb_coarse.R)
    center = np.asarray(obb_coarse.center)
    extent = np.asarray(obb_coarse.extent)
    pts_local = (pts_all - center) @ R
    inside = np.all(np.abs(pts_local) <= extent / 2.0, axis=1)

    return inside if inside.sum() >= 10 else np.ones(len(pts_all), bool)


# ── step 5: compute final OBB with reliable corner order ─────────────────────

def _compute_obb_corners(obb):
    c  = np.asarray(obb.center)
    R  = np.asarray(obb.R)
    e  = np.asarray(obb.extent) / 2.0
    ax = R[:,0]*e[0]; ay = R[:,1]*e[1]; az = R[:,2]*e[2]
    return np.array([
        c-ax-ay-az, c+ax-ay-az, c-ax+ay-az, c+ax+ay-az,
        c-ax-ay+az, c+ax-ay+az, c-ax+ay+az, c+ax+ay+az,
    ], dtype=np.float32)


# ── scene cloud for background display ────────────────────────────────────────

def _collect_scene_cloud_streamed(load_frame_fn, n_frames: int,
                                  target_total: int = MAX_SCENE_PTS_DISPLAY):
    per_frame = max(200, target_total // max(n_frames, 1))
    rng = np.random.default_rng(seed=0)
    pts_chunks, col_chunks = [], []
    for i in range(n_frames):
        pts3d, colors_rgb = load_frame_fn(i)
        H, W = pts3d.shape[:2]
        cols_r   = cv2.resize(colors_rgb, (W, H), interpolation=cv2.INTER_LINEAR)
        pts_flat  = pts3d.reshape(-1, 3)
        cols_flat = cols_r.reshape(-1, 3)
        valid = np.isfinite(pts_flat).all(axis=1)
        pts_v, cols_v = pts_flat[valid], cols_flat[valid]
        if len(pts_v) > per_frame:
            idx = rng.choice(len(pts_v), per_frame, replace=False)
            pts_v, cols_v = pts_v[idx], cols_v[idx]
        pts_chunks.append(pts_v); col_chunks.append(cols_v)
        del pts3d, colors_rgb, cols_r, pts_flat, cols_flat, pts_v, cols_v, valid
    if not pts_chunks:
        return np.zeros((0,3), np.float32), np.zeros((0,3), np.uint8)
    return np.concatenate(pts_chunks), np.concatenate(col_chunks)


def _collect_scene_cloud(pts3d_list, colors_list):
    all_pts, all_cols = [], []
    for pts3d, colors_rgb in zip(pts3d_list, colors_list):
        H, W = pts3d.shape[:2]
        cols_r   = cv2.resize(colors_rgb, (W, H), interpolation=cv2.INTER_LINEAR)
        pts_flat = pts3d.reshape(-1, 3)
        cols_flat = cols_r.reshape(-1, 3)
        valid = np.isfinite(pts_flat).all(axis=1)
        all_pts.append(pts_flat[valid])
        all_cols.append(cols_flat[valid])
    if not all_pts:
        return np.zeros((0,3),np.float32), np.zeros((0,3),np.uint8)
    pts  = np.concatenate(all_pts)
    cols = np.concatenate(all_cols)
    return _subsample(pts, cols, MAX_SCENE_PTS_DISPLAY)


# ── PLY export ────────────────────────────────────────────────────────────────

def generate_ply_bytes(pts, cols):
    n = len(pts)
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode()
    data = np.empty(n, dtype=[("xyz", np.float32, 3), ("rgb", np.uint8, 3)])
    data["xyz"] = pts.astype(np.float32)
    data["rgb"] = cols.astype(np.uint8)
    return header + data.tobytes()


# ── public entry point ────────────────────────────────────────────────────────

def _remove_table_plane(
    pts: np.ndarray,
    cols: np.ndarray,
    seed_mean: np.ndarray | None,
    dist_threshold: float = 0.008,
    min_plane_ratio: float = 0.15,
    return_removed: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None] | tuple[
    np.ndarray, np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray
]:
    empty_pts = np.zeros((0, 3), np.float32)
    empty_cols = np.zeros((0, 3), np.uint8)
    empty_quad = np.zeros((0, 3), np.float32)

    def _ret(p, c, normal, removed_p=empty_pts, removed_c=empty_cols, quad=empty_quad):
        if return_removed:
            return p, c, normal, removed_p, removed_c, quad
        return p, c, normal

    if len(pts) < 20:
        return _ret(pts, cols, None)

    pcd = _to_o3d(pts, cols)
    try:
        plane_model, inliers = pcd.segment_plane(
            distance_threshold=dist_threshold,
            ransac_n=3,
            num_iterations=500,
        )
    except Exception:
        return _ret(pts, cols, None)

    plane_ratio = len(inliers) / len(pts)
    if plane_ratio < min_plane_ratio:
        return _ret(pts, cols, None)

    a, b, c, d = plane_model
    removed_pts, removed_cols = _from_o3d(pcd.select_by_index(inliers))
    plane_quad = _plane_quad_from_inliers(removed_pts, plane_model)

    if seed_mean is not None:
        seed_dist = abs(a * seed_mean[0] + b * seed_mean[1] + c * seed_mean[2] + d)
        if seed_dist < dist_threshold * 4:
            return _ret(pts, cols, None, removed_pts, removed_cols, plane_quad)

    pcd_obj = pcd.select_by_index(inliers, invert=True)
    if len(pcd_obj.points) < 4:
        return _ret(pts, cols, None)

    normal = np.array([a, b, c], dtype=np.float32)
    normal /= np.linalg.norm(normal)
    if seed_mean is not None:
        if (a * seed_mean[0] + b * seed_mean[1] + c * seed_mean[2] + d) < 0:
            normal = -normal

    pts_out, cols_out = _from_o3d(pcd_obj)
    return _ret(pts_out, cols_out, normal, removed_pts, removed_cols, plane_quad)


def _find_support_plane_from_background(
    pts: np.ndarray,
    cols: np.ndarray,
    seed_mean: np.ndarray | None,
    dist_threshold: float | None = None,
    min_plane_ratio: float = 0.08,
):
    if len(pts) < 50:
        return None

    scale = float(np.ptp(pts, axis=0).max())
    if scale < 1e-6:
        return None
    if dist_threshold is None:
        dist_threshold = max(0.004, scale * 0.01)

    pcd = _to_o3d(pts, cols)
    try:
        plane_model, inliers = pcd.segment_plane(
            distance_threshold=dist_threshold,
            ransac_n=3,
            num_iterations=800,
        )
    except Exception:
        return None

    if len(inliers) < max(50, int(min_plane_ratio * len(pts))):
        return None

    a, b, c, d = plane_model
    normal = np.array([a, b, c], dtype=np.float32)
    n_norm = np.linalg.norm(normal)
    if n_norm < 1e-9:
        return None
    normal /= n_norm
    plane_model = np.array([a / n_norm, b / n_norm, c / n_norm, d / n_norm], dtype=np.float32)

    if seed_mean is not None:
        if np.dot(normal, seed_mean) + plane_model[3] < 0:
            normal = -normal
            plane_model = -plane_model

    pcd_plane = pcd.select_by_index(inliers)
    plane_pts, plane_cols = _from_o3d(pcd_plane)
    plane_quad = _plane_quad_from_inliers(plane_pts, plane_model)
    return {
        "normal": normal,
        "plane_model": plane_model,
        "plane_pts": plane_pts,
        "plane_cols": plane_cols,
        "plane_quad": plane_quad,
        "dist_threshold": float(dist_threshold),
    }


def _remove_points_near_plane(
    pts: np.ndarray,
    cols: np.ndarray,
    plane_model: np.ndarray,
    dist_threshold: float,
    max_removed_ratio: float = 0.10,
    min_keep_ratio: float = 0.75,
):
    if len(pts) == 0:
        return pts, cols, pts, cols
    a, b, c, d = plane_model
    dist = np.abs(pts @ np.array([a, b, c], dtype=np.float32) + d)
    table_like = dist <= dist_threshold
    removed = int(table_like.sum())
    removed_ratio = removed / max(len(pts), 1)
    keep_count = len(pts) - removed

    if (removed >= len(pts) - 4 or
            removed_ratio > max_removed_ratio or
            keep_count < int(min_keep_ratio * len(pts))):
        print(
            "[PlaneRemoval] skipped: support plane would remove "
            f"{removed:,}/{len(pts):,} object pts ({removed_ratio:.1%}), "
            f"thr={dist_threshold:.5f}"
        )
        return pts, cols, np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    print(
        "[PlaneRemoval] removed "
        f"{removed:,}/{len(pts):,} object pts ({removed_ratio:.1%}), "
        f"thr={dist_threshold:.5f}"
    )
    return pts[~table_like], cols[~table_like], pts[table_like], cols[table_like]


# ── gravity-aligned OBB ───────────────────────────────────────────────────────

def _find_vertical_plane_axis(
    pts: np.ndarray,
    up: np.ndarray,
    min_inlier_ratio: float = 0.08,
) -> np.ndarray | None:
    if len(pts) < 30:
        return None
    scale = float(np.ptp(pts, axis=0).max())
    if scale < 1e-6:
        return None
    dist_threshold = max(0.004, scale * 0.02)

    pcd = _to_o3d(pts, np.zeros((len(pts), 3), np.uint8))
    try:
        plane_model, inliers = pcd.segment_plane(
            distance_threshold=dist_threshold,
            ransac_n=3,
            num_iterations=500,
        )
    except Exception:
        return None
    if len(inliers) < max(20, int(min_inlier_ratio * len(pts))):
        return None
    a, b, c, _ = plane_model
    n = np.array([a, b, c], dtype=np.float64)
    n /= np.linalg.norm(n)
    up_f = up.astype(np.float64) / np.linalg.norm(up)
    if abs(np.dot(n, up_f)) > 0.35:
        return None
    h = n - np.dot(n, up_f) * up_f
    h_len = np.linalg.norm(h)
    if h_len < 0.5:
        return None
    return h / h_len


def _gravity_aligned_obb(
    pts: np.ndarray,
    up: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    up = (up / np.linalg.norm(up)).astype(np.float64)

    pts64 = pts.astype(np.float64)

    # Робастная оценка границ: P_LO-й и P_HI-й процентили вместо min/max.
    # Одна точка-выброс, не отсечённая фильтрами, иначе раздувает OBB
    # на 5–10 см в условиях реальной съёмки.
    # P_LO, P_HI = 0.0, 100.0
    P_LO, P_HI = 0.5, 99.5
    # P_LO, P_HI = 1.0, 99.0
    # P_LO, P_HI = 5.0, 95.0
    # P_LO, P_HI = 10.0, 90.0

    def _robust_bounds(proj: np.ndarray) -> tuple[float, float]:
        lo, hi = np.percentile(proj, [P_LO, P_HI])
        return float(lo), float(hi)

    axis1 = _find_vertical_plane_axis(pts, up)
    if axis1 is not None:
        r1 = axis1.astype(np.float64)
        r2 = np.cross(up, r1);  r2 /= np.linalg.norm(r2)
        p1_lo, p1_hi = _robust_bounds(pts64 @ r1)
        p2_lo, p2_hi = _robust_bounds(pts64 @ r2)
        z_min, z_max = _robust_bounds(pts64 @ up)
        rw = p1_hi - p1_lo
        rh = p2_hi - p2_lo
        center = ((p1_hi + p1_lo) / 2 * r1
                  + (p2_hi + p2_lo) / 2 * r2
                  + (z_min + z_max) / 2 * up)
    else:
        ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = ref - np.dot(ref, up) * up;  e1 /= np.linalg.norm(e1)
        e2 = np.cross(up, e1);            e2 /= np.linalg.norm(e2)
        pts_2d = np.column_stack([pts64 @ e1, pts64 @ e2]).astype(np.float32)
        hull = cv2.convexHull(pts_2d)
        rect = cv2.minAreaRect(hull)
        (cx_2d, cy_2d), (rw, rh), angle_deg = rect
        ca = np.cos(np.deg2rad(angle_deg))
        sa = np.sin(np.deg2rad(angle_deg))
        r1 = ca * e1 + sa * e2
        r2 = -sa * e1 + ca * e2
        z_min, z_max = _robust_bounds(pts64 @ up)
        center = cx_2d * e1 + cy_2d * e2 + (z_min + z_max) / 2 * up

    R      = np.column_stack([r1, r2, up])
    extent = np.array([rw, rh, z_max - z_min])

    eh = extent / 2.0
    ax = R[:, 0] * eh[0];  ay = R[:, 1] * eh[1];  az = R[:, 2] * eh[2]
    corners = np.array([
        center - ax - ay - az, center + ax - ay - az,
        center - ax + ay - az, center + ax + ay - az,
        center - ax - ay + az, center + ax - ay + az,
        center - ax + ay + az, center + ax + ay + az,
    ], dtype=np.float32)

    return center.astype(np.float32), R, extent, corners


def _axis_percentile_filter(
    pts: np.ndarray,
    cols: np.ndarray,
    up_normal: np.ndarray | None,
    side_percentile: float = 95.0,
):
    if len(pts) < 8:
        return pts, cols, np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)

    try:
        if up_normal is not None:
            _center, R, _extent, _corners = _gravity_aligned_obb(pts, up_normal)
        else:
            pcd = _to_o3d(pts, cols)
            R = np.asarray(pcd.get_oriented_bounding_box().R, dtype=np.float64)
    except Exception:
        return pts, cols, np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)

    pts64 = pts.astype(np.float64)
    proj = pts64 @ R
    center_proj = np.median(proj, axis=0)
    signed = proj - center_proj

    keep = np.ones(len(pts), dtype=bool)
    limits = []
    for axis in range(3):
        s = signed[:, axis]
        neg = -s[s < 0]
        pos = s[s >= 0]
        left = float(np.percentile(neg, side_percentile)) if len(neg) else 0.0
        right = float(np.percentile(pos, side_percentile)) if len(pos) else 0.0
        limits.append((left, right))
        keep &= (s >= -left) & (s <= right)

    if keep.sum() < 4:
        return pts, cols, np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)

    print(
        "[AxisFilter] "
        f"p={side_percentile:.0f} per side, kept={int(keep.sum()):,}/{len(pts):,}, "
        f"limits={[(round(l, 5), round(r, 5)) for l, r in limits]}"
    )
    return pts[keep], cols[keep], pts[~keep], cols[~keep]


def run_full_pipeline(
    pts3d_list: list[np.ndarray],
    colors_list: list[np.ndarray],
    masks_list: list,
    reference_masks_list: list | None = None,
    compute_scene: bool = True,
    debug: bool = False,
    image_size: int | None = None,
) -> BBox3DResult:
    import gc as _gc
    debug_stages: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    debug_polygons: dict[str, np.ndarray] = {}

    if debug:
        scene_dbg, scene_cols_dbg = _collect_scene_cloud_streamed(
            lambda i: (pts3d_list[i], colors_list[i]),
            n_frames=len(pts3d_list),
            target_total=MAX_DEBUG_STAGE_PTS,
        )
        _debug_stage(
            debug_stages,
            "00 reconstruction scene",
            scene_dbg,
            scene_cols_dbg,
        )

    raw_pts, raw_cols = _collect_object_cloud(
        pts3d_list, colors_list, masks_list, image_size=image_size)
    if len(raw_pts) == 0:
        raise ValueError("No object points found — check segmentation.")
    if debug:
        _debug_stage(debug_stages, "01 raw object cloud (_collect_object_cloud)", raw_pts, raw_cols)

    seeds = _get_seed_points(pts3d_list, masks_list, image_size=image_size)
    seed_mean = seeds.mean(axis=0) if seeds is not None else None
    if debug:
        seed_cols = (
            np.tile(np.array([[255, 230, 0]], dtype=np.uint8), (len(seeds), 1))
            if seeds is not None else None
        )
        _debug_stage(debug_stages, "02 seeds (mask centroids)", seeds, seed_cols, max_points=10_000)

    bg_pts, bg_cols = _collect_background_cloud(
        pts3d_list, colors_list, masks_list, reference_masks_list,
        image_size=image_size)
    bg_pts, bg_cols = _focus_background_near_object(bg_pts, bg_cols, raw_pts, seed_mean)
    support_plane = _find_support_plane_from_background(bg_pts, bg_cols, seed_mean)
    if debug:
        _debug_stage(debug_stages, "02b class-3 background candidates", bg_pts, bg_cols)
        if support_plane is not None:
            plane_highlight = np.tile(
                np.array([[255, 140, 0]], dtype=np.uint8),
                (len(support_plane["plane_pts"]), 1),
            )
            _debug_stage(
                debug_stages,
                "04 table/floor points from class-3 RANSAC",
                support_plane["plane_pts"],
                plane_highlight,
            )
            debug_polygons["04 RANSAC table/floor plane quad"] = support_plane["plane_quad"]

    inside_mask = _find_object_cluster(raw_pts, raw_cols, seed_mean)
    obj_pts  = raw_pts[inside_mask]
    obj_cols = raw_cols[inside_mask]
    if debug:
        _debug_stage(debug_stages, "03 inside_mask / coarse cluster", obj_pts, obj_cols)
        outside_cols = np.full((len(raw_pts) - int(inside_mask.sum()), 3), [120, 120, 120], dtype=np.uint8)
        _debug_stage(
            debug_stages,
            "03b rejected by coarse cluster",
            raw_pts[~inside_mask],
            outside_cols,
        )
    del raw_pts, raw_cols, inside_mask
    _gc.collect()

    if len(obj_pts) < 4:
        raise ValueError("Too few points after coarse filtering.")

    if support_plane is not None:
        remove_thr = max(float(support_plane["dist_threshold"]) * 1.5, 0.006)
        obj_pts, obj_cols, obj_table_pts, obj_table_cols = _remove_points_near_plane(
            obj_pts, obj_cols, support_plane["plane_model"], remove_thr)
        up_normal = support_plane["normal"]
        if debug:
            obj_table_cols_dbg = np.tile(
                np.array([[255, 80, 80]], dtype=np.uint8),
                (len(obj_table_pts), 1),
            )
            _debug_stage(
                debug_stages,
                "04b object points removed by class-3 plane",
                obj_table_pts,
                obj_table_cols_dbg,
            )
            _debug_stage(debug_stages, "05 after table plane removal", obj_pts, obj_cols)
    elif debug:
        obj_pts, obj_cols, up_normal, table_pts, table_cols, table_quad = _remove_table_plane(
            obj_pts, obj_cols, seed_mean, return_removed=True)
        table_highlight = (
            np.tile(np.array([[255, 140, 0]], dtype=np.uint8), (len(table_pts), 1))
            if table_pts is not None else table_cols
        )
        _debug_stage(debug_stages, "04 fallback table/floor points from object RANSAC", table_pts, table_highlight)
        _debug_stage(debug_stages, "05 after table plane removal", obj_pts, obj_cols)
        debug_polygons["04 fallback object-RANSAC plane quad"] = table_quad
    else:
        obj_pts, obj_cols, up_normal = _remove_table_plane(obj_pts, obj_cols, seed_mean)

    if len(obj_pts) < 4:
        raise ValueError("Too few points after plane removal. Try more images/frames.")

    pcd_tmp = _to_o3d(obj_pts, obj_cols)
    for nb, ratio in [
        (30, 2.0),
        (20, 1.0),
        (20, 0.5),
        # (50, 2.0)
        # (20, 3.0)
    ]:
        pcd_next, _ = pcd_tmp.remove_statistical_outlier(
            nb_neighbors=nb, std_ratio=ratio)
        if len(pcd_next.points) < 4:
            break
        pcd_tmp = pcd_next
    
    if len(pcd_tmp.points) >= 4:
        obj_pts, obj_cols = _from_o3d(pcd_tmp)
    if debug:
        _debug_stage(debug_stages, "06 after statistical outlier removal", obj_pts, obj_cols)
    

    obj_pts, obj_cols, axis_rejected_pts, axis_rejected_cols = _axis_percentile_filter(
        obj_pts, obj_cols, up_normal,
        side_percentile=99.5
        # side_percentile=99.0
        # side_percentile=100.0
    )
    if debug:
        rejected_cols = (
            np.full((len(axis_rejected_pts), 3), [255, 80, 80], dtype=np.uint8)
            if len(axis_rejected_pts) else axis_rejected_cols
        )
        _debug_stage(
            debug_stages,
            "07 axis-percentile rejected points (p95 each side)",
            axis_rejected_pts,
            rejected_cols,
        )
    if debug:
        _debug_stage(debug_stages, "08 final object cloud", obj_pts, obj_cols)

    if up_normal is not None:
        center, _R, extent_arr, corners = _gravity_aligned_obb(obj_pts, up_normal)
        extents = np.sort(extent_arr)[::-1]
    else:
        pcd = _to_o3d(obj_pts, obj_cols)
        obb = pcd.get_oriented_bounding_box()
        extents = np.sort(np.asarray(obb.extent))[::-1]
        corners = _compute_obb_corners(obb)
        center  = np.asarray(obb.center, dtype=np.float32)

    if compute_scene:
        scene_pts, scene_cols = _collect_scene_cloud(pts3d_list, colors_list)
    else:
        scene_pts = np.zeros((0, 3), np.float32)
        scene_cols = np.zeros((0, 3), np.uint8)

    return BBox3DResult(
        points=obj_pts,
        colors=obj_cols,
        width=float(extents[0]),
        height=float(extents[1]),
        depth=float(extents[2]),
        center=center,
        obb_corners=corners,
        scene_points=scene_pts,
        scene_colors=scene_cols,
        n_points=len(obj_pts),
        debug_stages=debug_stages,
        debug_polygons=debug_polygons,
    )
