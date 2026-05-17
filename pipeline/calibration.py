from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors


# ── Reference cloud cleaning and scale recovery ──────────────────────────────

def _largest_cluster(
    points: np.ndarray,
    colors: Optional[np.ndarray] = None,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    n_total = len(points)
    if n_total < 30:
        return None, None, "too few points"

    MAX_DBSCAN_PTS = 50_000
    if n_total > MAX_DBSCAN_PTS:
        rng = np.random.default_rng(seed=0)
        idx = rng.choice(n_total, MAX_DBSCAN_PTS, replace=False)
        ref_sub = np.ascontiguousarray(points[idx], dtype=np.float32)
        col_sub = colors[idx] if colors is not None else None
        print(f"[Calibration] Downsampled reference cloud "
              f"{n_total:,} → {MAX_DBSCAN_PTS:,} pts for DBSCAN "
              f"(memory: ~{ref_sub.nbytes / (1024*1024):.1f} MB).")
    else:
        ref_sub = np.ascontiguousarray(points, dtype=np.float32)
        col_sub = colors

    scale = float(np.ptp(ref_sub, axis=0).max())
    if scale < 1e-6:
        return None, None, "degenerate cloud"
    eps = scale * 0.05
    labels = DBSCAN(eps=eps, min_samples=5, n_jobs=-1).fit_predict(ref_sub)
    if labels.max() < 0:
        return None, None, "no DBSCAN clusters"

    unique = labels[labels >= 0]
    counts = np.bincount(unique)
    best_lbl = int(np.argmax(counts))
    keep = labels == best_lbl
    ref_clean = ref_sub[keep]
    n_inliers = len(ref_clean)
    n_subsample = len(ref_sub)
    if n_inliers < max(30, 0.20 * n_subsample):
        return None, None, (
            f"dominant cluster too small: {n_inliers}/{n_subsample} "
            f"({100*n_inliers/n_subsample:.1f}%)"
        )
    print(f"[Calibration] Reference cluster: {n_inliers}/{n_subsample} pts "
          f"(raw input: {n_total:,} pts)")
    col_clean = col_sub[keep] if col_sub is not None else None
    return ref_clean, col_clean, ""


def _statistical_outlier_filter(
    pts: np.ndarray,
    cols: Optional[np.ndarray] = None,
    k: int = 20,
    std_ratio: float = 2.0,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    if len(pts) <= k + 2:
        return pts, cols
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(pts)), n_jobs=-1)
    dists, _ = nn.fit(pts).kneighbors(pts)
    mean_d = dists[:, 1:].mean(axis=1)
    limit = float(mean_d.mean() + std_ratio * mean_d.std())
    keep = mean_d <= limit
    if keep.sum() < 30:
        return pts, cols
    return pts[keep], (cols[keep] if cols is not None else None)


def _robust_obb_extent(pts: np.ndarray) -> tuple[float, np.ndarray]:
    """Largest robust OBB extent using PCA axes and percentile bounds."""
    if len(pts) < 4:
        return 0.0, np.zeros(3, dtype=np.float32)
    pts64 = pts.astype(np.float64)
    center = pts64.mean(axis=0)
    centered = pts64 - center
    try:
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
    except Exception:
        ext = np.ptp(pts64, axis=0)
        return float(np.max(ext)), ext.astype(np.float32)
    proj = centered @ vh.T
    lo, hi = np.percentile(proj, [2.0, 98.0], axis=0)
    extents = np.maximum(hi - lo, 0.0)
    return float(np.max(extents)), extents.astype(np.float32)


def prepare_reference_cloud(
    ref_pts: np.ndarray,
    ref_cols: Optional[np.ndarray] = None,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return the cleaned reference cluster used for calibration."""
    ref_clean, col_clean, reason = _largest_cluster(ref_pts, ref_cols)
    if ref_clean is None:
        print(f"[Calibration] Reference rejected before OBB: {reason}")
        return None, None
    before = len(ref_clean)
    ref_clean, col_clean = _statistical_outlier_filter(
        ref_clean, col_clean, k=20, std_ratio=2.0)
    ref_clean, col_clean = _statistical_outlier_filter(
        ref_clean, col_clean, k=15, std_ratio=1.2)
    print(f"[Calibration] Reference outlier filter: {before:,} → {len(ref_clean):,} pts")
    return ref_clean, col_clean


def robust_reference_extent(ref_pts: np.ndarray) -> Optional[float]:
    """Estimate reference largest dimension in reconstruction units."""
    ref_clean, _ = prepare_reference_cloud(ref_pts)
    if ref_clean is None:
        return None
    largest_cu, extents = _robust_obb_extent(ref_clean)
    if largest_cu < 1e-6:
        return None
    print(f"[Calibration] Reference robust OBB extents: "
          f"{extents[0]:.4f}, {extents[1]:.4f}, {extents[2]:.4f} cu; "
          f"largest={largest_cu:.4f} cu")
    return largest_cu


def scale_from_reference(
    ref_pts: np.ndarray,
    ref_size_mm: float,
    object_max_extent_cu: Optional[float] = None,
    already_cleaned: bool = False,
) -> Optional[float]:
    n_total = len(ref_pts)
    ref_mem_mb = ref_pts.nbytes / (1024 * 1024)
    print(f"[Calibration] Reference cloud: {n_total:,} pts "
          f"(~{ref_mem_mb:.1f} MB float32)")
    if n_total < 30:
        return None

    if already_cleaned:
        largest_cu, extents = _robust_obb_extent(ref_pts)
        print(f"[Calibration] Reference robust OBB extents: "
              f"{extents[0]:.4f}, {extents[1]:.4f}, {extents[2]:.4f} cu; "
              f"largest={largest_cu:.4f} cu")
    else:
        largest_cu = robust_reference_extent(ref_pts)
    if largest_cu is None or largest_cu < 1e-6:
        return None

    if object_max_extent_cu is not None and object_max_extent_cu > 0:
        if largest_cu > 1.20 * object_max_extent_cu:
            print(f"[Calibration] Reference extent {largest_cu:.4f} cu > "
                  f"120% of object extent {object_max_extent_cu:.4f} cu — rejected.")
            return None

    print(f"[Calibration] Reference largest robust extent {largest_cu:.4f} cu")
    return ref_size_mm / largest_cu
