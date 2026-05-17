import os
import sys
import pickle
import re
import shutil
import hashlib

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import tempfile
import numpy as np
import cv2
import gradio as gr
import plotly.graph_objects as go
from PIL import Image, ImageOps

# ── Path setup ────────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
_PROJECT_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
_OUTPUT_ROOT = os.path.join(_PROJECT_ROOT, "data", "output")

# ── Pipeline imports ───────────────────────────────────────────────────────────
import tempfile

from pipeline.segmentation import segment_image, free_segmentation_models
from pipeline.reconstruction import reconstruct, kill_worker as kill_fast3r_worker
from pipeline.bbox3d import run_full_pipeline, generate_ply_bytes
from pipeline.video_utils import extract_frames, video_info
from pipeline.calibration import (
    scale_from_reference,
    prepare_reference_cloud,
)


# ── Visualization helpers ──────────────────────────────────────────────────────

_OBB_EDGES = [
    (0,1),(0,2),(1,3),(2,3),   # bottom face
    (4,5),(4,6),(5,7),(6,7),   # top face
    (0,4),(1,5),(2,6),(3,7),   # vertical edges
]

_CACHE_OBJECT_MASKS = "object_masks.pkl"
_CACHE_REFERENCE_MASKS = "reference_masks.pkl"
_CACHE_RECONSTRUCTION = "reconstruction.pkl"


def _safe_cache_name(name: str) -> str:
    name = os.path.splitext(os.path.basename(name.strip()))[0] or "session"
    name = re.sub(r"[^0-9A-Za-zА-Яа-я._-]+", "_", name)
    return name.strip("._-") or "session"


def _is_gradio_temp_path(path: str) -> bool:
    try:
        path_abs = os.path.abspath(path)
    except Exception:
        return False
    gradio_tmp = os.path.join(tempfile.gettempdir(), "gradio")
    return path_abs == gradio_tmp or path_abs.startswith(gradio_tmp + os.sep)


def _common_dir_basename(paths: list[str]) -> str:
    dirs = [os.path.dirname(p) for p in paths if p]
    if not dirs:
        return ""
    try:
        common_dir = os.path.commonpath(dirs)
    except ValueError:
        return ""
    return os.path.basename(common_dir.strip(os.sep))


def _gradio_uploaded_dir_name(image_paths: list[str]) -> str:
    """Infer selected directory name from /tmp/gradio/<hash>/<...>/<file> paths."""
    gradio_tmp = os.path.join(tempfile.gettempdir(), "gradio")
    grouped: dict[str, list[str]] = {}

    for path in image_paths:
        if not path or not _is_gradio_temp_path(path):
            continue
        try:
            rel = os.path.relpath(os.path.abspath(path), gradio_tmp)
        except Exception:
            continue
        if rel.startswith(".."):
            continue
        parts = rel.split(os.sep)
        if len(parts) < 3:
            continue
        upload_hash = parts[0]
        rel_after_hash = os.path.join(*parts[1:])
        grouped.setdefault(upload_hash, []).append(rel_after_hash)

    candidates = {
        _common_dir_basename(paths)
        for paths in grouped.values()
    }
    candidates.discard("")
    if len(candidates) == 1:
        return next(iter(candidates))
    return ""


def _infer_image_source_name(images, image_paths: list[str]) -> str:
    original_paths = []
    for item in images or []:
        original = (
            getattr(item, "orig_name", None)
            or getattr(item, "original_name", None)
            or ""
        )
        original = str(original)
        if "/" in original or "\\" in original:
            original_paths.append(original)
    original_dir = _common_dir_basename(original_paths)
    if original_dir:
        return original_dir

    uploaded_dir = _gradio_uploaded_dir_name(image_paths)
    if uploaded_dir:
        return uploaded_dir

    real_parents = {
        os.path.basename(os.path.dirname(p))
        for p in image_paths
        if p and not _is_gradio_temp_path(p)
    }
    real_parents.discard("")
    if len(real_parents) == 1:
        return next(iter(real_parents))

    names = [os.path.basename(p) for p in image_paths if p]
    stems = [os.path.splitext(n)[0] for n in names]
    if not stems:
        return "images"
    prefix = os.path.commonprefix(stems).strip("._- ")
    if len(prefix) >= 3:
        return prefix
    return f"{stems[0]}_{len(stems)}frames"


def _cache_dir_for_sources(
    image_paths: list[str],
    video_path: str | None,
    image_source_name: str = "",
) -> str:
    if video_path:
        key = _safe_cache_name(video_path)
    elif image_source_name:
        key = _safe_cache_name(image_source_name)
    elif image_paths:
        parents = {
            os.path.basename(os.path.dirname(p))
            for p in image_paths
            if not _is_gradio_temp_path(p)
        }
        key = _safe_cache_name(parents.pop() if len(parents) == 1 else os.path.commonpath(image_paths))
    else:
        key = "session"
    out_dir = os.path.join(_OUTPUT_ROOT, key)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def _canonicalize_images_for_pipeline(image_paths: list[str], cache_dir: str) -> list[str]:
    """Bake EXIF orientation into images so cv2 segmentation and Fast3R agree.

    The canonical caller writes files into a fresh subdir each run. We
    pre-clean it so that frames left over from a previous run with a
    different image-set size do not pollute the cache and trigger
    "cached masks != current frames" errors downstream.
    """
    out_dir = os.path.join(cache_dir, "input_frames")
    if os.path.isdir(out_dir):
        for entry in os.listdir(out_dir):
            full = os.path.join(out_dir, entry)
            if os.path.isfile(full):
                try:
                    os.unlink(full)
                except OSError:
                    pass
    os.makedirs(out_dir, exist_ok=True)
    canonical_paths = []

    for i, src in enumerate(image_paths):
        src_name = _safe_cache_name(os.path.basename(src))[:80]
        dst = os.path.join(out_dir, f"frame_{i:04d}_{src_name}.jpg")
        try:
            with Image.open(src) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.save(dst, format="JPEG", quality=95, subsampling=1)
        except Exception:
            img_bgr = cv2.imread(src)
            if img_bgr is None:
                raise gr.Error(f"Could not read input image: {src}")
            cv2.imwrite(dst, img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        canonical_paths.append(dst)

    return canonical_paths


def _sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _save_masks_cache(
    path: str,
    masks,
    vis_images,
    labels,
    prompt: str,
    method: str,
    image_paths: list[str] | None = None,
) -> None:
    image_dir = os.path.splitext(path)[0]
    os.makedirs(image_dir, exist_ok=True)
    for i, (mask, vis_rgb) in enumerate(zip(masks, vis_images)):
        if mask is not None:
            cv2.imwrite(
                os.path.join(image_dir, f"mask_{i:04d}.png"),
                (mask.astype(np.uint8) * 255),
            )
        if vis_rgb is not None:
            cv2.imwrite(
                os.path.join(image_dir, f"vis_{i:04d}.jpg"),
                cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR),
            )
    with open(path, "wb") as f:
        pickle.dump(
            {
                "masks": masks,
                "labels": labels,
                "prompt": prompt,
                "method": method,
                "image_sha1": (
                    [_sha1_file(p) for p in image_paths]
                    if image_paths is not None else []
                ),
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )


def _load_masks_cache(
    path: str,
    expected_count: int,
    title: str,
    expected_image_paths: list[str] | None = None,
):
    if not os.path.exists(path):
        raise gr.Error(f"No cached {title} masks found: {path}")
    with open(path, "rb") as f:
        payload = pickle.load(f)
    masks = payload.get("masks", [])
    if len(masks) != expected_count:
        raise gr.Error(
            f"Cached {title} masks have {len(masks)} frame(s), "
            f"but current input has {expected_count}. Re-run this step once."
        )
    if expected_image_paths is not None:
        cached_sha1 = payload.get("image_sha1") or []
        if not cached_sha1:
            raise gr.Error(
                f"Cached {title} masks have no frame metadata. "
                "Re-run this segmentation step once; old cache can contain "
                "EXIF orientation shifts."
            )
        current_sha1 = [_sha1_file(p) for p in expected_image_paths]
        if cached_sha1[:len(current_sha1)] != current_sha1:
            raise gr.Error(
                f"Cached {title} masks were built from different frame pixels. "
                "Re-run this segmentation step."
            )
        for i, (mask, img_path) in enumerate(zip(masks, expected_image_paths)):
            if mask is None:
                continue
            img = cv2.imread(img_path)
            if img is None:
                raise gr.Error(f"Could not read canonical frame for cache check: {img_path}")
            expected_hw = img.shape[:2]
            if tuple(mask.shape[:2]) != tuple(expected_hw):
                raise gr.Error(
                    f"Cached {title} mask #{i:03d} has shape {mask.shape[:2]}, "
                    f"but the current canonical frame is {expected_hw}. "
                    "Re-run this segmentation step once; old cache was likely "
                    "created before EXIF-orientation normalization."
                )
    image_dir = os.path.splitext(path)[0]
    vis_images = []
    for i in range(expected_count):
        vis_path = os.path.join(image_dir, f"vis_{i:04d}.jpg")
        vis_bgr = cv2.imread(vis_path)
        if vis_bgr is not None:
            vis_images.append(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB))
    if len(vis_images) != expected_count:
            vis_images = payload.get("vis_images", vis_images)
    return masks, vis_images, payload.get("labels", [])


def _read_reconstruction_pickle(path: str):
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if isinstance(payload, dict):
        return payload["pts3d_list"], payload["colors_list"], payload.get("meta", {})
    pts3d_list, colors_list = payload
    return pts3d_list, colors_list, {}


def _validate_reconstruction_cache(
    path: str,
    expected_count: int,
    image_size: int,
    expected_image_paths: list[str],
) -> None:
    pts3d_list, colors_list, meta = _read_reconstruction_pickle(path)
    if not meta:
        raise gr.Error(
            "Cached reconstruction has no preprocessing metadata. "
            "Re-run reconstruction once; old cache can contain EXIF orientation shifts."
        )
    if int(meta.get("image_size", -1)) != int(image_size):
        raise gr.Error(
            f"Cached reconstruction was built with image_size={meta.get('image_size')}, "
            f"but current UI uses image_size={image_size}. Re-run reconstruction."
        )
    if len(pts3d_list) == 0:
        raise gr.Error("Cached reconstruction is empty or corrupted. Re-run reconstruction.")
    if len(pts3d_list) > expected_count:
        raise gr.Error(
            f"Cached reconstruction has {len(pts3d_list)} frames, "
            f"but current input has {expected_count}. Re-run reconstruction."
        )

    expected_basenames = [os.path.basename(p) for p in expected_image_paths[:len(pts3d_list)]]
    cached_basenames = meta.get("basenames") or []
    if cached_basenames and cached_basenames[:len(expected_basenames)] != expected_basenames:
        raise gr.Error(
            "Cached reconstruction frame order does not match current canonical frames. "
            "Re-run reconstruction."
        )

    cached_sha1 = meta.get("sha1") or []
    if cached_sha1:
        current_sha1 = [_sha1_file(p) for p in expected_image_paths[:len(pts3d_list)]]
        if cached_sha1[:len(current_sha1)] != current_sha1:
            raise gr.Error(
                "Cached reconstruction was built from different frame pixels. "
                "Re-run reconstruction."
            )

    processed_shapes = meta.get("processed_shapes_hw") or []
    for i, pts in enumerate(pts3d_list):
        if i < len(processed_shapes) and tuple(pts.shape[:2]) != tuple(processed_shapes[i]):
            raise gr.Error(
                f"Cached reconstruction metadata mismatch at frame #{i:03d}. "
                "Re-run reconstruction."
            )

    del pts3d_list, colors_list


def _require_cuda_available() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            print(f"[CUDA] Using GPU: {name}")
            return
        cuda_build = getattr(torch.version, "cuda", None)
    except Exception as e:
        raise gr.Error(f"CUDA check failed before inference: {e}") from e

    raise gr.Error(
        "CUDA is not available to PyTorch, so inference would run on CPU. "
        f"PyTorch CUDA build: {cuda_build}. Check `nvidia-smi`, NVIDIA driver, "
        "and restart the app after the driver is visible."
    )


def _sample_reference_mask_colors(
    image_paths: list[str],
    masks_list,
    max_colors: int = 30_000,
    erode_iter: int = 4,
) -> np.ndarray:
    """Collect RGB color samples from pixels inside reference masks."""
    rng = np.random.default_rng(seed=3)
    chunks = []
    per_mask = max(500, max_colors // max(sum(m is not None for m in masks_list), 1))

    for path, mask in zip(image_paths, masks_list):
        if mask is None:
            continue
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        mask_u8 = cv2.resize(
            mask.astype(np.uint8),
            (w, h),
            interpolation=cv2.INTER_NEAREST,
        )
        before_area = int(mask_u8.sum())
        kernel = np.ones((3, 3), np.uint8)
        eroded = cv2.erode(mask_u8, kernel, iterations=erode_iter)
        after_area = int(eroded.sum())
        if after_area >= 100:
            mask_u8 = eroded
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask_u8.astype(np.uint8), connectivity=8)
        if n_labels > 2:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            before_cc_area = int(mask_u8.sum())
            mask_u8 = (labels == largest).astype(np.uint8)
            print(
                f"[ReferenceColorFilter] palette mask {os.path.basename(path)}: "
                f"kept largest component {before_cc_area} -> {int(mask_u8.sum())} px "
                f"({n_labels - 1} components)"
            )
        print(
            f"[ReferenceColorFilter] palette mask {os.path.basename(path)}: "
            f"area {before_area} -> {int(mask_u8.sum())} px "
            f"(erode_iter={erode_iter})"
        )
        pixels = img_rgb[mask_u8.astype(bool)]
        if len(pixels) == 0:
            continue
        if len(pixels) > per_mask:
            idx = rng.choice(len(pixels), per_mask, replace=False)
            pixels = pixels[idx]
        chunks.append(pixels.astype(np.uint8))

    if not chunks:
        return np.zeros((0, 3), dtype=np.uint8)
    palette = np.concatenate(chunks, axis=0)
    if len(palette) > max_colors:
        idx = rng.choice(len(palette), max_colors, replace=False)
        palette = palette[idx]
    return palette


def _filter_cloud_by_reference_colors(
    pts: np.ndarray,
    cols: np.ndarray,
    image_paths: list[str],
    masks_list,
    lab_threshold: float = 28.0,
    frame_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Keep only cloud points whose colors are close to reference-mask colors.

    Returns (pts, cols, frame_ids). frame_ids is None if the caller did not
    provide one — the tuple shape stays uniform regardless.
    """
    def _ret(out_pts, out_cols, out_frame_ids):
        return out_pts, out_cols, out_frame_ids

    if len(pts) == 0:
        return _ret(pts, cols, frame_ids)
    palette = _sample_reference_mask_colors(image_paths, masks_list)
    if len(palette) < 30:
        print("[ReferenceColorFilter] Too few mask color samples; skipping color filter.")
        return _ret(pts, cols, frame_ids)

    from sklearn.neighbors import NearestNeighbors

    palette_lab = cv2.cvtColor(
        palette.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB
    ).reshape(-1, 3).astype(np.float32)
    cols_u8 = cols.astype(np.uint8)
    cols_lab = cv2.cvtColor(
        cols_u8.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB
    ).reshape(-1, 3).astype(np.float32)

    nn = NearestNeighbors(n_neighbors=1, n_jobs=-1)
    nn.fit(palette_lab)
    dists, _ = nn.kneighbors(cols_lab)
    d = dists[:, 0]
    keep = d <= lab_threshold
    print(
        "[ReferenceColorFilter] "
        f"palette={len(palette):,} colors, threshold={lab_threshold:.1f} Lab, "
        f"kept={int(keep.sum()):,}/{len(keep):,} pts "
        f"({100.0 * keep.mean():.1f}%), "
        f"dist p50/p90/p99={np.percentile(d, [50, 90, 99])}"
    )
    if keep.sum() < 30:
        print("[ReferenceColorFilter] Too few points after color filter; keeping raw cloud.")
        return _ret(pts, cols, frame_ids)
    return _ret(
        pts[keep], cols[keep],
        frame_ids[keep] if frame_ids is not None else None,
    )


def _gallery_items(images, image_paths: list[str]):
    items = []
    for i, (img, path) in enumerate(zip(images or [], image_paths)):
        items.append((img, f"{i:03d} {os.path.basename(path)}"))
    return items


def _cloud_trace(name: str, pts, cols, visible: bool, size: float = 2.0,
                 opacity: float = 0.95) -> go.Scatter3d:
    pts = np.asarray(pts)
    cols = np.asarray(cols)
    if len(pts) == 0:
        return go.Scatter3d(
            x=[], y=[], z=[],
            mode="markers",
            marker=dict(size=size, color=[], opacity=opacity),
            name=name,
            visible=visible,
        )
    step = max(1, len(pts) // 80_000)
    colors_hex = [f"rgb({r},{g},{b})" for r, g, b in cols[::step]]
    return go.Scatter3d(
        x=pts[::step, 0], y=pts[::step, 1], z=pts[::step, 2],
        mode="markers",
        marker=dict(size=size, color=colors_hex, opacity=opacity),
        name=name,
        visible=visible,
    )


def _obb_trace(result, visible: bool) -> go.Scatter3d:
    c = result.obb_corners
    ex, ey, ez = [], [], []
    for a, b in _OBB_EDGES:
        ex += [c[a,0], c[b,0], None]
        ey += [c[a,1], c[b,1], None]
        ez += [c[a,2], c[b,2], None]
    return go.Scatter3d(
        x=ex, y=ey, z=ez,
        mode="lines",
        line=dict(color="#ff3333", width=4),
        name="Bounding Box",
        visible=visible,
    )


def _quad_trace(name: str, corners, visible: bool) -> go.Mesh3d:
    corners = np.asarray(corners, dtype=np.float32)
    if len(corners) != 4:
        return go.Mesh3d(
            x=[], y=[], z=[],
            i=[],     image_paths = _canonicalize_images_for_pipeline(image_paths, cache_dir)

    # ── Step 1: Segmentation of main object on every frame ───────────────────
j=[], k=[],
            name=name,
            visible=visible,
        )
    return go.Mesh3d(
        x=corners[:, 0],
        y=corners[:, 1],
        z=corners[:, 2],
        i=[0, 0],
        j=[1, 2],
        k=[2, 3],
        color="#ff9f1a",
        opacity=0.35,
        name=name,
        visible=visible,
        showscale=False,
    )


def _make_plotly_cloud(result) -> go.Figure:
    traces = []
    groups: list[tuple[str, list[int]]] = []

    debug_stages = getattr(result, "debug_stages", None) or {}
    debug_polygons = getattr(result, "debug_polygons", None) or {}
    polygon_indexes: dict[str, int] = {}
    if debug_stages:
        stage_indexes: dict[str, int] = {}
        for stage_name, (pts, cols) in debug_stages.items():
            label = f"{stage_name} ({len(pts):,} pts shown)"
            trace_idx = len(traces)
            stage_indexes[stage_name] = trace_idx
            size = 5.0 if "seeds" in stage_name else 2.0
            opacity = 1.0 if "seeds" in stage_name else 0.9
            traces.append(_cloud_trace(label, pts, cols, False, size=size, opacity=opacity))
            groups.append((label, [trace_idx]))
        if ("01 raw object cloud (_collect_object_cloud)" in stage_indexes and
                "02 seeds (mask centroids)" in stage_indexes):
            groups.append((
                "02 seeds over raw object cloud",
                [
                    stage_indexes["01 raw object cloud (_collect_object_cloud)"],
                    stage_indexes["02 seeds (mask centroids)"],
                ],
            ))
        table_stage = (
            "04 table/floor points from class-3 RANSAC"
            if "04 table/floor points from class-3 RANSAC" in stage_indexes
            else "04 fallback table/floor points from object RANSAC"
        )
        if ("03 inside_mask / coarse cluster" in stage_indexes and
                table_stage in stage_indexes):
            groups.append((
                "04 table/floor over coarse cluster",
                [
                    stage_indexes["03 inside_mask / coarse cluster"],
                    stage_indexes[table_stage],
                ],
            ))
        for poly_name, corners in debug_polygons.items():
            label = f"{poly_name} (plane polygon)"
            trace_idx = len(traces)
            polygon_indexes[poly_name] = trace_idx
            traces.append(_quad_trace(label, corners, False))
            groups.append((label, [trace_idx]))
        plane_name = (
            "04 RANSAC table/floor plane quad"
            if "04 RANSAC table/floor plane quad" in polygon_indexes
            else "04 fallback object-RANSAC plane quad"
        )
        if plane_name in polygon_indexes:
            plane_idx = polygon_indexes[plane_name]
            if "03 inside_mask / coarse cluster" in stage_indexes:
                groups.append((
                    "04 RANSAC plane over coarse cluster",
                    [stage_indexes["03 inside_mask / coarse cluster"], plane_idx],
                ))
            if table_stage in stage_indexes:
                groups.append((
                    "04 RANSAC plane over removed points",
                    [stage_indexes[table_stage], plane_idx],
                ))
            if "04b object points removed by class-3 plane" in stage_indexes:
                groups.append((
                    "04 RANSAC plane over removed object-surface points",
                    [stage_indexes["04b object points removed by class-3 plane"], plane_idx],
                ))
            if "05 after table plane removal" in stage_indexes:
                groups.append((
                    "05 after table removal + RANSAC plane",
                    [stage_indexes["05 after table plane removal"], plane_idx],
                ))

    final_visible = not debug_stages
    final_cloud_idx = len(traces)
    traces.append(_cloud_trace(
        f"Final object ({result.n_points:,} pts)",
        result.points,
        result.colors,
        final_visible,
    ))
    final_obb_idx = len(traces)
    traces.append(_obb_trace(result, final_visible))
    if debug_stages:
        groups.append((f"09 final object + OBB ({result.n_points:,} pts)", [final_cloud_idx, final_obb_idx]))

    fig = go.Figure(data=traces)
    if groups:
        buttons = []
        for label, trace_indexes in groups:
            visible = [False] * len(traces)
            for idx in trace_indexes:
                visible[idx] = True
            buttons.append(dict(
                label=label,
                method="update",
                args=[
                    {"visible": visible},
                    {"title": {"text": label, "font": {"color": "white", "size": 13}}},
                ],
            ))
        initial_visible = [False] * len(traces)
        for idx in groups[-1][1]:
            initial_visible[idx] = True
        for i, visible in enumerate(initial_visible):
            fig.data[i].visible = visible
        fig.update_layout(
            updatemenus=[dict(
                buttons=buttons,
                direction="down",
                x=0.01,
                y=1.07,
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(25,25,35,0.95)",
                font=dict(color="white", size=11),
            )],
            title=dict(text=groups[-1][0], font=dict(color="white", size=13), x=0.32),
        )

    fig.update_layout(
        scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
            bgcolor="rgba(10,10,16,1)",
            xaxis=dict(gridcolor="#252535", zerolinecolor="#3a3a4a"),
            yaxis=dict(gridcolor="#252535", zerolinecolor="#3a3a4a"),
            zaxis=dict(gridcolor="#252535", zerolinecolor="#3a3a4a"),
        ),
        paper_bgcolor="rgba(10,10,16,1)",
        font=dict(color="white"),
        margin=dict(l=0, r=0, t=56 if groups else 0, b=0),
        legend=dict(bgcolor="rgba(25,25,35,0.9)", font=dict(color="white"),
                    x=0.01, y=0.99),
        height=540,
    )
    return fig


def _make_metrics_html(result, source_info: str = "") -> str:
    dims = sorted([result.width, result.height, result.depth], reverse=True)
    W, H, D = dims
    vol = W * H * D

    is_calibrated = "calibrated by" in source_info
    cal_badge = (
        '<span style="background:#1b5e20;color:#a5d6a7;padding:2px 8px;'
        'border-radius:4px;font-size:11px;margin-left:8px;">CALIBRATED</span>'
        if is_calibrated else
        '<span style="background:#3e2723;color:#ffab91;padding:2px 8px;'
        'border-radius:4px;font-size:11px;margin-left:8px;">UNCALIBRATED ±30%</span>'
    )
    footer = (
        "Oriented Bounding Box · metric scale from reference object"
        if is_calibrated else
        "Oriented Bounding Box · scale from Fast3R prior (no reference)"
    )

    source_line = (
        f"<p style='margin:4px 0 14px; font-size:12px; color:#888;'>{source_info}</p>"
        if source_info else ""
    )

    def _row(name: str, v_m: float, last: bool = False) -> str:
        cm = v_m * 100.0
        border = "" if last else "border-bottom:1px solid #0f3460;"
        return f"""
        <tr style="{border}">
          <td style="padding:8px 0; color:#90caf9;">{name}</td>
          <td style="padding:8px 0; text-align:right; font-size:22px; font-weight:bold; color:#fff;">
            {cm:.2f} <span style="font-size:12px;color:#888;">cm</span>
            <span style="font-size:11px;color:#666;margin-left:8px;">({v_m:.4f} m)</span>
          </td>
        </tr>"""

    return f"""
    <div style="
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 1px solid #0f3460;
        border-radius: 12px;
        padding: 20px 28px;
        font-family: 'Segoe UI', sans-serif;
        color: #e0e0e0;
    ">
      <h3 style="margin:0 0 4px; color:#4fc3f7; font-size:16px; letter-spacing:1px;">
        OBJECT DIMENSIONS {cal_badge}
      </h3>
      {source_line}
      <table style="width:100%; border-collapse:collapse;">
        {_row("Width",  W)}
        {_row("Height", H)}
        {_row("Depth",  D)}
        <tr>
          <td style="padding:8px 0; color:#90caf9;">Volume (OBB)</td>
          <td style="padding:8px 0; text-align:right; font-size:15px; color:#aaa;">
            {vol * 1e6:.1f} <span style="font-size:12px;color:#888;">cm³</span>
            <span style="font-size:11px;color:#666;margin-left:8px;">({vol:.6f} m³)</span>
          </td>
        </tr>
      </table>
      <p style="margin:14px 0 0; font-size:11px; color:#555;">
        {result.n_points:,} points · {footer}
      </p>
    </div>
    """


# ── Video info callback ────────────────────────────────────────────────────────

def on_video_upload(video_path):
    """Show video metadata when user uploads a video."""
    if not video_path:
        return ""
    try:
        info = video_info(video_path)
        dur = info["duration"]
        mins = int(dur // 60)
        secs = int(dur % 60)
        return (
            f"Video: {info['width']}×{info['height']}  |  "
            f"{info['fps']:.1f} fps  |  "
            f"Duration: {mins}:{secs:02d}  |  "
            f"Estimated frames at 1 fps: ~{int(dur)}"
        )
    except Exception as e:
        return f"Could not read video info: {e}"


# ── Main processing function ───────────────────────────────────────────────────

def process(
    images,          # from gr.File (list of paths) or None
    video_path,      # from gr.Video (path str) or None
    video_fps,       # float: FPS for frame extraction
    image_source_name_hint: str,
    object_name: str,
    conf_threshold: float,
    image_size: int,
    max_frames: int,
    show_debug_layers: bool = False,
    seg_method: str = "grounded_sam",
    use_reference: bool = False,
    ref_prompt: str = "",
    ref_size_mm: float = 0.0,
    skip_object_segmentation: bool = False,
    skip_reconstruction: bool = False,
    skip_reference_segmentation: bool = False,
    progress=gr.Progress(track_tqdm=True),
):
    if not object_name.strip():
        raise gr.Error("Enter the object name.")

    # ── Collect image paths ───────────────────────────────────────────────────
    image_paths: list[str] = []

    if video_path:
        progress(0.02, desc="Extracting frames from video...")
        image_paths = extract_frames(video_path, fps=video_fps, max_frames=30)
        progress(0.08, desc=f"Extracted {len(image_paths)} frames.")

    if images:
        extra = [f if isinstance(f, str) else f.name for f in images]
        image_paths = extra + image_paths  # images first, then video frames

    if len(image_paths) < 3:
        raise gr.Error(
            "Need at least 3 images/frames for 3D reconstruction. "
            "Upload more images or use a longer video with a higher FPS setting."
        )
    if not (skip_object_segmentation and skip_reconstruction and
            (not use_reference or skip_reference_segmentation)):
        _require_cuda_available()

    source_info = (
        f"{'Video: ' + os.path.basename(video_path) + ', ' if video_path else ''}"
        f"{len(image_paths)} frames · object: {object_name.strip()}"
    )
    inferred_image_source_name = _infer_image_source_name(images, image_paths)
    image_source_name = (
        image_source_name_hint.strip()
        if image_source_name_hint and image_source_name_hint.strip()
        else inferred_image_source_name
    )
    print(
        "[SourceName] "
        f"hint={image_source_name_hint!r}, inferred={inferred_image_source_name!r}, "
        f"selected={image_source_name!r}"
    )
    print(f"[SourceName] sample paths={image_paths[:3]}")
    cache_dir = _cache_dir_for_sources(
        image_paths,
        video_path,
        image_source_name=image_source_name,
    )
    object_masks_cache = os.path.join(cache_dir, _CACHE_OBJECT_MASKS)
    reference_masks_cache = os.path.join(cache_dir, _CACHE_REFERENCE_MASKS)
    reconstruction_cache = os.path.join(cache_dir, _CACHE_RECONSTRUCTION)
    print(f"[Cache] Intermediate outputs: {cache_dir}")

    image_paths = _canonicalize_images_for_pipeline(image_paths, cache_dir)

    # ── Step 1: Segmentation of main object on every frame ───────────────────
    if skip_object_segmentation:
        progress(0.10, desc="Loading cached object masks...")
        masks, vis_images, _object_labels = _load_masks_cache(
            object_masks_cache, len(image_paths), "object",
            expected_image_paths=image_paths,
        )
        print(f"[Cache] Loaded object masks from {object_masks_cache}")
    else:
        masks, vis_images, object_labels = [], [], []
        for i, path in enumerate(image_paths):
            progress(
                0.10 + 0.20 * i / len(image_paths),
                desc=f"Segmenting object {i+1}/{len(image_paths)}...",
            )
            mask, vis_bgr, label = segment_image(
                path, object_name.strip(),
                method=seg_method, conf_threshold=conf_threshold,
            )
            masks.append(mask)
            vis_images.append(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB))
            object_labels.append(label)
        _save_masks_cache(
            object_masks_cache, masks, vis_images,
            object_labels, object_name.strip(), seg_method,
            image_paths=image_paths,
        )
        print(f"[Cache] Saved object masks to {object_masks_cache}")
        free_segmentation_models(seg_method)

    try:
        import torch as _torch
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
    except Exception:
        pass

    # ── Step 1b: Segmentation of reference object (if requested) ─────────────
    ref_masks = None
    ref_vis_images = []
    ref_use = bool(use_reference and ref_prompt and ref_prompt.strip()
                    and ref_size_mm and ref_size_mm > 0)
    if ref_use:
        if skip_reference_segmentation:
            progress(0.30, desc="Loading cached reference masks...")
            ref_masks, ref_vis_images, _ref_labels = _load_masks_cache(
                reference_masks_cache, len(image_paths), "reference",
                expected_image_paths=image_paths,
            )
            print(f"[Cache] Loaded reference masks from {reference_masks_cache}")
        else:
            ref_masks, ref_labels = [], []
            ref_conf = max(conf_threshold, 0.50)   # min 0.5 — reject weak matches
            for i, path in enumerate(image_paths):
                progress(
                    0.30 + 0.05 * i / len(image_paths),
                    desc=f"Segmenting reference {i+1}/{len(image_paths)}...",
                )
                r_mask, r_vis, r_label = segment_image(
                    path, ref_prompt.strip(),
                    method=seg_method, conf_threshold=ref_conf,
                    selection="smallest"
                )
                ref_masks.append(r_mask)
                ref_vis_images.append(cv2.cvtColor(r_vis, cv2.COLOR_BGR2RGB))
                ref_labels.append(r_label)
            _save_masks_cache(
                reference_masks_cache, ref_masks, ref_vis_images,
                ref_labels, ref_prompt.strip(), seg_method,
                image_paths=image_paths,
            )
            print(f"[Cache] Saved reference masks to {reference_masks_cache}")
            free_segmentation_models(seg_method)

    if skip_object_segmentation and (not ref_use or skip_reference_segmentation):
        free_segmentation_models(seg_method)

    found = sum(1 for m in masks if m is not None)
    if found == 0:
        raise gr.Error(
            f"'{object_name}' not detected in any frame. "
            "Try a different name, lower the confidence, or check the video content."
        )
    ref_found = sum(1 for m in (ref_masks or []) if m is not None)
    if ref_use and ref_found < 3:
        print(f"[Calibration] WARNING: reference '{ref_prompt}' "
              f"found in only {ref_found} frame(s); skipping calibration.")
        ref_use = False

    import torch
    if torch.cuda.is_available():
        total_mem = torch.cuda.get_device_properties('cuda').total_memory
        reserved_mem = torch.cuda.memory_reserved('cuda')
        free_mem = total_mem - reserved_mem

        print(f"Total: {total_mem / 1024**3:.2f} GB")
        print(f"Free:  {free_mem / 1024**3:.2f} GB")


    # ── Step 2: 3D Reconstruction (Fast3R) → save to disk ───────────────────
    recon_path_is_cache = False
    if skip_reconstruction:
        progress(0.38, desc="Loading cached 3D reconstruction...")
        if not os.path.exists(reconstruction_cache):
            raise gr.Error(f"No cached reconstruction found: {reconstruction_cache}")
        _validate_reconstruction_cache(
            reconstruction_cache,
            expected_count=len(image_paths),
            image_size=int(image_size),
            expected_image_paths=image_paths,
        )
        recon_path = reconstruction_cache
        recon_path_is_cache = True
        print(f"[Cache] Loaded reconstruction from {reconstruction_cache}")
    else:
        progress(0.38, desc=f"Running Fast3R 3D reconstruction (size={image_size}, frames≤{max_frames})...")
        recon_path = reconstruct(
            image_paths,
            image_size=int(image_size),
            max_frames=int(max_frames),
            return_path=True,
        )
        shutil.copyfile(recon_path, reconstruction_cache)
        print(f"[Pipeline] Fast3R reconstruction saved to {recon_path}")
        print(f"[Cache] Saved reconstruction to {reconstruction_cache}")

    import gc as _gc

    if not recon_path_is_cache:
        progress(0.42, desc="Releasing Fast3R worker memory...")
        kill_fast3r_worker()
        _gc.collect()

    def _load_recon():
        pts3d_list, colors_list, _meta = _read_reconstruction_pickle(recon_path)
        return pts3d_list, colors_list

    calib_info = ""
    try:
        # ── Step 3: Object cloud + OBB (без scene cloud, его соберём позже) ─
        progress(0.85, desc="Computing 3D bounding box (object)...")
        pts3d_list, colors_list = _load_recon()
        frame_names = [os.path.basename(p) for p in image_paths]
        object_masks_for_ref = list(masks) if ref_use else None
        ref_masks_clean = None
        if ref_use:
            from pipeline.bbox3d import _filter_masks_by_area as _filter_ref_masks
            ref_masks_clean = _filter_ref_masks(
                ref_masks,
                object_masks_list=object_masks_for_ref,
                min_ratio=0.25,
                max_ratio=1.80,
                label="reference-masks",
            )
        result = run_full_pipeline(pts3d_list, colors_list, masks,
                                   reference_masks_list=ref_masks_clean,
                                   compute_scene=False,
                                   debug=bool(show_debug_layers),
                                   image_size=int(image_size))
        if show_debug_layers:
            from pipeline.bbox3d import _collect_object_cloud as _collect_debug_cloud
            obj_dbg_pts, obj_dbg_cols, obj_dbg_frames = _collect_debug_cloud(
                pts3d_list, colors_list, masks, image_size=int(image_size),
                return_frame_ids=True)
            for frame_idx, frame_name in enumerate(frame_names):
                keep = obj_dbg_frames == frame_idx
                if keep.any():
                    step = max(1, int(keep.sum()) // 40_000)
                    result.debug_stages[
                        f"12 object points by frame/{frame_idx:03d} {frame_name}"
                    ] = (obj_dbg_pts[keep][::step].copy(), obj_dbg_cols[keep][::step].copy())
            del obj_dbg_pts, obj_dbg_cols, obj_dbg_frames
        del pts3d_list, colors_list
        if not ref_use:
            del masks
        _gc.collect()

        # ── Step 3b: Reference cloud (если включена калибровка) ─────────────
        ref_pts = None
        obj_max_cu = max(result.width, result.height, result.depth)
        if ref_use:
            progress(0.88, desc="Extracting reference cloud...")
            from pipeline.bbox3d import _collect_object_cloud as _collect_cloud
            pts3d_list, colors_list = _load_recon()
            ref_cloud = _collect_cloud(
                pts3d_list, colors_list, ref_masks_clean, erode_iter=1,
                exclude_masks_list=object_masks_for_ref, exclude_dilate_iter=1,
                image_size=int(image_size), return_frame_ids=bool(show_debug_layers))
            if show_debug_layers:
                ref_pts, ref_cols, ref_frame_ids = ref_cloud
            else:
                ref_pts, ref_cols = ref_cloud
                ref_frame_ids = None
            if len(ref_pts) > 0:
                if show_debug_layers:
                    step = max(1, len(ref_pts) // 90_000)
                    result.debug_stages[
                        f"10 raw reference mask cloud ({len(ref_pts):,} pts total)"
                    ] = (ref_pts[::step].copy(), ref_cols[::step].copy())
                    for frame_idx, frame_name in enumerate(frame_names):
                        keep = ref_frame_ids == frame_idx
                        if keep.any():
                            step = max(1, int(keep.sum()) // 40_000)
                            result.debug_stages[
                                f"13 raw reference points by frame/{frame_idx:03d} {frame_name}"
                            ] = (ref_pts[keep][::step].copy(), ref_cols[keep][::step].copy())
                    ref_pts_color, ref_cols_color, ref_color_frame_ids = _filter_cloud_by_reference_colors(
                        ref_pts, ref_cols, image_paths, ref_masks_clean,
                        frame_ids=ref_frame_ids)
                else:
                    ref_pts_color, ref_cols_color, ref_color_frame_ids = _filter_cloud_by_reference_colors(
                        ref_pts, ref_cols, image_paths, ref_masks_clean)
                if len(ref_pts_color) > 0:
                    if show_debug_layers:
                        step = max(1, len(ref_pts_color) // 90_000)
                        result.debug_stages[
                            f"10b color-filtered reference cloud ({len(ref_pts_color):,} pts)"
                        ] = (ref_pts_color[::step].copy(), ref_cols_color[::step].copy())
                        for frame_idx, frame_name in enumerate(frame_names):
                            keep = ref_color_frame_ids == frame_idx
                            if keep.any():
                                step = max(1, int(keep.sum()) // 40_000)
                                result.debug_stages[
                                    f"14 color-filtered reference by frame/{frame_idx:03d} {frame_name}"
                                ] = (
                                    ref_pts_color[keep][::step].copy(),
                                    ref_cols_color[keep][::step].copy(),
                                )
                ref_pts, ref_cols = ref_pts_color, ref_cols_color
                ref_pts_clean, ref_cols_clean = prepare_reference_cloud(ref_pts, ref_cols)
                if ref_pts_clean is not None and len(ref_pts_clean) > 0:
                    if show_debug_layers:
                        step = max(1, len(ref_pts_clean) // 90_000)
                        clean_cols_dbg = (
                            ref_cols_clean[::step].copy()
                            if ref_cols_clean is not None
                            else np.tile(np.array([[255, 230, 0]], dtype=np.uint8),
                                         (len(ref_pts_clean[::step]), 1))
                        )
                        result.debug_stages[
                            f"11 clean reference cluster used for calibration ({len(ref_pts_clean):,} pts)"
                        ] = (ref_pts_clean[::step].copy(), clean_cols_dbg)
                    ref_pts = ref_pts_clean
                else:
                    ref_pts = None
            del pts3d_list, colors_list, ref_masks, ref_masks_clean, masks
            object_masks_for_ref = None
            ref_masks = None
            _gc.collect()

        # ── Step 3c: Calibration ───────────────────────────────────────────
        if ref_use and ref_pts is not None:
            progress(0.90, desc="Computing scale from reference object...")
            if len(ref_pts) >= 30:
                k_scale = scale_from_reference(
                    ref_pts, float(ref_size_mm),
                    object_max_extent_cu=obj_max_cu,
                    already_cleaned=True,
                )
                if k_scale is not None and k_scale > 0:
                    k_m = k_scale / 1000.0   # Fast3R "metres" → real metres
                    result.width  = result.width  * k_m
                    result.height = result.height * k_m
                    result.depth  = result.depth  * k_m
                    result.points       = result.points       * k_m
                    result.obb_corners  = result.obb_corners  * k_m
                    result.center       = result.center       * k_m
                    result.debug_stages = {
                        name: (pts * k_m, cols)
                        for name, (pts, cols) in result.debug_stages.items()
                    }
                    result.debug_polygons = {
                        name: corners * k_m
                        for name, corners in result.debug_polygons.items()
                    }
                    calib_info = (f" · calibrated by '{ref_prompt.strip()}' "
                                  f"({ref_size_mm:.1f} mm, {ref_found} frames)")
                    print(f"[Calibration] k_scale = {k_scale:.4f} mm/cu "
                          f"(reference largest extent measured at "
                          f"{ref_size_mm/k_scale:.4f} cu, "
                          f"object extent {obj_max_cu:.4f} cu)")
                else:
                    k_m = None
                    calib_info = (f" · WARNING: reference '{ref_prompt.strip()}' "
                                  "calibration rejected (likely false positives "
                                  "or reference cloud too dispersed)")
                    print(f"[Calibration] Rejected. obj_max_cu={obj_max_cu:.4f}, "
                          f"ref_pts={len(ref_pts)}")
            else:
                k_m = None
                calib_info = (f" · WARNING: reference '{ref_prompt.strip()}' "
                              f"too few points ({len(ref_pts)})")
                print(f"[Calibration] Too few reference points ({len(ref_pts)}).")
            del ref_pts
            _gc.collect()
        else:
            k_m = None

        # ── Step 3d: Scene cloud (стриминг по кадрам) ───────────────────────
        progress(0.93, desc="Building scene cloud...")
        from pipeline.bbox3d import _collect_scene_cloud_streamed

        pts3d_list, colors_list = _load_recon()
        n_frames = len(pts3d_list)

        def _load_frame(i):
            return pts3d_list[i], colors_list[i]

        scene_pts, scene_cols = _collect_scene_cloud_streamed(
            _load_frame, n_frames=n_frames)
        del pts3d_list, colors_list
        _gc.collect()

        if k_m is not None:
            scene_pts = scene_pts * k_m
        result.scene_points = scene_pts
        result.scene_colors = scene_cols

    finally:
        if not recon_path_is_cache:
            try:
                os.unlink(recon_path)
            except OSError:
                pass

    # ── Step 4: Outputs ───────────────────────────────────────────────────────
    progress(0.95, desc="Rendering...")
    fig = _make_plotly_cloud(result)
    metrics = _make_metrics_html(result, source_info + calib_info)

    # Write PLY to a named temp file so Gradio can serve it for download
    ply_bytes = generate_ply_bytes(result.points, result.colors)
    ply_file = tempfile.NamedTemporaryFile(
        delete=False, suffix=".ply", prefix="object_cloud_"
    )
    ply_file.write(ply_bytes)
    ply_file.close()

    status = (
        f"Done. '{object_name}' detected in {found}/{len(image_paths)} frames. "
        f"Object cloud: {result.n_points:,} pts."
    )
    if ref_use:
        status += (f" Reference '{ref_prompt.strip()}' "
                   f"in {ref_found}/{len(image_paths)} frames.")
    status += f" Cache: {cache_dir}"

    return (
        _gallery_items(vis_images, image_paths),
        _gallery_items(ref_vis_images, image_paths),
        fig, metrics, ply_file.name, status,
    )


# ── Gradio UI ─────────────────────────────────────────────────────────────────

CSS = """
body, .gradio-container { background: #0d1117 !important; }
h1 {
    background: linear-gradient(90deg, #4fc3f7, #7c4dff);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    font-size: 2rem !important; margin-bottom: 4px !important;
}
.subtitle { color: #8b949e; font-size: 0.9rem; margin-bottom: 20px; }
.source-tabs .tab-nav button { font-size: 14px; }
.hidden-source-name { display: none !important; }
footer { display: none !important; }
"""

JS = """
() => {
    const commonDirName = (files) => {
        const dirs = [];
        for (const file of files || []) {
            const rel = file.webkitRelativePath || "";
            if (!rel.includes("/")) continue;
            const parts = rel.split("/").filter(Boolean);
            if (parts.length >= 2) dirs.push(parts.slice(0, -1));
        }
        if (!dirs.length) return "";
        let common = dirs[0];
        for (const d of dirs.slice(1)) {
            let i = 0;
            while (i < common.length && i < d.length && common[i] === d[i]) i++;
            common = common.slice(0, i);
            if (!common.length) return "";
        }
        return common[common.length - 1] || "";
    };

    const install = () => {
        const root = document.querySelector("#image_folder_upload");
        const box = document.querySelector(
            "#image_source_name_state textarea, #image_source_name_state input"
        );
        if (!root || !box) {
            setTimeout(install, 300);
            return;
        }
        const input = root.querySelector("input[type='file']");
        if (!input || input.dataset.folderHookInstalled === "1") return;
        input.dataset.folderHookInstalled = "1";
        input.addEventListener("change", () => {
            const name = commonDirName(input.files);
            if (!name) return;
            box.value = name;
            box.dispatchEvent(new Event("input", { bubbles: true }));
            box.dispatchEvent(new Event("change", { bubbles: true }));
        }, true);
    };
    install();
}
"""

with gr.Blocks(title="3D Object Analyzer", css=CSS, js=JS, theme=gr.themes.Base()) as demo:

    gr.Markdown("# 3D Object Analyzer")
    gr.HTML(
        '<div class="subtitle">'
        "Upload photos or a video of an object from different angles, "
        "enter its name — get a 3D point cloud and bounding box dimensions."
        "</div>"
    )

    with gr.Row(equal_height=False):

        # ── Left: Inputs ──────────────────────────────────────────────────────
        with gr.Column(scale=1, min_width=320):

            with gr.Tabs(elem_classes="source-tabs"):

                # ── Tab: Images ───────────────────────────────────────────────
                with gr.TabItem("Images"):
                    images_input = gr.File(
                        label="Upload image folder (≥3 images, different angles)",
                        file_types=["image"],
                        file_count="directory",
                        height=180,
                        elem_id="image_folder_upload",
                    )
                    image_source_name_state = gr.Textbox(
                        elem_id="image_source_name_state",
                        elem_classes=["hidden-source-name"],
                        show_label=False,
                        container=False,
                    )

                # ── Tab: Video ────────────────────────────────────────────────
                with gr.TabItem("Video"):
                    video_input = gr.Video(
                        label="Upload video (MP4, AVI, MOV, WebM)",
                        sources=["upload"],
                        height=180,
                    )
                    video_fps_slider = gr.Slider(
                        label="Frames per second to extract",
                        minimum=0.5,
                        maximum=3.0,
                        value=1.0,
                        step=0.5,
                        info="Up to 30 frames are extracted in total. 1 fps ≈ 1 frame per second of video.",
                    )
                    video_info_box = gr.Textbox(
                        label="Video info",
                        lines=1,
                        interactive=False,
                    )
                    video_input.change(
                        fn=on_video_upload,
                        inputs=video_input,
                        outputs=video_info_box,
                    )

            gr.Markdown("---")

            object_name_input = gr.Textbox(
                label="Object name / description",
                placeholder='e.g. "a wooden box", "bottle", "an old book"',
                max_lines=1,
            )
            seg_method_radio = gr.Radio(
                label="Segmentation method",
                choices=[
                    ("Grounded-SAM (open vocabulary, any object)", "grounded_sam"),
                    ("YOLOv8m-seg (COCO classes only, fast)",      "yolo"),
                ],
                value="grounded_sam",
                info="Grounded-SAM: any text. YOLOv8: 80 COCO classes only.",
            )
            conf_slider = gr.Slider(
                label="Detection confidence",
                minimum=0.1,
                maximum=0.9,
                value=0.35,
                step=0.05,
                info="Lower → detects more (may have false positives).",
            )
            image_size_radio = gr.Radio(
                label="Reconstruction quality",
                choices=[224, 512, 768],
                value=512,
                info="224 — fast · 512 — balanced · 768 — best quality (more VRAM)",
            )
            max_frames_slider = gr.Slider(
                label="Max frames for reconstruction",
                minimum=3,
                maximum=40,
                value=10,
                step=1,
                info="Upper bound is 40 frames. On 8 GB GPU lower this if you "
                     "see CUDA OOM, or drop quality to 224/512.",
            )
            show_debug_layers_cb = gr.Checkbox(
                label="Show debug layers in 3D Point Cloud",
                value=False,
                info="Adds intermediate object/reference clouds, removed points, per-frame layers, and RANSAC planes.",
            )

            with gr.Accordion("Calibration (optional)", open=False):
                gr.Markdown(
                    "Recover **metric** scale by detecting a reference object "
                    "of known size in the scene."
                )
                use_reference_cb = gr.Checkbox(
                    label="Use reference object",
                    value=False,
                )
                ref_prompt_box = gr.Textbox(
                    label="Reference object prompt",
                    placeholder='e.g. "a credit card"',
                    info="Same syntax as the main object — Grounded-SAM segments it.",
                )
                ref_size_box = gr.Number(
                    label="Reference largest dimension (mm)",
                    value=85.6,
                    info="Credit card: 85.6 mm · 5 ₽ coin: 25 mm · A4 paper: 297 mm",
                )

            with gr.Accordion("Intermediate cache", open=False):
                gr.Markdown(
                    "Cached files are stored in `data/output/<source name>/`. "
                    "Enable a checkbox to load that step from disk instead of recomputing it."
                )
                skip_object_segmentation_cb = gr.Checkbox(
                    label="Skip object segmentation (load masks)",
                    value=False,
                )
                skip_reconstruction_cb = gr.Checkbox(
                    label="Skip reconstruction (load 3D reconstruction)",
                    value=False,
                )
                skip_reference_segmentation_cb = gr.Checkbox(
                    label="Skip reference segmentation (load masks)",
                    value=False,
                )

            run_btn = gr.Button("Run Analysis", variant="primary", size="lg")
            status_box = gr.Textbox(label="Status", lines=2, interactive=False)

        # ── Right: Outputs ────────────────────────────────────────────────────
        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.TabItem("Segmentation"):
                    gr.Markdown("**Object masks**")
                    seg_gallery = gr.Gallery(
                        label="Object detection results",
                        show_label=False,
                        columns=4,
                        rows=2,
                        height="auto",
                        object_fit="contain",
                        allow_preview=True,
                    )
                    gr.Markdown("**Reference object masks** (empty if calibration not used)")
                    ref_seg_gallery = gr.Gallery(
                        label="Reference detection results",
                        show_label=False,
                        columns=4,
                        rows=2,
                        height="auto",
                        object_fit="contain",
                        allow_preview=True,
                    )
                with gr.TabItem("3D Point Cloud"):
                    cloud_plot = gr.Plot(label="3D Reconstruction + OBB")
                with gr.TabItem("Measurements"):
                    metrics_html = gr.HTML()
                with gr.TabItem("Download"):
                    ply_download = gr.File(
                        label="Colored point cloud (.ply)",
                        interactive=False,
                    )
                    gr.Markdown(
                        "Open the `.ply` file in **MeshLab**, **CloudCompare**, "
                        "or drag it into the [Open3D web viewer](https://open3d.org)."
                    )

    run_btn.click(
        fn=process,
        inputs=[
            images_input,
            video_input,
            video_fps_slider,
            image_source_name_state,
            object_name_input,
            conf_slider,
            image_size_radio,
            max_frames_slider,
            show_debug_layers_cb,
            seg_method_radio,
            use_reference_cb,
            ref_prompt_box,
            ref_size_box,
            skip_object_segmentation_cb,
            skip_reconstruction_cb,
            skip_reference_segmentation_cb,
        ],
        outputs=[seg_gallery, ref_seg_gallery, cloud_plot, metrics_html,
                 ply_download, status_box],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)),
        # share=False,
        share=True,
        inbrowser=True,
        show_error=True,
    )
