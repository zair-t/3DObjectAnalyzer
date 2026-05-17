"""
3D reconstruction using Fast3R.

Fast3R runs in a persistent subprocess (_fast3r_worker.py).
This isolates GPU memory: on OOM the worker exits and releases ALL VRAM;
the next call automatically restarts it with a clean slate.
"""

import gc
import json
import os
import pickle
import subprocess
import sys
import tempfile
from typing import Optional

import numpy as np

_MAX_FRAMES: dict[int, int] = {224: 40, 512: 40, 768: 40}


_WORKER_SCRIPT = os.path.join(os.path.dirname(__file__), "_fast3r_worker.py")
# _WORKER_SCRIPT = os.path.join(os.path.dirname(__file__), "_vggt_worker.py")

_worker: Optional[subprocess.Popen] = None


def _get_worker() -> subprocess.Popen:
    """Return the running worker, starting (or restarting) it if needed."""
    global _worker
    if _worker is not None and _worker.poll() is not None:
        _worker = None
    if _worker is None:
        env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
        print("[Reconstruction] Starting Fast3R worker process...")
        _worker = subprocess.Popen(
            [sys.executable, _WORKER_SCRIPT],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        line = _worker.stdout.readline().strip()
        if line.startswith("ERR:"):
            _worker.kill()
            _worker = None
            raise RuntimeError(line[4:])
        if line != "READY":
            _worker.kill()
            _worker = None
            raise RuntimeError(f"Fast3R worker failed to start: {line!r}")
        print("[Reconstruction] Fast3R worker ready.")

    return _worker


def reconstruct(
    image_paths: list[str],
    image_size: int = 224,
    max_frames: int | None = None,
    return_path: bool = False,
):
    global _worker

    safe_cap = _MAX_FRAMES.get(image_size, 30)
    requested = max_frames if max_frames is not None else safe_cap
    if requested > safe_cap:
        print(f"[Reconstruction] WARNING: requested {requested} frames "
              f"at size={image_size} exceeds safe limit {safe_cap}. "
              f"Clipping to {safe_cap} to avoid CUDA OOM. "
              f"For more frames lower the quality (size=224 allows 30).")
        cap = safe_cap
    else:
        cap = requested

    paths = image_paths[:cap]
    if len(paths) < len(image_paths):
        print(f"[Reconstruction] Using {len(paths)}/{len(image_paths)} frames at size {image_size}.")

    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        out_file = f.name

    keep_file = False  # set to True if we successfully return out_file to caller
    try:
        worker = _get_worker()

        job = json.dumps({"paths": paths, "image_size": image_size, "output_file": out_file})
        worker.stdin.write(job + "\n")
        worker.stdin.flush()

        response = worker.stdout.readline().strip()

        if response == "OK":
            if return_path:
                keep_file = True
                return out_file
            with open(out_file, "rb") as f:
                payload = pickle.load(f)
            if isinstance(payload, dict):
                return payload["pts3d_list"], payload["colors_list"]
            return payload

        worker_exit = _worker.poll() if _worker is not None else None
        likely_oom = (
            response.startswith("OOM")
            or (response == "" and worker_exit is not None and worker_exit != 0)
        )

        if likely_oom:
            _worker = None          # process already exited; next call restarts it
            free_gb = _free_vram_gb()
            raise RuntimeError(
                f"GPU out of memory (size={image_size}, frames={len(paths)}). "
                f"Free VRAM after cleanup: {free_gb:.1f} GB. "
                f"Try lowering reconstruction quality or reducing the frame count. "
                f"Worker was reset — next call will reload Fast3R (~10 s)."
            )

        if response.startswith("ERR:"):
            raise RuntimeError(response[4:])

        raise RuntimeError(
            f"Worker error (empty/unknown response, exit code={worker_exit!r}). "
            f"Response was: {response!r}. "
            f"Check the webapp console output above for the actual error from "
            f"the Fast3R worker — most likely CUDA OOM."
        )

    except BrokenPipeError:
        _worker = None
        raise RuntimeError("Worker process died unexpectedly. Retry to restart it.")

    finally:
        if not keep_file:
            try:
                os.unlink(out_file)
            except OSError:
                pass


def _free_vram_gb() -> float:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.mem_get_info()[0] / 1024 ** 3
    except Exception:
        pass
    return 0.0


def kill_worker(wait_timeout: float = 5.0) -> None:
    global _worker
    if _worker is None:
        return
    try:
        if _worker.stdin is not None:
            try:
                _worker.stdin.close()
            except Exception:
                pass
        try:
            _worker.wait(timeout=wait_timeout)
        except subprocess.TimeoutExpired:
            _worker.kill()
            try:
                _worker.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass
    finally:
        _worker = None
        print("[Reconstruction] Fast3R worker terminated, GPU+RAM released.")
