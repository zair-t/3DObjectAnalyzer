import os
import cv2
import subprocess
import tempfile
import numpy as np


def extract_frames(video_path: str, fps: float = 1.0, max_frames: int = 10) -> list[str]:
    out_dir = tempfile.mkdtemp(prefix="vid_frames_")

    if video_path.lower().endswith(".webm"):
        frames = _extract_ffmpeg(video_path, out_dir, fps)
    else:
        frames = _extract_opencv(video_path, out_dir, fps)

    if not frames:
        raise ValueError("Could not extract any frames from the video.")

    if len(frames) > max_frames:
        step = len(frames) / max_frames
        frames = [frames[int(i * step)] for i in range(max_frames)]

    return sorted(frames)


def _extract_ffmpeg(video_path: str, out_dir: str, fps: float) -> list[str]:
    pattern = os.path.join(out_dir, "frame_%04d.jpg")
    cmd = [
        "ffmpeg", "-i", video_path,
        "-vf", f"fps={fps}",
        "-q:v", "2",
        "-loglevel", "error",
        pattern,
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode != 0:
        print(f"[video] FFmpeg failed: {result.stderr.decode()[:200]}")
        return []
    return [
        os.path.join(out_dir, f)
        for f in sorted(os.listdir(out_dir))
        if f.startswith("frame_") and f.endswith(".jpg")
    ]


def _extract_opencv(video_path: str, out_dir: str, fps: float) -> list[str]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(1, int(round(video_fps / fps)))

    saved = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval == 0 and frame is not None and frame.size > 0:
            path = os.path.join(out_dir, f"frame_{frame_idx:06d}.jpg")
            cv2.imwrite(path, frame)
            saved.append(path)
        frame_idx += 1
        if frame_idx > 10_000:  # safety
            break

    cap.release()
    return saved


def video_info(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration"] = info["frames"] / info["fps"] if info["fps"] > 0 else 0
    cap.release()
    return info
