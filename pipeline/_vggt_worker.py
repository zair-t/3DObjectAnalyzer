import gc
import json
import os
import pickle
import sys
import warnings

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")

import numpy as np
import torch
from PIL import Image

def _send(msg: str):
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        _send(
            "ERR:CUDA is not available to PyTorch; refusing to run VGGT on CPU. "
            f"PyTorch CUDA build: {torch.version.cuda}. Check nvidia-smi and NVIDIA driver."
        )
        return
    _real_stdout, sys.stdout = sys.stdout, sys.stderr

    from vggt.models.vggt import VGGT
    model = VGGT.from_pretrained("/home/zair/Desktop/Diploma/PP/weights/vggt").to(device).eval()

    sys.stdout = _real_stdout
    _send("READY")

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        job = json.loads(raw)
        paths      = job["paths"]
        image_size = job["image_size"]
        out_file   = job["output_file"]

        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        try:
            patch_size = 14
            adj_size = round(image_size / patch_size) * patch_size
            if adj_size != image_size:
                print(f"VGGT worker: adjusting image size from {image_size} to {adj_size} (multiple of {patch_size})", file=sys.stderr)
            
            images_tensors = []
            color_arrays = []
            for p in paths:
                img = Image.open(p).convert("RGB")
                img_resized = img.resize((adj_size, adj_size), Image.BILINEAR)
                tensor = torch.from_numpy(np.array(img_resized)).permute(2,0,1).float() / 255.0
                images_tensors.append(tensor)
                color_arrays.append(np.array(img_resized))

            batch = torch.stack(images_tensors).to(device)

            with torch.no_grad():
                predictions = model(batch)

            world_points = predictions["world_points"]
            if world_points.dim() == 5:
                world_points = world_points.squeeze(0)

            pts3d_list = [world_points[i].cpu().numpy() for i in range(world_points.shape[0])]
            colors_list = color_arrays
            with open(out_file, "wb") as f:
                pickle.dump((pts3d_list, colors_list), f)

            _send("OK")
        except torch.cuda.OutOfMemoryError as e:
            _send(f"OOM:{str(e)[:300]}")
            sys.exit(1)
        except Exception as e:
            _send(f"ERR:{e}")

if __name__ == "__main__":
    main()
