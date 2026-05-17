import gc
import hashlib
import json
import os
import pickle
import sys
import warnings

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore")

import numpy as np
import torch


FAST3R_MODEL_ID = "jedyang97/Fast3R_ViT_Large_512"
# FAST3R_MODEL_ID = "jedyang97/Fast3R_ViT_Base_512"


def _sha1_file(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _send(msg: str):
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        _send(
            "ERR:CUDA is not available to PyTorch; refusing to run Fast3R on CPU. "
            f"PyTorch CUDA build: {torch.version.cuda}. Check nvidia-smi and NVIDIA driver."
        )
        return

    _real_stdout, sys.stdout = sys.stdout, sys.stderr

    from fast3r.utils.checkpoint_utils import load_model
    model, lit_module = load_model(FAST3R_MODEL_ID, device)
    model.eval()
    lit_module.eval()

    from fast3r.dust3r.inference_multiview import inference
    from fast3r.dust3r.utils.image import load_images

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
            imgs  = load_images(paths, size=image_size, verbose=False)
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

            _stdout, sys.stdout = sys.stdout, sys.stderr
            with torch.no_grad():
                output_dict, _ = inference(
                    imgs, model, device,
                    dtype=dtype, verbose=False, profiling=True,
                )
            sys.stdout = _stdout

            for pred in output_dict["preds"]:
                for k, v in pred.items():
                    if isinstance(v, torch.Tensor):
                        pred[k] = v.cpu()
            for view in output_dict["views"]:
                for k, v in view.items():
                    if isinstance(v, torch.Tensor):
                        view[k] = v.cpu()

            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            lit_module.align_local_pts3d_to_global(
                preds=output_dict["preds"],
                views=output_dict["views"],
                min_conf_thr_percentile=10,
            )

            pts3d_list, colors_list, processed_shapes = [], [], []
            for pred, view in zip(output_dict["preds"], output_dict["views"]):
                if "pts3d_local_aligned_to_global" in pred:
                    pts3d = pred["pts3d_local_aligned_to_global"][0].numpy()
                else:
                    pts3d = pred["pts3d_in_other_view"][0].numpy()
                img_t   = view["img"][0].permute(1, 2, 0).numpy()
                img_rgb = np.clip((img_t + 1) * 127.5, 0, 255).astype(np.uint8)
                pts3d_list.append(pts3d)
                colors_list.append(img_rgb)
                processed_shapes.append(tuple(int(x) for x in pts3d.shape[:2]))

            with open(out_file, "wb") as f:
                pickle.dump(
                    {
                        "pts3d_list": pts3d_list,
                        "colors_list": colors_list,
                        "meta": {
                            "format_version": 2,
                            "model": FAST3R_MODEL_ID,
                            "image_size": int(image_size),
                            "paths": list(paths),
                            "basenames": [os.path.basename(p) for p in paths],
                            "sha1": [_sha1_file(p) for p in paths],
                            "processed_shapes_hw": processed_shapes,
                        },
                    },
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

            _send("OK")

            del imgs, output_dict, pts3d_list, colors_list
            gc.collect()
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

        except torch.cuda.OutOfMemoryError as e:
            try:
                del imgs, output_dict
            except UnboundLocalError:
                pass
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _send(f"OOM:{str(e)[:300]}")
            sys.exit(1)

        except Exception as e:
            try:
                del imgs, output_dict
            except UnboundLocalError:
                pass
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _send(f"ERR:{e}")


if __name__ == "__main__":
    main()
