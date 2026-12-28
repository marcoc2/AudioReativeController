"""Depth maps for still pictures (for painting_flight_arc): Depth Anything V2 Large, on the CPU.

For each picture in a folder it writes ``<folder>/_depth/<name>.png``, an 8-bit map the size
of the picture (white near, black far, lightly blurred so a relief has no terraces), and
``<folder>/_depth/16bit/<name>.png`` with the full precision. About 20 s a picture.

The model and its code come from a ComfyUI install (comfyui_controlnet_aux); run this with
that install's Python, which has torch:

    F:/AppsCrucial/ComfyUI_phoenix3/python_embeded_cu130/python.exe -I tools/depth_maps.py input/lalasha
"""
import argparse
import sys
import time
from pathlib import Path

AUX = Path("F:/AppsCrucial/ComfyUI_phoenix3/ComfyUI/custom_nodes/comfyui_controlnet_aux/src")
CKPT = AUX.parent / "ckpts/depth-anything/Depth-Anything-V2-Large/depth_anything_v2_vitl.pth"
PICTURES = (".png", ".jpg", ".jpeg", ".webp")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folder", help="the folder of pictures")
    ap.add_argument("--size", type=int, default=756, help="the model's input (multiple of 14): more is finer, slower")
    ap.add_argument("--blur", type=float, default=1.2, help="pixels of blur on the 8-bit map")
    args = ap.parse_args()
    sys.path.insert(0, str(AUX))
    import cv2
    import numpy as np
    import torch
    from custom_controlnet_aux.depth_anything_v2.dpt import DepthAnythingV2

    torch.cuda.is_available = lambda: False      # the model picks its device by itself; the GPU stays free
    model = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
    model.load_state_dict(torch.load(CKPT, map_location="cpu"))
    model.eval()
    src = Path(args.folder)
    out = src / "_depth"
    (out / "16bit").mkdir(parents=True, exist_ok=True)
    for p in sorted(f for f in src.iterdir() if f.suffix.lower() in PICTURES):
        t0 = time.perf_counter()
        img = cv2.imread(str(p))
        with torch.no_grad():
            d = model.infer_image(img, input_size=args.size)
        d = (d - d.min()) / max(1e-6, float(d.max() - d.min()))
        cv2.imwrite(str(out / "16bit" / f"{p.stem}.png"), (d * 65535).astype(np.uint16))
        soft = cv2.GaussianBlur(d.astype(np.float32), (0, 0), args.blur) if args.blur > 0 else d
        cv2.imwrite(str(out / f"{p.stem}.png"), np.clip(soft * 255 + 0.5, 0, 255).astype(np.uint8))
        print(f"{p.name}: {img.shape[1]}x{img.shape[0]} in {time.perf_counter() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
