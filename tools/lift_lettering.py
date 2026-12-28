"""Lift the lettering off a picture: the letters alone on a clear ground, and the picture without them.

usage:
  python tools/lift_lettering.py input/as_vezes_eh_tarde/cover/ep2.png --box 150,908,780,1270 \\
      --ink 96,35,48 --ink 161,153,17@150,1076,620,1270 \\
      --lettering input/as_vezes_eh_tarde/title.png --clean input/as_vezes_eh_tarde/cover_clean/ep2.png

For a cover whose title is painted in a few flat inks: inside ``--box`` (x0,y0,x1,y1 in
pixels) every pixel within ``--reach`` of an ink's colour is lettering (an ink may have a
box of its own, when the paint has its colour elsewhere). The letters are
written with their own colours over transparency, cropped to their bounds, and the picture is
written with them painted out (the paint around them carried in, with the picture's own grain
put back over it), so that the title can be laid somewhere else.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def lettering_mask(picture: np.ndarray, box, inks, reach: float, speck: int) -> np.ndarray:
    """0..1, the picture's size: how much of each pixel is lettering. ``inks`` is
    [((r, g, b), its own box or None), ...]."""
    x0, y0, x1, y1 = box
    soft = cv2.GaussianBlur(picture.astype(np.float32), (0, 0), 1.3)[y0:y1, x0:x1]     # under the grain
    key = np.zeros(soft.shape[:2], np.float32)
    for ink, own in inks:
        d = np.linalg.norm(soft - np.asarray(ink, np.float32), axis=-1)
        k = np.clip((reach - d) / 15.0, 0.0, 1.0)
        if own:                                             # this ink's letters are only in its own box
            inside = np.zeros_like(k)
            inside[max(0, own[1] - y0): max(0, own[3] - y0), max(0, own[0] - x0): max(0, own[2] - x0)] = 1.0
            k *= inside
        # an ink's specks elsewhere in the paint are not letters
        n, labels, stats, _ = cv2.connectedComponentsWithStats((k > 0.5).astype(np.uint8), connectivity=8)
        keep = np.isin(labels, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= speck])
        keep = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0             # with their soft edges
        key = np.maximum(key, k * keep)
    mask = np.zeros(picture.shape[:2], np.float32)
    mask[y0:y1, x0:x1] = key
    return mask


def paint_out(picture: np.ndarray, mask: np.ndarray, seed: int = 0) -> np.ndarray:
    """The picture with the masked letters filled from the paint around them, grain and all."""
    hole = cv2.dilate((mask > 0.05).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    filled = cv2.inpaint(picture, hole, 7, cv2.INPAINT_TELEA).astype(np.float32)
    # the picture's grain, measured around the letters, over the smooth fill
    near = (cv2.dilate(hole, np.ones((61, 61), np.uint8)) > 0) & (hole == 0)
    grain = picture.astype(np.float32) - cv2.GaussianBlur(picture.astype(np.float32), (0, 0), 2.0)
    std = grain[near].std(0) if near.any() else np.zeros(3)
    noise = np.random.default_rng(seed).normal(0.0, 1.0, picture.shape[:2] + (1,)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 0.6)[..., None]
    noise /= noise.std() + 1e-6
    feather = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 2.0)[..., None]
    out = filled + noise * std * feather
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("picture")
    ap.add_argument("--box", required=True, help="where the lettering is: x0,y0,x1,y1 in pixels")
    ap.add_argument("--ink", action="append", required=True, help="a letter colour, r,g,b (one per ink); r,g,b@x0,y0,x1,y1 when its letters are only in a box "
                         "of their own (the same colour elsewhere in --box is paint)")
    ap.add_argument("--reach", type=float, default=45.0, help="how far from an ink a pixel may be (RGB distance)")
    ap.add_argument("--speck", type=int, default=40, help="a patch of ink smaller than this many pixels is not a letter")
    ap.add_argument("--pad", type=int, default=12, help="clear pixels left around the lettering")
    ap.add_argument("--lettering", required=True, help="the PNG to write the letters to (transparent ground)")
    ap.add_argument("--clean", required=True, help="where to write the picture without them")
    args = ap.parse_args()

    picture = cv2.imread(args.picture, cv2.IMREAD_COLOR)[..., ::-1].copy()                  # RGB
    box = [int(v) for v in args.box.split(",")]
    inks = []
    for ink in args.ink:
        colour, _, own = ink.partition("@")
        inks.append(([float(v) for v in colour.split(",")], [int(v) for v in own.split(",")] if own else None))
    mask = lettering_mask(picture, box, inks, args.reach, args.speck)
    ys, xs = np.nonzero(mask > 0.05)
    if not len(ys):
        raise SystemExit("no lettering found: check --box and --ink")
    h, w = mask.shape
    y0, y1 = max(0, ys.min() - args.pad), min(h, ys.max() + 1 + args.pad)
    x0, x1 = max(0, xs.min() - args.pad), min(w, xs.max() + 1 + args.pad)
    # the letters' own colour, carried a little past their edge so that no paint from around
    # them shows in the soft part of the mask
    core = (mask > 0.9).astype(np.uint8)
    colour = cv2.inpaint(picture, 1 - cv2.erode(core, np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)
    rgba = np.dstack([colour, (mask * 255).astype(np.uint8)])[y0:y1, x0:x1]
    for path in (args.lettering, args.clean):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.lettering, cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    # painted out with the bits of ink too small to pass for letters, which are theirs all the same
    cv2.imwrite(args.clean, paint_out(picture, lettering_mask(picture, box, inks, args.reach, 1))[..., ::-1])
    print(f"lettering: {x1 - x0}x{y1 - y0} at ({x0}, {y0}) -> {args.lettering}")
    print(f"picture without it -> {args.clean}")


if __name__ == "__main__":
    main()
