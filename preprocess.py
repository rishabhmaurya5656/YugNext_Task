from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

GRID = 8            # the dataset uses 8 x 8 images
WORK = 96           # internal working resolution (multiple of 8 -> exact 12x12 blocks)
TARGET_INK = 0.30   # mean intensity of the training images (measured on the dataset)


def _downsample(work: Image.Image) -> np.ndarray:
    """96x96 -> 8x8 by area averaging, then scale so the brightest pixel is 1.0."""
    arr = np.asarray(work.resize((GRID, GRID), Image.BOX), dtype=np.float32)
    peak = arr.max()
    return arr / peak if peak > 0 else arr


def preprocess_image(img: Image.Image, target_ink: float = TARGET_INK, allow_erosion: bool = True):
    gray = np.asarray(img.convert("L"), dtype=np.float32)

    # 1. Ink must be bright on dark. If the border is bright (black ink on white paper), invert.
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.median(border) > 127:
        gray = 255.0 - gray

    # 2. Noise removal: ignore very faint pixels
    gray = gray - gray.min()
    peak = gray.max()
    if peak < 30:  # practically blank image
        return None
    gray[gray < 0.2 * peak] = 0.0

    # 3. Crop to bounding box of the stroke
    ys, xs = np.nonzero(gray)
    if len(ys) == 0:
        return None
    crop = gray[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = crop.shape

    # 4. Centre in a square: the longest side fills the frame, like in the dataset
    side = max(h, w)
    square = np.zeros((side, side), dtype=np.float32)
    top, left = (side - h) // 2, (side - w) // 2
    square[top: top + h, left: left + w] = crop
    resample = Image.BICUBIC if side < WORK else Image.BOX
    work = Image.fromarray(square.astype(np.uint8)).resize((WORK, WORK), resample)

    # 5 + 6. Stroke-width normalisation: try thinning (erosion) and thickening (dilation)
    # and keep the version whose 8x8 ink density is closest to the training data's.
    best = _downsample(work)
    best_gap = abs(best.mean() - target_ink)
    candidates = [work.filter(ImageFilter.MaxFilter(k)) for k in (3, 5, 7, 9, 11, 13, 15)]   # dilation
    if allow_erosion:
        candidates += [work.filter(ImageFilter.MinFilter(k)) for k in (3, 5, 7)]             # erosion
    for cand in candidates:
        grid = _downsample(cand)
        if grid.max() == 0:          # erosion wiped the stroke out
            continue
        gap = abs(grid.mean() - target_ink)
        if gap < best_gap:
            best, best_gap = grid, gap

    if best.max() == 0:
        return None
    return best.reshape(-1), best
