from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from preprocess import preprocess_image

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# Fonts shipped with matplotlib -> available on every machine
FONT_SPECS = [
    dict(family="DejaVu Sans", weight="normal"),
    dict(family="DejaVu Sans", weight="bold"),
    dict(family="DejaVu Serif", weight="normal"),
    dict(family="DejaVu Serif", weight="bold"),
    dict(family="DejaVu Sans Mono", weight="bold"),
]
FONT_FILES = [font_manager.findfont(font_manager.FontProperties(**s)) for s in FONT_SPECS]

rng = np.random.default_rng(7)


def draw_digit(d: int) -> Image.Image:
    """Render digit d like a (neat) canvas drawing: white on black, 280x280."""
    size = int(rng.integers(150, 230))
    font = ImageFont.truetype(FONT_FILES[int(rng.integers(len(FONT_FILES)))], size)
    tile = Image.new("L", (400, 400), 0)
    ImageDraw.Draw(tile).text((200, 200), str(d), fill=255, font=font, anchor="mm",
                              stroke_width=int(rng.integers(0, 5)), stroke_fill=255)
    tile = tile.rotate(float(rng.uniform(-12, 12)), resample=Image.BICUBIC)
    tile = tile.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.5, 2.0))))
    # random placement on the 280x280 canvas
    canvas = Image.new("L", (280, 280), 0)
    dx, dy = (int(v) for v in rng.integers(-25, 26, size=2))
    canvas.paste(tile.crop((60, 60, 340, 340)), (dx, dy))
    return canvas


def roundtrip_test(model) -> tuple[int, int]:
   
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    d = load_digits()
    _, X_te, _, y_te = train_test_split(d.data / 16.0, d.target, test_size=0.2,
                                        stratify=d.target, random_state=42)  # same split as train.py
    local = np.random.default_rng(1)
    correct = 0
    for vec, label in zip(X_te, y_te):
        small = Image.fromarray((vec.reshape(8, 8) * 255).astype(np.uint8))
        s = int(local.integers(140, 230))
        canvas = Image.new("L", (280, 280), 0)
        canvas.paste(small.resize((s, s), Image.BICUBIC),
                     (int(local.integers(0, 280 - s + 1)), int(local.integers(0, 280 - s + 1))))
        feats, _ = preprocess_image(canvas)
        correct += int(model.predict(feats.reshape(1, -1))[0]) == label
    return correct, len(y_te)


def main() -> None:
    model = joblib.load(ROOT / "models" / "digit_model.joblib")

    rt_correct, rt_total = roundtrip_test(model)
    print(f"Round-trip test (held-out dataset images on a 280x280 canvas): "
          f"{rt_correct}/{rt_total} correct ({rt_correct / rt_total:.1%})")

    n_per_digit = 40
    correct = 0
    total = 0
    per_digit = {d: 0 for d in range(10)}
    for d in range(10):
        for _ in range(n_per_digit):
            res = preprocess_image(draw_digit(d))
            pred = int(model.predict(res[0].reshape(1, -1))[0])
            correct += pred == d
            per_digit[d] += pred == d
            total += 1
    acc = correct / total
    print(f"Simulated-canvas pipeline test: {correct}/{total} correct ({acc:.1%})")
    print("Per digit:", {d: f"{per_digit[d]}/{n_per_digit}" for d in per_digit})

    # ---- visual: canvas -> 8x8 model input -> prediction
    fig, axes = plt.subplots(3, 10, figsize=(14, 5.2))
    for d in range(10):
        canvas = draw_digit(d)
        feats, grid = preprocess_image(canvas)
        probs = model.predict_proba(feats.reshape(1, -1))[0]
        pred = int(probs.argmax())
        axes[0, d].imshow(canvas, cmap="gray")
        axes[0, d].set_title(f"drawn: {d}", fontsize=9)
        axes[1, d].imshow(grid, cmap="gray")
        axes[2, d].text(0.5, 0.55, str(pred), ha="center", va="center", fontsize=30,
                        color="#1b7f4b" if pred == d else "#b3261e", fontweight="bold")
        axes[2, d].text(0.5, 0.12, f"{probs[pred]:.0%}", ha="center", fontsize=9)
        axes[2, d].set_xlim(0, 1); axes[2, d].set_ylim(0, 1)
        for r in range(3):
            axes[r, d].set_xticks([]); axes[r, d].set_yticks([])
    axes[0, 0].set_ylabel("280x280\ncanvas", fontsize=9)
    axes[1, 0].set_ylabel("8x8 model\ninput", fontsize=9)
    axes[2, 0].set_ylabel("prediction\n+ confidence", fontsize=9)
    fig.suptitle(f"Web-app pipeline on simulated canvas input ({acc:.1%} over {total} samples)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULTS / "06_canvas_pipeline_demo.png", dpi=150)
    plt.close(fig)

    # ---- visual: preprocessing steps for one digit
    img = draw_digit(7)
    feats, grid = preprocess_image(img)
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 3))
    axes[0].imshow(img, cmap="gray"); axes[0].set_title("1. Raw canvas (280x280)", fontsize=9)
    arr = np.asarray(img, dtype=np.float32)
    ys, xs = np.nonzero(arr > 0.2 * arr.max())
    axes[1].imshow(arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1], cmap="gray")
    axes[1].set_title("2. Cropped to bounding box", fontsize=9)
    axes[2].imshow(grid, cmap="gray"); axes[2].set_title("3. Padded, resized to 8x8", fontsize=9)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "07_preprocessing_steps.png", dpi=150)
    plt.close(fig)

    (RESULTS / "canvas_pipeline_test.txt").write_text(
        "1) Round-trip test: held-out dataset images placed on a 280x280 canvas\n"
        f"   {rt_correct}/{rt_total} correct ({rt_correct / rt_total:.1%})\n\n"
        "2) Rendered-font canvas test (computer fonts, NOT real handwriting - harsher style gap)\n"
        f"   {correct}/{total} correct ({acc:.1%})\n"
        "   Per digit: " + ", ".join(f"{d}: {per_digit[d]}/{n_per_digit}" for d in per_digit) + "\n")


if __name__ == "__main__":
    main()
