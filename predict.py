import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

from preprocess import preprocess_image

MODEL_PATH = Path(__file__).resolve().parent / "models" / "digit_model.joblib"


def main() -> int:
    parser = argparse.ArgumentParser(description="Recognise a handwritten digit from an image.")
    parser.add_argument("image", help="path to an image file (png/jpg/...)")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        print("Model not found. Run  python train.py  first.")
        return 1

    result = preprocess_image(Image.open(args.image))
    if result is None:
        print("No digit found in the image (it looks blank).")
        return 1
    features, grid = result

    model = joblib.load(MODEL_PATH)
    probs = model.predict_proba(features.reshape(1, -1))[0]
    order = np.argsort(probs)[::-1]

    print(f"\nPredicted digit : {order[0]}   (confidence {probs[order[0]]:.1%})")
    print("Top 3 candidates: " + ", ".join(f"{d} ({probs[d]:.1%})" for d in order[:3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
