import base64
from io import BytesIO
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request
from PIL import Image

from preprocess import preprocess_image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "digit_model.joblib"

app = Flask(__name__)
_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Model not found - run `python train.py` first.")
        _model = joblib.load(MODEL_PATH)
    return _model


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    data_url = payload.get("image", "")
    if "," not in data_url:
        return jsonify(error="No image received."), 400

    try:
        img = Image.open(BytesIO(base64.b64decode(data_url.split(",", 1)[1])))
        if img.mode in ("RGBA", "LA"):  # flatten transparency onto black
            bg = Image.new("RGB", img.size, (0, 0, 0))
            bg.paste(img, mask=img.getchannel("A"))
            img = bg
    except Exception:
        return jsonify(error="Could not read the image."), 400

    result = preprocess_image(img)
    if result is None:
        return jsonify(error="Please draw a digit first."), 400
    features, grid = result

    probs = get_model().predict_proba(features.reshape(1, -1))[0]
    digit = int(probs.argmax())
    return jsonify(
        digit=digit,
        confidence=float(probs[digit]),
        probabilities=[float(p) for p in probs],
        model_input=grid.round(3).tolist(),  # the 8x8 image the model actually sees
    )


if __name__ == "__main__":
    get_model()  # fail early with a clear message if the model is missing
    app.run(host="127.0.0.1", port=5000, debug=False)
