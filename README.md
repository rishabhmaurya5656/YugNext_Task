# Handwritten Digit Recognition - Draw & Predict

A machine-learning web application: draw a digit (0-9) with the mouse or finger and a
trained SVM classifier recognises it live, showing per-class probabilities and the 8x8
image the model actually sees.

**This is a real ML implementation** (models trained locally with scikit-learn).
**No external AI API is used.**

## Quick start

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python train.py                   # trains + evaluates, writes ./models and ./results
python app.py                     # open http://127.0.0.1:5000 and draw a digit
```

Other scripts

| Command | What it does |
|---|---|
| `python predict.py digit.png` | Predict from an image file (CLI) |
| `python demo_simulated_canvas.py` | Pipeline sanity checks + figures 06/07 |
| `python make_report.py` | Rebuilds `Report.pdf` from `results/` |

## Project structure

```
train.py                  data -> model comparison -> tuning -> augmentation -> evaluation -> save
preprocess.py             canvas/photo -> 8x8 model input (crop, centre, stroke normalisation)
app.py                    Flask backend  (/ and /predict)
templates/index.html      drawing canvas + live probability bars
predict.py                command-line prediction
demo_simulated_canvas.py  end-to-end pipeline tests
make_report.py            generates the PDF report
models/digit_model.joblib trained model
results/                  figures, metrics.json, logs, screenshots
```

## Dataset

UCI *Optical Recognition of Handwritten Digits* (Alpaydin & Kaynak), 1,797 images of
8x8 pixels from 43 writers, 10 balanced classes. Loaded with
`sklearn.datasets.load_digits()` (bundled with scikit-learn, no download needed).
Source: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits

## ML concepts used

Supervised multi-class classification, stratified train/test split, k-fold
cross-validation, model comparison, hyper-parameter tuning (GridSearchCV), RBF-kernel SVM,
data augmentation, confusion matrix / precision / recall / F1, domain-shift handling
through preprocessing.

## Screenshots for the report

`results/screenshots/` already contains screenshots of the running app. To replace them with
your own: run `python app.py`, draw digits in the browser, take screenshots, save them there
as `01_app_empty.png`, `02_app_draw_0.png`, ... and re-run `python make_report.py`.
(Optional automation: `capture_screenshots.py`, needs `pip install playwright`.)

## Honest limitations

Test accuracy (99.7%) is measured on the UCI 8x8 dataset. Real mouse-drawn digits can score
lower because the dataset is small and low-resolution; the app shows confidence so uncertain
predictions are visible. Future work: CNN on MNIST.
