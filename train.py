from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import ndimage
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

# newer scikit-learn versions announce a future change to SVC(probability=True); harmless here
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

SEED = 42
LOG: list[str] = []


def log(msg: str = "") -> None:
    print(msg)
    LOG.append(msg)


# helpers
def _affine(imgs: np.ndarray, rot: float = 0.0, shear: float = 0.0, sx: float = 1.0) -> np.ndarray:
    """Rotate (degrees) / shear / stretch-horizontally every 8x8 image around its centre."""
    centre = np.array([3.5, 3.5])
    a = np.deg2rad(rot)
    M = (np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
         @ np.array([[1.0, shear], [0.0, 1.0]]) @ np.diag([1.0, sx]))
    inv = np.linalg.inv(M)
    offset = centre - inv @ centre
    return np.stack([ndimage.affine_transform(im, inv, offset=offset, order=1, mode="constant") for im in imgs])


def augment(X: np.ndarray, y: np.ndarray):
    """
    Data augmentation. Every training image is also added as:
      * 4 copies shifted by 1 pixel (up / down / left / right)
      * 2 copies rotated by -10 / +10 degrees
      * 2 copies sheared by -0.25 / +0.25 (slanted writing)
      * 2 copies stretched horizontally by x0.8 / x1.2 (narrow / wide writing)
    -> 11x more training images. Makes the model tolerant to the position, slant and
    width differences between people (and between a mouse and a pen).
    """
    imgs = X.reshape(-1, 8, 8)
    Xs, ys = [X], [y]
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = np.stack([ndimage.shift(im, (dy, dx), mode="constant", cval=0.0) for im in imgs])
        Xs.append(shifted.reshape(len(X), -1)); ys.append(y)
    variants = [dict(rot=-10), dict(rot=10), dict(shear=-0.25), dict(shear=0.25), dict(sx=0.8), dict(sx=1.2)]
    for kw in variants:
        Xs.append(_affine(imgs, **kw).reshape(len(X), -1)); ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def random_shift(X: np.ndarray, seed: int) -> np.ndarray:
    """Randomly shift every image by -1/0/+1 pixel (used as a robustness test set)."""
    rng = np.random.default_rng(seed)
    out = []
    for im in X.reshape(-1, 8, 8):
        dy, dx = rng.integers(-1, 2, size=2)
        out.append(ndimage.shift(im, (dy, dx), mode="constant", cval=0.0).reshape(-1))
    return np.array(out)


# data
def main() -> None:
    log("=" * 70)
    log("HANDWRITTEN DIGIT RECOGNITION - TRAINING PIPELINE")
    log("=" * 70)

    digits = load_digits()
    X = digits.data / 16.0  # pixel values 0..16 -> 0..1
    y = digits.target
    log(f"Dataset: {X.shape[0]} images, {X.shape[1]} features (8x8 pixels), {len(np.unique(y))} classes")
    log("Samples per class: " + ", ".join(f"{int(c)}: {int(n)}" for c, n in zip(*np.unique(y, return_counts=True))))

    # ---- figure 1: sample images
    fig, axes = plt.subplots(2, 10, figsize=(12, 3.2))
    for d, ax in enumerate(axes[0]):
        ax.imshow(digits.images[np.where(y == d)[0][0]], cmap="gray_r")
        ax.set_title(str(d), fontsize=11)
        ax.axis("off")
    for i, ax in enumerate(axes[1]):
        ax.imshow(digits.images[np.where(y == i)[0][5]], cmap="gray_r")
        ax.axis("off")
    fig.suptitle("Sample images from the dataset (8x8 pixels, upscaled)", fontsize=13)
    fig.tight_layout()
    fig.savefig(RESULTS / "01_sample_digits.png", dpi=150)
    plt.close(fig)

    # ---- figure 2: class distribution
    fig, ax = plt.subplots(figsize=(7, 3.6))
    counts = np.bincount(y)
    ax.bar(range(10), counts, color="#3b6ea5")
    for i, c in enumerate(counts):
        ax.text(i, c + 2, str(c), ha="center", fontsize=9)
    ax.set_xticks(range(10))
    ax.set_xlabel("Digit class")
    ax.set_ylabel("Number of images")
    ax.set_title("Class distribution (balanced dataset)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "02_class_distribution.png", dpi=150)
    plt.close(fig)

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    log(f"\nTrain/test split (stratified 80/20): {len(X_train)} train, {len(X_test)} test")

    # compare models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "K-Nearest Neighbors (k=3)": KNeighborsClassifier(n_neighbors=3),
        "Random Forest (200 trees)": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        "Neural Network (MLP 128)": MLPClassifier(hidden_layer_sizes=(128,), max_iter=500, random_state=SEED),
        "SVM (RBF, default)": SVC(kernel="rbf", gamma="scale", random_state=SEED),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    log("\n--- Model comparison (5-fold cross-validation on training set + held-out test) ---")
    comparison = {}
    for name, model in models.items():
        t0 = time.time()
        scores = cross_val_score(model, X_train, y_train, cv=cv, n_jobs=-1)
        model.fit(X_train, y_train)
        test_acc = accuracy_score(y_test, model.predict(X_test))
        comparison[name] = {
            "cv_mean": float(scores.mean()),
            "cv_std": float(scores.std()),
            "test_accuracy": float(test_acc),
        }
        log(f"{name:<28} CV = {scores.mean():.4f} (+/- {scores.std():.4f})   Test = {test_acc:.4f}   [{time.time() - t0:.1f}s]")

    # hyper-parameter tuning
    log("\n--- Hyper-parameter tuning: SVM with GridSearchCV ---")
    grid = GridSearchCV(
        SVC(kernel="rbf", random_state=SEED),
        param_grid={"C": [1, 10, 100], "gamma": [0.005, 0.01, 0.02, 0.05]},
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best = grid.best_params_
    log(f"Best parameters: {best}   (CV accuracy = {grid.best_score_:.4f})")
    tuned_acc = accuracy_score(y_test, grid.best_estimator_.predict(X_test))
    comparison["SVM (RBF, tuned)"] = {
        "cv_mean": float(grid.best_score_),
        "cv_std": float(grid.cv_results_["std_test_score"][grid.best_index_]),
        "test_accuracy": float(tuned_acc),
    }
    log(f"Tuned SVM test accuracy: {tuned_acc:.4f}")

    # augmentation experiment
    log("\n--- Data augmentation experiment (shift, rotation, shear, width) ---")
    X_aug, y_aug = augment(X_train, y_train)
    log(f"Training set grows from {len(X_train)} to {len(X_aug)} images")
    X_test_shifted = random_shift(X_test, seed=SEED)

    plain = SVC(kernel="rbf", probability=True, random_state=SEED, **best).fit(X_train, y_train)
    augmented = SVC(kernel="rbf", probability=True, random_state=SEED, **best).fit(X_aug, y_aug)

    aug_results = {
        "plain_on_clean_test": float(accuracy_score(y_test, plain.predict(X_test))),
        "plain_on_shifted_test": float(accuracy_score(y_test, plain.predict(X_test_shifted))),
        "augmented_on_clean_test": float(accuracy_score(y_test, augmented.predict(X_test))),
        "augmented_on_shifted_test": float(accuracy_score(y_test, augmented.predict(X_test_shifted))),
    }
    log(f"Without augmentation : clean test = {aug_results['plain_on_clean_test']:.4f} | shifted test = {aug_results['plain_on_shifted_test']:.4f}")
    log(f"With augmentation    : clean test = {aug_results['augmented_on_clean_test']:.4f} | shifted test = {aug_results['augmented_on_shifted_test']:.4f}")

    # Deploy the augmented model: it is far more tolerant to off-centre hand-drawn input.
    final = augmented
    y_pred = final.predict(X_test)
    final_acc = accuracy_score(y_test, y_pred)

    # final evaluation
    log("\n--- Final model: SVM (RBF) + geometric augmentation ---")
    log(f"Test accuracy: {final_acc:.4f}  ({int(round(final_acc * len(y_test)))}/{len(y_test)} correct)")
    report_txt = classification_report(y_test, y_pred, digits=3)
    log("\nClassification report:\n" + report_txt)
    (RESULTS / "classification_report.txt").write_text(report_txt)

    # confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=range(10), yticklabels=range(10))
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.set_title(f"Confusion matrix - final model (test accuracy {final_acc:.2%})")
    fig.tight_layout()
    fig.savefig(RESULTS / "04_confusion_matrix.png", dpi=150)
    plt.close(fig)

    # model comparison chart
    order = sorted(comparison, key=lambda k: comparison[k]["test_accuracy"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ypos = np.arange(len(order))
    ax.barh(ypos - 0.2, [comparison[k]["cv_mean"] for k in order], 0.38, label="5-fold CV accuracy", color="#9bb8d3")
    ax.barh(ypos + 0.2, [comparison[k]["test_accuracy"] for k in order], 0.38, label="Test accuracy", color="#1f4e79")
    for i, k in enumerate(order):
        ax.text(comparison[k]["test_accuracy"] + 0.002, i + 0.2, f"{comparison[k]['test_accuracy']:.3f}", va="center", fontsize=8)
    ax.set_yticks(ypos)
    ax.set_yticklabels(order)
    ax.set_xlim(0.9, 1.01)
    ax.set_xlabel("Accuracy")
    ax.set_title("Model comparison")
    ax.legend(loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "03_model_comparison.png", dpi=150)
    plt.close(fig)

    # misclassified examples
    wrong = np.where(y_pred != y_test)[0]
    if len(wrong):
        n = min(10, len(wrong))
        fig, axes = plt.subplots(1, n, figsize=(max(4.0, 1.35 * n), 2.6), squeeze=False)
        for ax, idx in zip(axes[0], wrong[:n]):
            ax.imshow(X_test[idx].reshape(8, 8), cmap="gray_r")
            ax.set_title(f"true {y_test[idx]}\npred {y_pred[idx]}", fontsize=8)
            ax.axis("off")
        fig.suptitle("Misclassified test images", fontsize=10)
        fig.tight_layout()
        fig.savefig(RESULTS / "05_misclassified.png", dpi=150)
        plt.close(fig)

    # save
    joblib.dump(final, MODELS / "digit_model.joblib")
    log(f"\nModel saved -> {MODELS / 'digit_model.joblib'}")

    metrics = {
        "dataset": {"name": "UCI Optical Recognition of Handwritten Digits (sklearn load_digits)",
                    "samples": int(X.shape[0]), "features": int(X.shape[1]), "classes": 10,
                    "train_size": int(len(X_train)), "test_size": int(len(X_test))},
        "model_comparison": comparison,
        "best_svm_params": {k: float(v) for k, v in best.items()},
        "augmentation_experiment": aug_results,
        "final_model": {"type": "SVC (RBF) + geometric augmentation (11x data)",
                        "test_accuracy": float(final_acc),
                        "misclassified": int(len(wrong))},
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS / "training_log.txt").write_text("\n".join(LOG))
    log("Figures + metrics written to ./results/")


if __name__ == "__main__":
    main()
