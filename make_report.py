import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)


STUDENT_NAME = "RISHABH"
COLLEGE = "MANIT BHOPAL"
SCHOLAR_NO = "26113011121"

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
S = R / "screenshots"
M = json.loads((R / "metrics.json").read_text())
cmp_ = M["model_comparison"]
aug = M["augmentation_experiment"]
final_acc = M["final_model"]["test_accuracy"]

ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, textColor=colors.HexColor("#1f4e79"), spaceBefore=10, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, textColor=colors.HexColor("#1f4e79"), spaceBefore=8, spaceAfter=4)
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=10, leading=14, spaceAfter=5)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8.5, textColor=colors.HexColor("#555555"), alignment=TA_CENTER, spaceAfter=10)
CODE = ParagraphStyle("CODE", parent=ss["Code"], fontSize=8, leading=10, backColor=colors.HexColor("#f3f4f6"), borderPadding=5)
TITLE = ParagraphStyle("T", parent=ss["Title"], fontSize=24, textColor=colors.HexColor("#1f4e79"))
W = A4[0] - 4 * cm


def img(path, width=W, caption=None):
    path = Path(path)
    w, h = PILImage.open(path).size
    out = [Image(str(path), width=width, height=width * h / w)]
    if caption:
        out.append(Paragraph(caption, CAP))
    return out


def P(t, style=B):
    return Paragraph(t, style)


def table(rows, widths, header=True):
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c8ced6")), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f4e79")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white)]
    t.setStyle(TableStyle(st))
    return t


def cell(t):
    return Paragraph(t, ParagraphStyle("c", parent=B, fontSize=8.5, leading=11, spaceAfter=0))


def hcell(t):
    return Paragraph(f"<font color='white'><b>{t}</b></font>", ParagraphStyle("h", parent=B, fontSize=8.5, spaceAfter=0))


story = []
# cover
story += [Spacer(1, 3 * cm), P("Handwritten Digit Recognition", TITLE),
          P("<para alignment='center'>Task 2 - Creative AI/ML Application<br/>YugNext Internship Recruitment</para>", B),
          Spacer(1, 1 * cm)]
story += img(S / "03_app_draw_3.png" if (S / "03_app_draw_3.png").exists() else S / "04_app_draw_3.png", W * 0.9)
story += [Spacer(1, 0.6 * cm),
          P(f"<para alignment='center'><b>{STUDENT_NAME}</b><br/>{COLLEGE}<br/>{SCHOLAR_NO}</para>", B), PageBreak()]

# problem
story += [P("1. Problem Identification", H1),
          P("Reading handwritten digits is needed for cheque and form processing, exam-sheet marking, postal codes and "
            "data entry. Hand-writing differs in slant, width, stroke thickness and position, so hand-written "
            "rules such as 'a 1 is a vertical line' break quickly. The goal of this project is a system that "
            "<b>learns</b> to recognise digits from examples and can be used interactively through a browser."),
          P("2. Proposed Solution", H1),
          P("The project is a supervised multi-class classification system. A Support Vector Machine (RBF kernel) "
            "is trained on labelled 8x8 digit images. A preprocessing module converts whatever the user draws "
            "(a 280x280 canvas) into the same format as the training data, and a Flask web app shows the "
            "prediction, the probability of every class and the 8x8 image the model sees."),
          P("Pipeline", H2),
          Preformatted("Canvas drawing --> preprocess.py --> 64 features --> SVM --> digit + class probabilities\n"
                       "(280x280)        crop, centre,       (8x8 pixels,    (trained on\n"
                       "                 stroke-normalise     scaled 0..1)    UCI dataset)", CODE),
          P("3. Technology Stack", H1)]
story.append(table([
    [hcell("Component"), hcell("Technology"), hcell("Purpose")],
    [cell("Language"), cell("Python 3"), cell("Everything except the web page markup/JS")],
    [cell("ML"), cell("scikit-learn (SVC, KNN, RandomForest, MLP, LogisticRegression, GridSearchCV)"), cell("Model training, comparison, tuning, evaluation")],
    [cell("Numerics / images"), cell("NumPy, SciPy (ndimage), Pillow"), cell("Preprocessing and data augmentation")],
    [cell("Visualisation"), cell("Matplotlib, Seaborn"), cell("Charts, confusion matrix")],
    [cell("Web app"), cell("Flask + HTML5 canvas + JavaScript"), cell("Interactive drawing and live prediction")],
    [cell("Persistence"), cell("joblib"), cell("Save / load the trained model")],
], [3.2 * cm, 7 * cm, W - 10.2 * cm]))
story += [Spacer(1, 6), P("Actual ML implementation vs API-based AI", H2)]
story.append(table([
    [hcell("Part"), hcell("Type"), hcell("Detail")],
    [cell("SVM / KNN / Random Forest / MLP / Logistic Regression"), cell("<b>Real ML (trained locally)</b>"), cell("Fitted on the dataset by this code (train.py)")],
    [cell("Hyper-parameter search, augmentation, evaluation"), cell("<b>Real ML (implemented here)</b>"), cell("GridSearchCV, custom augmentation functions")],
    [cell("External AI API (OpenAI, Gemini, cloud vision ...)"), cell("<b>NOT used</b>"), cell("The project works fully offline")],
], [6 * cm, 4.3 * cm, W - 10.3 * cm]))
story += [P("4. Dataset", H1),
          P("<b>UCI Optical Recognition of Handwritten Digits</b> (E. Alpaydin, C. Kaynak), loaded through "
            "<font face='Courier'>sklearn.datasets.load_digits()</font>. 1,797 images of 8x8 pixels (values 0-16) from 43 "
            "writers, 10 almost perfectly balanced classes. Source: "
            "archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits. "
            f"Split: stratified 80/20 = {M['dataset']['train_size']} train / {M['dataset']['test_size']} test (seed 42).")]
story += img(R / "01_sample_digits.png", W, "Figure 1 - Sample images from the dataset")
story += img(R / "02_class_distribution.png", W * 0.6, "Figure 2 - Class distribution (balanced)")
story.append(PageBreak())

# implementation
story += [P("5. Implementation", H1),
          P("Step 1 - Model comparison", H2),
          P("Five classifiers were compared with 5-fold stratified cross-validation on the training set and then scored "
            "once on the untouched test set.")]
rows = [[hcell("Model"), hcell("CV accuracy"), hcell("Test accuracy")]]
for k, v in sorted(cmp_.items(), key=lambda kv: -kv[1]["test_accuracy"]):
    rows.append([cell(k), cell(f"{v['cv_mean']:.4f} +/- {v['cv_std']:.4f}"), cell(f"{v['test_accuracy']:.4f}")])
story.append(table(rows, [6.5 * cm, 4.5 * cm, W - 11 * cm]))
story += [Spacer(1, 6)] + img(R / "03_model_comparison.png", W * 0.85, "Figure 3 - Model comparison")
story += [P("Step 2 - Hyper-parameter tuning", H2),
          P(f"GridSearchCV over C in {{1, 10, 100}} and gamma in {{0.005, 0.01, 0.02, 0.05}} selected "
            f"<b>C = {M['best_svm_params']['C']:.0f}, gamma = {M['best_svm_params']['gamma']}</b>.")]
story += [P("Step 3 - Data augmentation (robustness)", H2),
          P("The dataset images are perfectly centred, but a person drawing on a canvas is not. Every training image was "
            "therefore also added shifted by 1 pixel (4 directions), rotated +/-10 degrees, sheared +/-0.25 and stretched "
            "horizontally x0.8 / x1.2, growing the training set from 1,437 to 15,807 images. "
            "On a test set whose images were randomly shifted by up to 1 pixel:")]
story.append(table([
    [hcell("Model"), hcell("Clean test"), hcell("Shifted test")],
    [cell("SVM without augmentation"), cell(f"{aug['plain_on_clean_test']:.3f}"), cell(f"{aug['plain_on_shifted_test']:.3f}")],
    [cell("SVM with augmentation (final model)"), cell(f"{aug['augmented_on_clean_test']:.3f}"), cell(f"{aug['augmented_on_shifted_test']:.3f}")],
], [8 * cm, 3.5 * cm, W - 11.5 * cm]))
story += [Spacer(1, 6),
          P("Step 4 - Preprocessing for canvas input (domain shift)", H2),
          P("Measuring the training images showed that every digit fills the full 8-pixel height and the strokes are thick "
            "(mean intensity about 0.30). <font face='Courier'>preprocess.py</font> reproduces this: grayscale and "
            "polarity check, noise removal, bounding-box crop, square centring, <b>stroke-width normalisation</b> "
            "(dilate/erode until ink density matches the training data) and area-averaged downsampling to 8x8.")]
story += img(R / "07_preprocessing_steps.png", W * 0.85, "Figure 4 - Preprocessing stages")
story.append(PageBreak())

# results
story += [P("6. Results", H1),
          P(f"The final model (SVM RBF + augmentation) scores <b>{final_acc:.2%}</b> on the held-out test set "
            f"({round(final_acc * M['dataset']['test_size'])}/{M['dataset']['test_size']} images correct).")]
story += img(R / "04_confusion_matrix.png", W * 0.7, "Figure 5 - Confusion matrix on the test set")
story += img(R / "05_misclassified.png", W * 0.6, "Figure 6 - The misclassified test image(s)")
story += [P("Working demonstration (live web application)", H2),
          P("The screenshots below were taken from the running Flask app. Digits were drawn on the canvas with simulated "
            "mouse strokes; the right panel shows the prediction, class probabilities and the 8x8 model input.")]
shots = sorted(S.glob("0*_app_*.png"))
for p in shots:
    label = "Empty application" if "empty" in p.name else f"Drawing the digit {p.stem.split('_')[-1]}"
    story += img(p, W * 0.78, f"Figure - {label}")
story.append(PageBreak())
story += [P("Canvas-pipeline checks", H2),
          P("Two sanity checks of the full canvas -> preprocessing -> model path (demo_simulated_canvas.py):"),
          P("<b>1. Round trip:</b> the 360 held-out dataset images were enlarged onto a 280x280 canvas at random size and "
            "position and passed through preprocessing: <b>359/360 correct (99.7%)</b>. This confirms that preprocessing "
            "reproduces the training format faithfully."),
          P("<b>2. Rendered fonts:</b> digits drawn with computer fonts (not human handwriting) scored <b>318/400 (79.5%)</b>. "
            "This is a deliberately harsh style-gap test; see the limitations below.")]
story += img(R / "06_canvas_pipeline_demo.png", W, "Figure - Canvas, 8x8 model input, prediction (green = correct, red = wrong)")

# limitations
story += [P("7. Limitations and Future Work", H1),
          P("The 99.7% figure is measured on images from the same 8x8 dataset. Real drawings on a canvas can score lower "
            "because the dataset is tiny (1,797 images, 43 writers) and low resolution, so the model has seen limited "
            "handwriting styles; rendered-font tests showed that some shapes (for example an '8' with closed loops) "
            "are recognised less reliably. The app therefore displays the confidence so that uncertain predictions are visible."),
          P("Future work: train a Convolutional Neural Network on the 70,000-image MNIST dataset (28x28) for higher "
            "robustness to real handwriting, collect user drawings to fine-tune the model, and add multi-digit recognition."),
          P("8. How to Run", H1),
          Preformatted("pip install -r requirements.txt\npython train.py     # trains, evaluates, saves model + figures\npython app.py       # open http://127.0.0.1:5000", CODE),
          P("9. Conclusion", H1),
          P("The project demonstrates the complete ML workflow - data exploration, model comparison with cross-validation, "
            "hyper-parameter tuning, augmentation, evaluation and deployment in an interactive application - using Python "
            "and scikit-learn, with all models trained locally and no external AI API.")]

doc = SimpleDocTemplate(str(ROOT / "Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Handwritten Digit Recognition - Task 2", author=STUDENT_NAME)
doc.build(story, onFirstPage=lambda c, d: None,
          onLaterPages=lambda c, d: (c.setFont("Helvetica", 8), c.setFillGray(0.5),
                                     c.drawCentredString(A4[0] / 2, 1 * cm, f"Handwritten Digit Recognition - page {d.page}")))
print("Report.pdf written")
