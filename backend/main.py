import io
import base64
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from unit1 import UNIT1_DATA, run_search
from unit2 import UNIT2_DATA, get_unit2_model
from unit3 import UNIT3_DATA, get_unit3_model
from unit4 import UNIT4_DATA, get_unit4_model
from unit5 import UNIT5_DATA, get_unit5_model

app = FastAPI(title="23BM1611 - Biomedical AI & ML Vision Lab")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

SYLLABUS = {
    "unit1": UNIT1_DATA,
    "unit2": UNIT2_DATA,
    "unit3": UNIT3_DATA,
    "unit4": UNIT4_DATA,
    "unit5": UNIT5_DATA,
}

UNIT2_IDS = [a["id"] for a in UNIT2_DATA["algorithms"]]
UNIT3_IDS = [a["id"] for a in UNIT3_DATA["algorithms"]]
UNIT4_IDS = [a["id"] for a in UNIT4_DATA["algorithms"]]
UNIT5_IDS = [a["id"] for a in UNIT5_DATA["algorithms"]]


def select_model(algo_id: str):
    if algo_id in UNIT2_IDS:
        return get_unit2_model(algo_id)
    if algo_id in UNIT3_IDS:
        return get_unit3_model(algo_id)
    if algo_id in UNIT4_IDS:
        return get_unit4_model(algo_id)
    if algo_id in UNIT5_IDS:
        return get_unit5_model(algo_id)
    return KNeighborsClassifier(n_neighbors=3)


def encode_img(img_array):
    _, buffer = cv2.imencode(".png", img_array)
    return f"data:image/png;base64,{base64.b64encode(buffer).decode('utf-8')}"


@app.get("/api/syllabus")
def get_syllabus():
    return SYLLABUS


@app.post("/api/simulate/search")
def simulate_search(payload: dict):
    return run_search(payload.get("algorithm", "heuristic_search"))


@app.post("/api/simulate/image")
async def simulate_image(file: UploadFile = File(...), algorithm: str = Form("svm")):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (300, 300))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    edges = cv2.Canny(enhanced, 50, 150)

    _, thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segmented = img.copy()
    cv2.drawContours(segmented, contours, -1, (0, 255, 0), 2)

    return {
        "algorithm": algorithm,
        "steps": [
            {"title": "Original Medical Input", "hint": "Raw uploaded image (300x300).", "image": encode_img(img)},
            {"title": "Step 1: Noise Reduction", "hint": "Gaussian filter removes scanner noise.", "image": encode_img(denoised)},
            {"title": "Step 2: CLAHE Enhancement", "hint": "Improves local tissue contrast.", "image": encode_img(enhanced)},
            {"title": "Step 3: Edge Extraction", "hint": "Canny operator detects boundaries.", "image": encode_img(edges)},
            {"title": "Step 4: Region Segmentation", "hint": "Highlights key segmented regions.", "image": encode_img(segmented)},
        ],
    }


@app.post("/api/simulate/numerical")
def simulate_numerical(payload: dict):
    algo_id = payload.get("algorithm", "svm")
    X, y = make_classification(n_samples=250, n_features=5, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    model = select_model(algo_id)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    return {
        "algorithm": algo_id,
        "metrics": {
            "accuracy": round(accuracy_score(y_test, preds) * 100, 2),
            "precision": round(precision_score(y_test, preds, average="weighted", zero_division=0) * 100, 2),
            "recall": round(recall_score(y_test, preds, average="weighted", zero_division=0) * 100, 2),
            "f1_score": round(f1_score(y_test, preds, average="weighted", zero_division=0) * 100, 2),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        },
    }


@app.post("/api/simulate/csv")
async def simulate_csv(file: UploadFile = File(...), algorithm: str = Form("svm")):
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents)).dropna()
    X = df.iloc[:, :-1].select_dtypes(include=[np.number])
    y = df.iloc[:, -1]

    if y.dtype == "object":
        y = pd.factorize(y)[0]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    model = select_model(algorithm)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    return {
        "algorithm": algorithm,
        "rows_processed": len(df),
        "metrics": {
            "accuracy": round(accuracy_score(y_test, preds) * 100, 2),
            "precision": round(precision_score(y_test, preds, average="weighted", zero_division=0) * 100, 2),
            "recall": round(recall_score(y_test, preds, average="weighted", zero_division=0) * 100, 2),
            "f1_score": round(f1_score(y_test, preds, average="weighted", zero_division=0) * 100, 2),
        },
    }


@app.post("/api/simulate/topic")
def simulate_topic(payload: dict):
    algo_id = payload.get("algorithm", "")
    params = payload.get("params", {})
    if algo_id in ["uncertainty", "bayesian_inference", "naive_bayes", "bayesian_network", "exact_inference_bn", "approx_inference_bn", "causal_networks"]:
        prior = float(params.get("prior", 0.05))
        sensitivity = float(params.get("sensitivity", 0.92))
        specificity = float(params.get("specificity", 0.90))
        positive = prior * sensitivity + (1 - prior) * (1 - specificity)
        posterior = (prior * sensitivity) / positive if positive else 0
        return {
            "type": "unit2_prob",
            "decision": "High-risk result" if posterior >= 0.5 else "Low-risk result",
            "details": [
                f"Prior probability: {prior:.2%}",
                f"Posterior probability: {posterior:.2%}",
                f"Sensitivity: {sensitivity:.2%}",
                f"Specificity: {specificity:.2%}",
            ],
        }
    if algo_id in ["gradient_descent", "sgd_training", "backpropagation", "hyperparameter_tuning"]:
        lr = float(params.get("lr", 0.15))
        epochs = int(params.get("epochs", 6))
        curve = [round(1.0 - i * lr * 0.12, 4) for i in range(epochs + 1)]
        return {
            "type": "ml_lab",
            "sample_prediction": "Positive",
            "accuracy": 94,
            "precision": 92,
            "recall": 91,
            "f1_score": 91,
            "loss_curve": curve,
        }
    hr = int(params.get("hr", 112))
    spo2 = int(params.get("spo2", 92))
    return {
        "type": "agents",
        "decision": "Critical alert" if hr > 105 or spo2 < 94 else "Normal condition",
        "details": [f"Heart rate: {hr} bpm", f"SpO2: {spo2}%", f"Battery: {params.get('battery', 80)}%"],
    }


FRONTEND_DIST = Path(__file__).resolve().parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="frontend-assets")

    @app.get("/", include_in_schema=False)
    def frontend_root():
        return FileResponse(FRONTEND_DIST / "index.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    def frontend_fallback(full_path: str):
        file_path = (FRONTEND_DIST / full_path).resolve()
        if file_path.is_relative_to(FRONTEND_DIST.resolve()) and file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(FRONTEND_DIST / "index.html")
