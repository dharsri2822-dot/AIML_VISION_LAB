from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import base64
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

def encode_img(img_array):
    _, buffer = cv2.imencode('.png', img_array)
    return f"data:image/png;base64,{base64.b64encode(buffer).decode('utf-8')}"

@app.get("/")
def home():
    return {"message": "23BM1611 Biomedical AI & ML Vision Lab API is Running!"}

@app.get("/api/syllabus")
def get_syllabus():
    return SYLLABUS

@app.post("/api/simulate/search")
def simulate_search(payload: dict):
    return run_search(payload.get("algorithm", "astar"))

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
        ]
    }

@app.post("/api/simulate/numerical")
def simulate_numerical(payload: dict):
    algo_id = payload.get("algorithm", "svm")
    X, y = make_classification(n_samples=250, n_features=5, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    if algo_id in ["naive_bayes", "bayesian_network"]:
        model = get_unit2_model(algo_id)
    elif algo_id in ["regression", "decision_tree_rf", "svm"]:
        model = get_unit3_model(algo_id)
    elif algo_id in ["ensemble", "clustering_gmm"]:
        model = get_unit4_model(algo_id)
    elif algo_id in ["mlp_nn", "deep_nn"]:
        model = get_unit5_model(algo_id)
    else:
        model = KNeighborsClassifier(n_neighbors=3)

    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    return {
        "algorithm": algo_id,
        "metrics": {
            "accuracy": round(accuracy_score(y_test, preds) * 100, 2),
            "precision": round(precision_score(y_test, preds, zero_division=0) * 100, 2),
            "recall": round(recall_score(y_test, preds, zero_division=0) * 100, 2),
            "f1_score": round(f1_score(y_test, preds, zero_division=0) * 100, 2),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist()
        }
    }
import io
import base64
import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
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
    elif algo_id in UNIT3_IDS:
        return get_unit3_model(algo_id)
    elif algo_id in UNIT4_IDS:
        return get_unit4_model(algo_id)
    elif algo_id in UNIT5_IDS:
        return get_unit5_model(algo_id)
    return KNeighborsClassifier(n_neighbors=3)

def encode_img(img_array):
    _, buffer = cv2.imencode('.png', img_array)
    return f"data:image/png;base64,{base64.b64encode(buffer).decode('utf-8')}"

@app.get("/")
def home():
    return {"message": "23BM1611 Biomedical AI & ML Vision Lab API is Running!"}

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
        ]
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
            "precision": round(precision_score(y_test, preds, average='weighted', zero_division=0) * 100, 2),
            "recall": round(recall_score(y_test, preds, average='weighted', zero_division=0) * 100, 2),
            "f1_score": round(f1_score(y_test, preds, average='weighted', zero_division=0) * 100, 2),
            "confusion_matrix": confusion_matrix(y_test, preds).tolist()
        }
    }

@app.post("/api/simulate/csv")
async def simulate_csv(file: UploadFile = File(...), algorithm: str = Form("svm")):
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents)).dropna()
    X = df.iloc[:, :-1].select_dtypes(include=[np.number])
    y = df.iloc[:, -1]

    if y.dtype == 'object':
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
            "precision": round(precision_score(y_test, preds, average='weighted', zero_division=0) * 100, 2),
            "recall": round(recall_score(y_test, preds, average='weighted', zero_division=0) * 100, 2),
            "f1_score": round(f1_score(y_test, preds, average='weighted', zero_division=0) * 100, 2),
        }
    }
