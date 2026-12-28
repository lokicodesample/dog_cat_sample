# Project 2: Cat vs Dog Classifier (Beginner-Friendly Computer Vision)

A **simple, step-by-step Computer Vision teaching project** built with a **manually downloaded dataset** (`PetImages/Cat` and `PetImages/Dog`) so students can clearly see how raw image folders become a trained **PyTorch** model and a live **FastAPI** web app.

> This is the clean stepping stone before `Project_1` (**GeoVision AI** — 10-class satellite imagery, Grad-CAM, video analysis, SQL database, and cloud deployment).

---

## Folder Structure

```text
Project_2/
├── PetImages/                  # Manually downloaded dataset (untouched!)
│   ├── Cat/                    # 12,499 .jpg images
│   └── Dog/                    # 12,499 .jpg images
├── notebooks/
│   └── 01_cat_vs_dog.ipynb     # Step-by-step training & evaluation notebook
├── app/
│   ├── __init__.py
│   ├── model_service.py        # Loads saved model & predicts on one image
│   └── main.py                 # Minimal FastAPI server (/, /health, /model/info, /predict)
├── frontend/
│   └── index.html              # Clean drag-and-drop Cat vs Dog web UI
├── artifacts/                  # Saved cat_dog_model.pt + model_metadata.json
├── data/
│   └── sample_images/          # A few Cat & Dog test images for class demos
├── requirements.txt
└── README.md
```

---

## What Students Learn in This Project

1. **Manual Dataset Understanding:** Folder names (`Cat/`, `Dog/`) become labels (`0`, `1`).
2. **Real-World Data Cleaning:** Detect unreadable/corrupted `.jpg` files and non-RGB images (grayscale, RGBA, CMYK) *without* modifying the raw dataset.
3. **Leak-Free Splitting:** Stratified `70% / 15% / 15%` Train / Validation / Test split **before** applying data augmentation.
4. **Transfer Learning (ResNet-18):** Reuse pretrained visual features and train only the final 2-class classification head (fast on laptop CPU!).
5. **Binary Classification Metrics:** Accuracy, Precision, Recall, F1, **2×2 Confusion Matrix**, and inspecting wrong predictions.
6. **Zero Train-Serve Skew:** Preprocessing settings (`image_size`, `mean`, `std`, `class_names`) are saved in `artifacts/model_metadata.json` and reused by FastAPI.
7. **Simple Deployment:** Serve the trained model behind a REST API and a browser drag-and-drop UI.

---

## Quick Start (Windows PowerShell)

### Step 1: Create & Activate Environment
```powershell
cd "E:\Proj\Project_2"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name=catdog --display-name="Cat vs Dog (Project_2)"
```
*(Already using Conda `geovision` from `Project_1`? You can reuse it directly — all required packages are already installed!)*

### Step 2: Train & Save the Model (Jupyter Notebook)
```powershell
jupyter notebook notebooks/01_cat_vs_dog.ipynb
```
- Select Kernel: **`Cat vs Dog (Project_2)`** (or your active environment).
- **Classroom CPU mode:** Keep `FAST_DEMO_MODE = True` (uses **1,000 Cat + 1,000 Dog** images — fast on CPU!).
- **Full dataset mode:** Set `FAST_DEMO_MODE = False` (uses all valid images in `PetImages/`).
- Running all cells creates:
  - `artifacts/cat_dog_model.pt`
  - `artifacts/model_metadata.json`
- Sample images (`cat_1.jpg`–`cat_3.jpg`, `dog_1.jpg`–`dog_3.jpg`) are already copied into `data/sample_images/` for live class testing.

### Step 3: Start the Web App & API Server
```powershell
uvicorn app.main:app --reload --port 8000
```
Open in your browser:
- **Web UI (Upload Cat/Dog photo):** `http://127.0.0.1:8000`
- **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

*(Optional: Share with students on the same Wi-Fi using `uvicorn app.main:app --host 0.0.0.0 --port 8000` and opening `http://<YOUR_WIFI_IP>:8000`.)*

### Step 4: Quick Command-Line Test (`curl.exe`)
```powershell
curl.exe -X POST "http://127.0.0.1:8000/predict" -F "file=@data/sample_images/cat_1.jpg"
```

---

## Classroom Questions to Ask Students
1. **Why do we split Train / Val / Test *before* data augmentation?**
2. **Why do we convert every image to `RGB` before feeding it into ResNet-18?**
3. **Why is `model.eval()` needed during validation and API prediction?**
4. **In the 2×2 Confusion Matrix, what is the difference between a False Positive and a False Negative?**
5. **What happens if a student uploads a car or a lion?** *(Teaches closed-set classification & confidence limits!)*

---

## Next Step After Project 2
Once students understand this simple pipeline end-to-end, move to **`Project_1` (GeoVision AI)** to add:
- Multi-class classification (10 satellite land-use classes)
- Two-phase fine-tuning (`layer3` + `layer4`)
- Grad-CAM visual explainability
- Video flyover analysis
- SQLAlchemy database logging (SQLite → Cloud PostgreSQL)
- Cloud deployment on Render
