"""
Minimal FastAPI server for Project 2: Cat vs Dog Classifier.

Endpoints:
    GET  /                  -> Drag-and-drop Web UI
    GET  /health            -> Server & model status check
    GET  /model/info        -> Training metadata & classes
    GET  /samples           -> List sample images for quick class demos
    GET  /samples/{name}    -> Fetch one sample image
    POST /predict           -> Upload an image and get Cat/Dog prediction JSON
"""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from PIL import UnidentifiedImageError

from app.model_service import BASE_DIR, CatDogModelService


MAX_UPLOAD_MB = 10
SAMPLE_IMAGES_DIR = BASE_DIR / "data" / "sample_images"
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

model_service = CatDogModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the trained PyTorch model once when the server starts."""
    model_service.load()
    yield


app = FastAPI(
    title="Project 2: Cat vs Dog Classifier API",
    version="1.0.0",
    description="Beginner-friendly Computer Vision API built with PyTorch (ResNet-18) and FastAPI.",
    lifespan=lifespan,
)

# Allow browser calls from localhost or classroom LAN
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_ui():
    """Serve the simple single-page drag-and-drop web app."""
    ui_path = BASE_DIR / "frontend" / "index.html"
    if not ui_path.exists():
        return HTMLResponse(
            "<h1>Cat vs Dog API is running.</h1><p>Visit <a href='/docs'>/docs</a> to test.</p>"
        )
    return FileResponse(ui_path)


@app.get("/health", tags=["System"])
def health_check() -> Dict:
    """Quick health check showing whether the model is loaded and ready."""
    return {
        "status": "healthy" if model_service.is_loaded else "model_missing",
        "model_loaded": model_service.is_loaded,
        "model_version": model_service.version,
        "device": str(model_service.device),
        "classes": model_service.class_names,
    }


@app.get("/model/info", tags=["System"])
def model_info() -> Dict:
    """Return saved model metadata from artifacts/model_metadata.json."""
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Run notebooks/01_cat_vs_dog.ipynb first.",
        )
    return {
        "loaded": True,
        "device": str(model_service.device),
        "classes": model_service.class_names,
        "metadata": model_service.metadata,
    }


@app.get("/samples", tags=["Demo"])
def list_samples() -> Dict[str, List[str]]:
    """List sample Cat & Dog filenames available in data/sample_images/."""
    if not SAMPLE_IMAGES_DIR.exists():
        return {"samples": []}
    files = sorted(
        f.name
        for f in SAMPLE_IMAGES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS
    )
    return {"samples": files}


@app.get("/samples/{filename}", tags=["Demo"])
def get_sample(filename: str):
    """Serve a single demo image from data/sample_images/ safely."""
    safe_name = Path(filename).name
    file_path = (SAMPLE_IMAGES_DIR / safe_name).resolve()
    if (
        not file_path.exists()
        or file_path.parent != SAMPLE_IMAGES_DIR.resolve()
        or file_path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS
    ):
        raise HTTPException(status_code=404, detail="Sample image not found.")
    return FileResponse(file_path)


@app.post("/predict", tags=["Inference"])
async def predict(
    file: UploadFile = File(..., description="Upload a Cat or Dog image (JPG, PNG, WEBP)"),
) -> Dict:
    """Classify an uploaded image as Cat or Dog."""
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Train and save it using notebooks/01_cat_vs_dog.ipynb.",
        )

    image_bytes = await file.read()
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024

    if len(image_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(image_bytes) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum size of {MAX_UPLOAD_MB} MB.",
        )
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Upload a JPG/PNG/WEBP image.",
        )

    try:
        result = model_service.predict_image(image_bytes)
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400,
            detail="Could not decode file as a valid image.",
        )

    return {
        "filename": file.filename or "uploaded_image.jpg",
        **result,
    }
