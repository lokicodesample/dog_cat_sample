"""
Model loading and single-image prediction service for Project 2 (Cat vs Dog).

Key teaching lesson:
    We read image_size, normalize_mean, normalize_std, and class_names from
    artifacts/model_metadata.json — the exact same settings saved during training.
    This prevents "train-serve skew".
"""

import io
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "artifacts" / "cat_dog_model.pt"
DEFAULT_METADATA_PATH = BASE_DIR / "artifacts" / "model_metadata.json"
LOW_CONFIDENCE_THRESHOLD = 0.70


def build_resnet18(num_classes: int = 2) -> nn.Module:
    """Create a ResNet-18 architecture with a custom final classification layer."""
    # weights=None because we load our own trained weights from artifacts/cat_dog_model.pt
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


class CatDogModelService:
    """Loads the trained PyTorch checkpoint once and serves fast image predictions."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model: Optional[nn.Module] = None
        self.transform: Optional[transforms.Compose] = None
        self.metadata: Dict = {}
        self.class_names: List[str] = ["Cat", "Dog"]
        self.is_loaded: bool = False

    def load(self) -> bool:
        """Load metadata + model weights from disk. Returns True on success."""
        if not self.model_path.exists() or not self.metadata_path.exists():
            print(
                f"[WARN] Model artifacts not found in {self.model_path.parent}. "
                "Run notebooks/01_cat_vs_dog.ipynb first."
            )
            self.is_loaded = False
            return False

        # 1. Load metadata saved by the notebook
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.class_names = self.metadata.get("class_names", ["Cat", "Dog"])
        image_size = int(self.metadata.get("image_size", 128))
        mean = self.metadata.get("normalize_mean", [0.485, 0.456, 0.406])
        std = self.metadata.get("normalize_std", [0.229, 0.224, 0.225])

        # 2. Rebuild identical preprocessing pipeline (NO random augmentation at inference!)
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

        # 3. Rebuild model architecture and load trained weights
        model = build_resnet18(num_classes=len(self.class_names))
        state_dict = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()  # Important: switches BatchNorm/Dropout to inference mode

        self.model = model
        self.is_loaded = True
        print(
            f"[OK] Loaded Cat vs Dog model ({self.version}) "
            f"on {self.device} | classes={self.class_names}"
        )
        return True

    @property
    def version(self) -> str:
        return str(self.metadata.get("version", "not-loaded"))

    def predict_image(self, image_bytes: bytes) -> Dict:
        """Run Cat vs Dog prediction on raw image bytes."""
        if not self.is_loaded or self.model is None or self.transform is None:
            raise RuntimeError("Model is not loaded yet.")

        start = time.perf_counter()

        # Convert any mode (grayscale, RGBA, CMYK) to 3-channel RGB
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB")
            width, height = rgb_img.size

        # Shape goes from [3, H, W] -> [1, 3, H, W] (batch size of 1)
        input_tensor = self.transform(rgb_img).unsqueeze(0).to(self.device)

        # Turn off gradient tracking for faster, lower-memory inference
        with torch.inference_mode():
            logits = self.model(input_tensor)
            probs = F.softmax(logits, dim=1)[0].cpu().tolist()

        probabilities = {
            label: round(float(prob), 4)
            for label, prob in zip(self.class_names, probs)
        }
        best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
        predicted_class = self.class_names[best_idx]
        confidence = round(float(probs[best_idx]), 4)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probabilities,
            "needs_review": confidence < LOW_CONFIDENCE_THRESHOLD,
            "image_width": width,
            "image_height": height,
            "latency_ms": latency_ms,
            "model_version": self.version,
        }
