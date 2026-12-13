"""
AI Image Detection module for TruthLens AI.
Uses a pretrained Vision Transformer model (Smogy/SMOGY-Ai-images-detector)
via Hugging Face Transformers and PyTorch to classify images as:
- AI Generated
- Real / Original
- Possibly Manipulated
- Uncertain

Never fabricates or randomizes predictions: raises ModelUnavailableError if the model
cannot be loaded.
"""

import io
import os
import threading
import time
from typing import Any

import cv2
import numpy as np
import torch
from PIL import ExifTags, Image, ImageChops, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

DEFAULT_MODEL_ID = "Smogy/SMOGY-Ai-images-detector"
LOCAL_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "smogy-ai-detector"
)

DISCLAIMER_TEXT = (
    "Disclaimer: AI media detection is probabilistic and analyzes statistical patterns "
    "from the pretrained model. No automated detector can guarantee 100% authenticity "
    "or prove whether content was edited or generated."
)


class ModelUnavailableError(RuntimeError):
    """Raised when the pretrained AI detection model cannot be loaded."""


class ImageAIDetector:
    """Singleton wrapper around the pretrained Hugging Face AI image classifier."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        self.model_id = model_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = None
        self._model = None
        self._artificial_idx = 0
        self._human_idx = 1
        self._load_error: str | None = None
        self._lock = threading.Lock()

    def _resolve_label_indices(self) -> None:
        """Determine which output logit index corresponds to AI vs Real."""
        id2label = getattr(self._model.config, "id2label", {}) or {}
        artificial_idx = None
        human_idx = None
        for idx, label in id2label.items():
            norm = str(label).strip().lower()
            if any(k in norm for k in ("artificial", "ai", "fake", "generated", "synthetic")):
                artificial_idx = int(idx)
            elif any(k in norm for k in ("human", "real", "original", "natural")):
                human_idx = int(idx)

        if artificial_idx is None or human_idx is None:
            # Fallback to standard binary ordering if custom labels aren't standard
            artificial_idx = 0 if artificial_idx is None else artificial_idx
            human_idx = 1 if human_idx is None else human_idx

        self._artificial_idx = artificial_idx
        self._human_idx = human_idx

    def ensure_loaded(self) -> None:
        """Load the pretrained processor and model once in a thread-safe manner."""
        if self._model is not None and self._processor is not None:
            return

        with self._lock:
            if self._model is not None and self._processor is not None:
                return

            load_source = (
                LOCAL_MODEL_DIR
                if os.path.isdir(LOCAL_MODEL_DIR) and os.listdir(LOCAL_MODEL_DIR)
                else self.model_id
            )

            try:
                # Try local cache first so startup/inference is instant when cached
                try:
                    self._processor = AutoImageProcessor.from_pretrained(
                        load_source, local_files_only=True
                    )
                    self._model = AutoModelForImageClassification.from_pretrained(
                        load_source, local_files_only=True
                    )
                except Exception:
                    # Fall back to downloading from Hugging Face Hub if not cached yet
                    self._processor = AutoImageProcessor.from_pretrained(load_source)
                    self._model = AutoModelForImageClassification.from_pretrained(load_source)

                self._model.to(self.device)
                self._model.eval()
                self._resolve_label_indices()
                self._load_error = None
            except Exception as exc:
                self._processor = None
                self._model = None
                self._load_error = (
                    f"Pretrained AI detection model '{self.model_id}' could not be loaded: {exc}"
                )
                raise ModelUnavailableError(self._load_error) from exc

    def get_status(self) -> dict[str, Any]:
        """Return current model readiness without crashing if unavailable."""
        try:
            self.ensure_loaded()
            return {
                "ready": True,
                "model_name": self.model_id,
                "device": str(self.device),
                "labels": getattr(self._model.config, "id2label", {}),
                "error": None,
            }
        except ModelUnavailableError as exc:
            return {
                "ready": False,
                "model_name": self.model_id,
                "device": str(self.device),
                "labels": {},
                "error": str(exc),
            }

    def predict_pil_batch(self, images: list[Image.Image]) -> list[dict[str, float]]:
        """
        Run batched inference on a list of PIL RGB images.
        Returns a list of {'ai_prob': float, 'human_prob': float} in [0.0, 1.0].
        """
        if not images:
            return []

        self.ensure_loaded()
        rgb_images = [img.convert("RGB") for img in images]

        with torch.no_grad():
            inputs = self._processor(images=rgb_images, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self._model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1).cpu().tolist()

        results = []
        for row in probs:
            ai_prob = float(row[self._artificial_idx])
            human_prob = float(row[self._human_idx])
            results.append({"ai_prob": ai_prob, "human_prob": human_prob})
        return results

    @staticmethod
    def _extract_exif_summary(pil_img: Image.Image) -> dict[str, Any]:
        """Extract key EXIF camera/software fields if present in the image."""
        exif_summary: dict[str, Any] = {
            "has_exif": False,
            "software": None,
            "camera_make": None,
            "camera_model": None,
            "datetime": None,
        }
        try:
            exif_data = pil_img.getexif()
            if not exif_data:
                return exif_summary

            tag_map = {ExifTags.TAGS.get(k, k): v for k, v in exif_data.items()}
            exif_summary["has_exif"] = len(tag_map) > 0
            for key, dest in (
                ("Software", "software"),
                ("Make", "camera_make"),
                ("Model", "camera_model"),
                ("DateTimeOriginal", "datetime"),
                ("DateTime", "datetime"),
            ):
                if key in tag_map and exif_summary[dest] is None:
                    exif_summary[dest] = str(tag_map[key]).strip()[:120]
        except Exception:
            pass
        return exif_summary

    @staticmethod
    def _compute_forensic_metrics(rgb_img: Image.Image) -> dict[str, float]:
        """
        Compute deterministic signal metrics (Error Level Analysis and Laplacian sharpness)
        to provide supporting technical context alongside the neural model.
        """
        # 1. Error Level Analysis (ELA) via in-memory JPEG re-compression
        ela_mean = 0.0
        ela_max = 0.0
        try:
            buf = io.BytesIO()
            rgb_img.save(buf, format="JPEG", quality=90)
            buf.seek(0)
            recompressed = Image.open(buf).convert("RGB")
            diff = ImageChops.difference(rgb_img, recompressed)
            diff_arr = np.asarray(diff, dtype=np.float32)
            ela_mean = round(float(np.mean(diff_arr)), 3)
            ela_max = round(float(np.max(diff_arr)), 2)
        except Exception:
            pass

        # 2. High-frequency Laplacian variance (texture/sharpness indicator)
        laplacian_var = 0.0
        try:
            gray = cv2.cvtColor(np.asarray(rgb_img), cv2.COLOR_RGB2GRAY)
            laplacian_var = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
        except Exception:
            pass

        return {
            "ela_mean_diff": ela_mean,
            "ela_max_diff": ela_max,
            "laplacian_variance": laplacian_var,
        }

    @staticmethod
    def _build_quadrant_crops(rgb_img: Image.Image) -> list[tuple[str, Image.Image]]:
        """Split an image into 4 slightly overlapping quadrants for localized consistency checks."""
        w, h = rgb_img.size
        if w < 160 or h < 160:
            return []

        mid_x, mid_y = w // 2, h // 2
        pad_x, pad_y = max(16, w // 10), max(16, h // 10)
        return [
            ("Top-Left", rgb_img.crop((0, 0, min(w, mid_x + pad_x), min(h, mid_y + pad_y)))),
            ("Top-Right", rgb_img.crop((max(0, mid_x - pad_x), 0, w, min(h, mid_y + pad_y)))),
            ("Bottom-Left", rgb_img.crop((0, max(0, mid_y - pad_y), min(w, mid_x + pad_x), h))),
            ("Bottom-Right", rgb_img.crop((max(0, mid_x - pad_x), max(0, mid_y - pad_y), w, h))),
        ]

    def analyze_image(self, file_path: str) -> dict[str, Any]:
        """
        Analyze an image file on disk using the pretrained AI classifier and forensic checks.
        Returns verdict, confidence, probabilities, and detailed analysis metadata.
        """
        start_time = time.perf_counter()
        self.ensure_loaded()

        with Image.open(file_path) as raw_img:
            original_format = raw_img.format or "UNKNOWN"
            exif_summary = self._extract_exif_summary(raw_img)
            oriented = ImageOps.exif_transpose(raw_img)
            rgb_img = oriented.convert("RGB")
            width, height = rgb_img.size

            crops = self._build_quadrant_crops(rgb_img)
            batch_images = [rgb_img] + [crop_img for _, crop_img in crops]
            predictions = self.predict_pil_batch(batch_images)
            forensics = self._compute_forensic_metrics(rgb_img)

        global_pred = predictions[0]
        ai_prob = global_pred["ai_prob"]
        human_prob = global_pred["human_prob"]

        regional_scores = []
        for idx, (region_name, _) in enumerate(crops):
            crop_pred = predictions[idx + 1]
            regional_scores.append(
                {
                    "region": region_name,
                    "ai_probability": round(crop_pred["ai_prob"] * 100, 2),
                    "real_probability": round(crop_pred["human_prob"] * 100, 2),
                }
            )

        # Determine final verdict strictly from model probabilities & regional consistency
        crop_ai_probs = [predictions[i + 1]["ai_prob"] for i in range(len(crops))]
        if crop_ai_probs:
            max_crop_ai = max(crop_ai_probs)
            min_crop_ai = min(crop_ai_probs)
            regional_spread = max_crop_ai - min_crop_ai
        else:
            max_crop_ai = ai_prob
            min_crop_ai = ai_prob
            regional_spread = 0.0

        if (
            regional_spread >= 0.45 and max_crop_ai >= 0.72 and min_crop_ai <= 0.35
        ) or (0.52 <= ai_prob < 0.70 and max_crop_ai >= 0.75):
            verdict = "Possibly Manipulated"
            confidence = round(max(ai_prob, human_prob, max_crop_ai) * 100, 2)
            summary_reason = (
                "Global and regional crop predictions show substantial divergence, "
                "suggesting localized editing, splicing, or partial synthetic generation."
            )
        elif ai_prob >= 0.70:
            verdict = "AI Generated"
            confidence = round(ai_prob * 100, 2)
            summary_reason = (
                f"The pretrained neural classifier assigned a {confidence}% synthetic/AI probability "
                "across visual features."
            )
        elif human_prob >= 0.70:
            verdict = "Real / Original"
            confidence = round(human_prob * 100, 2)
            summary_reason = (
                f"The pretrained neural classifier assigned a {confidence}% real/human-captured "
                "probability with consistent regional predictions."
            )
        else:
            verdict = "Uncertain"
            confidence = round(max(ai_prob, human_prob) * 100, 2)
            summary_reason = (
                "Model probabilities fall in the ambiguous range (below the 70% decision threshold), "
                "so the system reports Uncertain rather than guessing."
            )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 1)

        return {
            "verdict": verdict,
            "confidence": confidence,
            "ai_probability": round(ai_prob * 100, 2),
            "real_probability": round(human_prob * 100, 2),
            "model_name": self.model_id,
            "analysis_details": {
                "summary": summary_reason,
                "dimensions": f"{width} x {height}",
                "width": width,
                "height": height,
                "format": original_format,
                "processing_time_ms": elapsed_ms,
                "regional_spread_percent": round(regional_spread * 100, 2),
                "regional_analysis": regional_scores,
                "exif": exif_summary,
                "forensics": forensics,
                "disclaimer": DISCLAIMER_TEXT,
            },
        }


# Shared singleton instance used by Flask endpoints and VideoAIDetector
image_detector = ImageAIDetector()
