"""Run local crop detectors on photo pixels."""

from __future__ import annotations

import importlib.util
import io
import logging
import os
import tempfile
from functools import lru_cache
from pathlib import Path
from threading import BoundedSemaphore

from ml.disease_severity import assess_disease_severity

LOGGER = logging.getLogger(__name__)
MAX_PHOTO_BYTES = 12 * 1024 * 1024
MAX_PHOTO_PIXELS = 32_000_000
DETECTION_THRESHOLD = 0.50
MIN_LAPLACIAN_VARIANCE = 15.0

MODELS = {
    "banana": ("Banana", "bananna.pt", "detect"),
    "brinjal": ("Brinjal (eggplant)", "brinjal.pt", "detect"),
    "chilli": ("Chilli", "chilli.pt", "detect"),
    "cotton": ("Cotton", "cotton.pt", "detect"),
    "groundnut": ("Groundnut", "groundnut.pt", "detect"),
    "onion": ("Onion", "onion.pt", "detect"),
    "rice": ("Rice", "rice.pt", "segment"),
    "tomato": ("Tomato", "tomato.pt", "detect"),
}

# Only one inference runs at a time per worker. The predictor holds mutable state.
INFERENCE_SLOT = BoundedSemaphore(1)


class PlantHealthUnavailable(RuntimeError):
    """The server cannot run this photo check."""


class InvalidPhoto(ValueError):
    """The request does not contain a supported photo."""


def _model_file(crop: str) -> Path:
    default = Path(__file__).resolve().parents[2] / "models"
    directory = Path(os.getenv("PLANT_HEALTH_MODEL_DIR") or default)
    return directory / MODELS[crop][1]


def _runtime_installed() -> bool:
    return all(importlib.util.find_spec(module) is not None for module in ("torch", "ultralytics", "PIL"))


def available_crops() -> list[dict[str, object]]:
    installed = _runtime_installed()
    return [
        {"id": crop, "name": name, "available": installed and _model_file(crop).is_file()}
        for crop, (name, _, _) in MODELS.items()
    ]


@lru_cache(maxsize=len(MODELS))
def _load_model(path: Path, task: str, _modified_ns: int):
    # Require restricted loading before Ultralytics is first imported.
    os.environ["ULTRALYTICS_SAFE_LOAD"] = "1"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "agronexus-yolo"))
    from ultralytics import YOLO
    from ultralytics.nn.tasks import SAFE_LOAD, _SafeLoad

    if not SAFE_LOAD or not _SafeLoad.SUPPORTED:
        raise PlantHealthUnavailable("Restricted checkpoint loading is unavailable.")
    if not path.is_file():
        raise PlantHealthUnavailable("The crop model is missing.")
    return YOLO(str(path), task=task)


def _decode_photo(raw: bytes):
    from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError

    try:
        with Image.open(io.BytesIO(raw), formats=("JPEG", "PNG", "WEBP")) as image:
            if getattr(image, "is_animated", False):
                raise InvalidPhoto("Choose a single photo rather than an animated image.")
            if image.width * image.height > MAX_PHOTO_PIXELS:
                raise InvalidPhoto("This photo has too many pixels. Try a smaller photo.")
            if min(image.size) < 128:
                raise InvalidPhoto("This photo is too small to check. Take a clear close-up.")
            pixels = ImageOps.exif_transpose(image).convert("RGB")
            with pixels.resize((64, 64)) as thumbnail:
                varies = max(ImageStat.Stat(thumbnail).stddev) >= 3
            if not varies:
                pixels.close()
                raise InvalidPhoto("There’s too little detail in this photo. Take a clear close-up in daylight.")
            return pixels
    except Image.DecompressionBombError as exc:
        raise InvalidPhoto("This photo has too many pixels. Try a smaller photo.") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidPhoto("Choose a readable JPG, PNG, or WebP photo.") from exc


def _findings(boxes, names: dict[int, str]) -> dict:
    matches: dict[str, float] = {}
    healthy_appearance = False
    if boxes is not None:
        for class_id, score in zip(boxes.cls.tolist(), boxes.conf.tolist(), strict=True):
            name = names[int(class_id)].replace("_", " ").strip()
            if not score >= DETECTION_THRESHOLD or not name:
                continue
            if name.casefold() in {"healthy", "fresh"}:
                healthy_appearance = True
                continue
            matches[name] = max(matches.get(name, 0), score)
    findings = sorted(matches.items(), key=lambda match: (-match[1], match[0]))[:3]
    return {
        "status": "possible_problem" if findings else "healthy_appearance" if healthy_appearance else "unclear",
        "findings": [{"name": name, "score": round(score, 3)} for name, score in findings],
    }


def check_photo(crop: str, raw: bytes) -> dict:
    if crop not in MODELS:
        raise InvalidPhoto("Choose a crop that AgroNexus can check.")
    if len(raw) > MAX_PHOTO_BYTES:
        raise InvalidPhoto("Choose a photo smaller than 12 MB.")
    path = _model_file(crop).resolve()
    if not path.is_file() or not _runtime_installed():
        raise PlantHealthUnavailable("Photo checks for this crop are unavailable right now.")
    if not INFERENCE_SLOT.acquire(blocking=False):
        raise PlantHealthUnavailable("Another photo is being checked. Try again in a moment.")
    try:
        image = _decode_photo(raw)
        with image:
            model = _load_model(path, MODELS[crop][2], path.stat().st_mtime_ns)
            result = model.predict(image, device="cpu", imgsz=640, conf=DETECTION_THRESHOLD, verbose=False)[0]
            blur_score = None
            try:
                import cv2
                import numpy as np
                gray = cv2.cvtColor(np.array(image.resize((512, 512))), cv2.COLOR_RGB2GRAY)
                blur_score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1)
            except Exception:
                blur_score = None
        parsed = _findings(result.boxes, result.names)
        severity = assess_disease_severity(
            crop=crop,
            status=parsed["status"],
            findings=parsed["findings"],
            task=MODELS[crop][2],
        )
        quality_note = (
            "Photo appears blurry; retake a sharp daylight close-up for more reliable screening."
            if (blur_score is not None and blur_score < MIN_LAPLACIAN_VARIANCE)
            else None
        )
        return {
            "crop": crop,
            "task": MODELS[crop][2],
            "model_file": MODELS[crop][1],
            "quality": {"sharpness_laplacian_var": blur_score, "low_quality_warning": quality_note},
            "severity": severity,
            **parsed,
        }
    except InvalidPhoto:
        raise
    except Exception as exc:
        LOGGER.exception("Plant photo inference failed for crop %s", crop)
        raise PlantHealthUnavailable("We couldn’t check this photo right now. Try again in a moment.") from exc
    finally:
        INFERENCE_SLOT.release()
