from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import _rate_buckets, app
from ml import plant_health


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'photos.db').as_posix()}")
    _rate_buckets.clear()
    with TestClient(app) as client:
        yield client
    _rate_buckets.clear()


def test_photo_check_requires_sign_in_and_valid_input(client, tmp_path, monkeypatch):
    upload = "/api/plant-health/check"
    assert client.get("/api/plant-health/crops").status_code == 401
    assert client.post(f"{upload}?crop=tomato", content=b"photo").status_code == 401
    account = client.post("/api/auth/register", json={
        "email": "photos@example.test", "password": "test-password", "username": "photos",
    }).json()
    headers = {"Authorization": f"Bearer {account['access_token']}"}
    assert client.post(f"{upload}?crop=apple", content=b"photo", headers=headers).status_code == 422
    assert client.post(f"{upload}?crop=tomato", headers=headers).status_code == 422
    monkeypatch.setattr(plant_health, "MAX_PHOTO_BYTES", 4)
    assert client.post(f"{upload}?crop=tomato", content=b"large", headers=headers).status_code == 413
    monkeypatch.setenv("PLANT_HEALTH_MODEL_DIR", str(tmp_path))
    available = client.get("/api/plant-health/crops", headers=headers).json()
    assert not any(crop["available"] for crop in available["crops"])
    assert client.post(f"{upload}?crop=tomato", content=b"test", headers=headers).status_code == 503


def test_photo_decoder_and_result_handling(monkeypatch, tmp_path):
    Image = pytest.importorskip("PIL.Image")
    (tmp_path / "tomato.pt").touch()
    monkeypatch.setenv("PLANT_HEALTH_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(plant_health, "_runtime_installed", lambda: True)
    calls = []

    def predict(image, **options):
        calls.append((image.size, image.getpixel((0, 0))))
        return [SimpleNamespace(
            boxes=SimpleNamespace(cls=np.array([0, 1, 1]), conf=np.array([0.91, 0.57, 0.72])),
            names={0: "Healthy", 1: "Leaf_Mold"},
        )]

    monkeypatch.setattr(plant_health, "_load_model", lambda *_args: SimpleNamespace(predict=predict))
    with pytest.raises(plant_health.InvalidPhoto, match="readable"):
        plant_health.check_photo("tomato", b"healthy.jpg")
    blank = BytesIO()
    Image.new("RGB", (160, 180), (120, 120, 120)).save(blank, format="JPEG")
    with pytest.raises(plant_health.InvalidPhoto, match="too little detail"):
        plant_health.check_photo("tomato", blank.getvalue())
    assert not calls
    photo = BytesIO()
    pixels = Image.new("RGB", (160, 180), (20, 102, 43))
    pixels.paste((180, 180, 180), (80, 0, 160, 180))
    pixels.save(photo, format="PNG")
    result = plant_health.check_photo("tomato", photo.getvalue())
    assert calls == [((160, 180), (20, 102, 43))]
    assert result["crop"] == "tomato"
    assert result["status"] == "possible_problem"
    assert result["findings"] == [{"name": "Leaf Mold", "score": 0.72}]
    assert result["model_file"] == "tomato.pt"
    assert result["task"] == "detect"
    assert "quality" in result
    assert result["severity"]["severity_level"] == "insufficient_evidence"
    assert plant_health._findings(None, {}) == {"status": "unclear", "findings": []}
