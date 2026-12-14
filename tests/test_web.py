from io import BytesIO
import json

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image

from mission_analysis.demo import demo_scene, demo_settings
from mission_analysis.pipeline import assess
from mission_analysis.web import app

client = TestClient(app)


def post(payload, files=None):
    parts = {"request": (None, json.dumps(payload)), **(files or {})}
    return client.post("/api/assess", files=parts)


def npy(values):
    buffer = BytesIO()
    np.save(buffer, values)
    return buffer.getvalue()


def test_frontend_and_demo_use_shared_pipeline():
    assert "Landing site assessment" in client.get("/").text
    assert "requestFromForm" in client.get("/assets/app.js").text
    assert "drawMap" in client.get("/assets/map.js").text
    response = post({"source": "demo"})
    assert response.status_code == 200
    result = response.json()
    assert result["assessment"] == assess(demo_scene(), demo_settings()).report
    assert result["previews"]["image"].startswith("data:image/png;base64,")
    assert result["assessment"]["rankings"]["solar_rover"][0] != (
        result["assessment"]["rankings"]["science"][0]
    )


def test_registered_upload_handles_layers_and_invalid_metadata():
    payload = {
        "source": "upload",
        "scene": {
            "scene_id": "uploaded", "aligned": True, "detector": "supplied",
            "coordinates": "pixels", "bbox_format": "xyxy", "detection_source": "test catalogue",
            "dx_m": 1, "dy_m": 2, "elevation_unit": "m",
        },
        "settings": {"radius": 3, "spacing": 8},
    }
    image = BytesIO()
    Image.new("RGB", (32, 24), "#a8adb2").save(image, format="PNG")
    files = {
        "image": ("scene.png", image.getvalue()),
        "detections": ("boxes.csv", b"xmin,ymin,xmax,ymax\n3,1,8,3\n"),
        "coverage": ("mask.npy", npy(np.ones((24, 32), dtype=bool))),
        "dem": ("dem.npy", npy(np.zeros((24, 32)))),
        "illumination": ("illumination.npy", npy(np.full((24, 32), .6))),
    }
    response = post(payload, files)
    assert response.status_code == 200
    result = response.json()
    assert result["assessment"]["assessment_mode"] == "full"
    assert result["assessment"]["detection_boxes"][0]["ymin"] == 2
    assert result["assessment"]["eligible_count"] > 0
    assert "crater_overlap" in result["assessment"]["rejection_counts"]
    assert set(result["previews"]) == {"image", "slope", "illumination"}
    payload["scene"]["aligned"] = False
    failure = post(payload, files)
    assert failure.status_code == 422
    assert "same grid" in failure.json()["detail"]


def test_coordinate_only_upload_accepts_empty_predictions():
    response = post(
        {"source": "upload", "scene": {
            "scene_id": "crop", "aligned": True, "width": 120, "height": 72,
            "detector": "supplied", "coordinates": "normalized", "bbox_format": "xyxy",
            "detection_source": "test export",
        }, "settings": {"mode": "limited"}},
        {"detections": ("empty.csv", b"xmin,ymin,xmax,ymax\n")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["previews"] == {}
    assert data["assessment"]["provenance"]["detections"]["status"] == "valid_empty"
    assert data["assessment"]["assessment_mode"] == "limited"
