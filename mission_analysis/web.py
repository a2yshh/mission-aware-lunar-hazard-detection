"""Local web server and same-origin API for the browser interface."""
from base64 import b64encode
from dataclasses import asdict
from io import BytesIO
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from matplotlib import colormaps
import numpy as np
from PIL import Image as PilImage
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from .craters import load_craters
from .demo import demo_scene, demo_settings
from .detection import ClassicalDetector
from .inputs import INPUT_ERRORS, decode_image, detection_coverage, read_layer, run_detector, source_record
from .learned import LunarYoloDetector
from .pipeline import Scene, Settings, assess
from .scene import Grid

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best.pt"
FILES = {"image", "detections", "coverage", "dem", "illumination"}
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_REQUEST_BYTES = 100 * 1024 * 1024

app = FastAPI(title="Lunar landing-site assessment")
app.mount("/assets", StaticFiles(directory=ROOT / "frontend"), name="assets")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(ROOT / "frontend" / "index.html")


@app.get("/api/options")
def options():
    return {"demo_defaults": asdict(demo_settings()), "upload_defaults": asdict(Settings()),
            "learned_model_available": MODEL_PATH.is_file()}


def preview(image):
    picture = PilImage.fromarray(image)
    picture.thumbnail((1400, 1400), resample=PilImage.Resampling.NEAREST)
    buffer = BytesIO()
    picture.save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def raster_preview(values, palette, maximum):
    normalized = np.ma.masked_invalid(np.clip(values / maximum, 0, 1))
    return preview(colormaps[palette](normalized, bytes=True))


def upload_scene(meta, files):
    if not isinstance(meta, dict):
        raise ValueError("Scene metadata must be an object")
    if not files:
        raise ValueError("Upload an image or crater observations to build a scene")
    if (files.keys() - {"image"}) and meta.get("aligned") is not True:
        raise ValueError("Confirm that your files use the same grid and orientation")
    if "coverage" in files and "detections" not in files:
        raise ValueError("A coverage mask requires supplied detections")
    width, height = meta.get("width"), meta.get("height")
    if "image" in files:
        with PilImage.open(BytesIO(files["image"][1])) as picture:
            width, height = picture.size
    grid = Grid(meta.get("scene_id"), width, height, meta.get("dx_m"), meta.get("dy_m"))
    scene = Scene(grid)
    if "image" in files:
        name, data = files["image"]
        scene.image = decode_image(data, grid, name)
    detector = meta.get("detector", "none")
    if "detections" in files:
        if detector != "supplied":
            raise ValueError("Select supplied crater CSV to use uploaded predictions")
        name, data = files["detections"]
        source = meta.get("detection_source")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Enter the source of the supplied predictions")
        provenance = {"name": name, "kind": "user_supplied", "source": source}
        coverage = None
        if "coverage" in files:
            mask_name, raw = files["coverage"]
            coverage = detection_coverage(raw, grid, mask_name)
            provenance["coverage_source"] = source_record(raw, mask_name)
        scene.detections = load_craters(data, grid, bbox_format=meta.get("bbox_format"),
                                        coordinates=meta.get("coordinates"), provenance=provenance,
                                        coverage=coverage)
    elif detector == "classical":
        run_detector(scene, ClassicalDetector())
    elif detector == "learned":
        run_detector(scene, LunarYoloDetector(MODEL_PATH))
    elif detector != "none":
        raise ValueError("Upload a predictions CSV or select another detector")
    for field, method, unit in (
        ("dem", "supplied_elevation", meta.get("elevation_unit")),
        ("illumination", "supplied_illumination", "fraction"),
    ):
        if field in files:
            name, data = files[field]
            setattr(scene, field, read_layer(data, grid, name, unit=unit, method=method,
                                             nodata=meta.get(f"{field}_nodata")))
    return scene


def analyze(payload, files):
    if not isinstance(payload, dict) or not isinstance(payload.get("settings", {}), dict):
        raise ValueError("Send an object containing assessment settings")
    source = payload.get("source")
    if source == "demo" and not files:
        scene, defaults = demo_scene(), demo_settings()
    elif source == "upload":
        scene, defaults = upload_scene(payload.get("scene"), files), Settings()
    else:
        raise ValueError("Select the synthetic demo or upload a scene")
    settings = Settings(**(asdict(defaults) | payload.get("settings", {})))
    result = assess(scene, settings)
    previews = {}
    if scene.image is not None:
        rgba = np.dstack((scene.image.rgb, scene.image.valid.astype(np.uint8) * 255))
        previews["image"] = preview(rgba)
    if result.slope is not None:
        previews["slope"] = raster_preview(result.slope, "magma", settings.max_slope_deg)
    if result.illumination is not None:
        previews["illumination"] = raster_preview(result.illumination.values, "cividis", 1)
    return {"assessment": result.report, "previews": previews}


@app.post("/api/assess")
async def assess_request(request: Request):
    content_length = request.headers.get("content-length")
    if content_length is not None and int(content_length) > MAX_REQUEST_BYTES:
        raise HTTPException(413, "Maximum request size is 100 MB")
    try:
        async with request.form(max_files=len(FILES), max_fields=1, max_part_size=64 * 1024) as form:
            raw = form.get("request")
            if not isinstance(raw, str):
                raise ValueError("Missing assessment request")
            files = {}
            for key, item in form.multi_items():
                if key == "request":
                    continue
                if key not in FILES or key in files or not isinstance(item, UploadFile):
                    raise ValueError(f"Unexpected or duplicate input {key!r}")
                if item.size is not None and item.size > MAX_FILE_BYTES:
                    raise HTTPException(413, f"{key} exceeds the 64 MB per-file limit")
                files[key] = (item.filename or key, await item.read())
            if sum(len(data) for _, data in files.values()) > MAX_REQUEST_BYTES:
                raise HTTPException(413, "Maximum combined file size is 100 MB")
        return await run_in_threadpool(analyze, json.loads(raw), files)
    except (*INPUT_ERRORS, PilImage.DecompressionBombError) as error:
        raise HTTPException(422, str(error)) from error


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8766)
