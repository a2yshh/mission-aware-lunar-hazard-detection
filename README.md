# Mission-aware lunar landing-site assessment

This research prototype screens candidate landing footprints on a local lunar image grid. It accepts supplied crater predictions or runs a detector, screens the entire footprint for hazards and coverage gaps, and ranks eligible sites according to mission preferences. The synthetic demo runs offline after installation.

## Setup

Use Python 3.12 and run commands from the repository root.

**Windows PowerShell**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
~~~

If PowerShell blocks activation, use **.\.venv\Scripts\python.exe** in place of **python**.

**Linux**

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
~~~

## Run

~~~sh
python -m mission_analysis.cli demo --output outputs/demo
python -m mission_analysis.cli analyze --config configs/demo.yaml --output outputs/analysis
python -m mission_analysis.cli analyze --config configs/restrictive.yaml --output outputs/restrictive
python -m mission_analysis.web
python -m pytest -q
~~~

Open [the local web app](http://127.0.0.1:8766). It loads the synthetic demonstration automatically. Switch mission profiles to compare rankings on the same map. Click **Configure run** to upload your own scene or select the restrictive example. Candidate CSV, assessment JSON, and a PNG of the current map are available for download.

In the deterministic demo, 51 of 60 sites are eligible. The western half is flat with illumination 0.20. The eastern half has a 9° incline with illumination 0.85. Solar rover ranks the bright east first at **(90, 6) m**, while science ranks the flat west first at **(6, 6) m**. The center at **(54, 30) m** overlaps the synthetic crater and is excluded in every profile. The restrictive configuration returns zero eligible sites.

![Offline synthetic example showing ranked footprints and crater rejections](docs/demo-map.png)

## Analyze a scene

Use the browser upload form or copy the structure of [the image configuration](configs/public-lunar.yaml) or [the CSV configuration](configs/legacy.yaml). Each YAML asset declares the matching scene ID, orientation **upper_left_x_right_y_down**, and alignment **declared_same_grid**. YAML paths are relative to the configuration file. The upload form asks you to confirm the same registration. Declare physical x and y pixel scales independently when measured. Without them, horizontal positions and distances are in pixels. All physical positions are relative to the image origin.

| Input | Contract |
|---|---|
| Imagery | Single-frame 8-bit grayscale or RGB(A) PNG, JPEG or TIFF. Bake orientation into the image first. Any nonopaque pixel is unavailable coverage. |
| Supplied detections | UTF-8 CSV with **X,Y,W,H** or format-specific headers. Declare **xyxy**, **xywh** or **cxcywh**, and **normalized** or **pixels**. An optional **confidence** column accepts values in [0, 1]. A header-only CSV is a valid empty detection set. |
| Detection coverage | Optional aligned 2-D **.npy** mask with 1 for surveyed and 0 for unknown. Omitting the mask declares coverage across the grid. |
| DEM | Aligned 2-D **.npy** array of cell-center elevation values, shape **(height, width)**. Declare **m**, **km** or **cm**, and both horizontal scales in m/px. NaN or an explicitly declared finite sentinel marks nodata. |
| Illumination | Aligned 2-D **.npy** array of fractions in [0, 1], with **unit: fraction**. The producer defines what the fraction represents. If omitted with an image present, the app computes a brightness-threshold snapshot proxy. |

Example of a DEM and illumination configuration for an already registered scene:

~~~yaml
scene:
  scene_id: area_01
  width: 120
  height: 72
  dx_m: 1.0
  dy_m: 1.5
dem:
  path: ../data/external/elevation.npy
  scene_id: area_01
  orientation: upper_left_x_right_y_down
  alignment: declared_same_grid
  unit: m
  nodata: -9999
  provenance:
    source: "Describe the elevation product and reference here"
illumination:
  path: ../data/external/light.npy
  scene_id: area_01
  orientation: upper_left_x_right_y_down
  alignment: declared_same_grid
  unit: fraction
  provenance:
    source: "Describe the illumination measurement and time window here"
~~~

Add an **image** and/or **detections** block to that example. To use a detector, supply an image and a **detector** block with **backend: classical** or **backend: lunar_yolo**. For full scoring, provide the DEM and either a supplied illumination layer or image from which the snapshot proxy can be computed. Set **settings.mode: limited** to explicitly allow incomplete terrain or illumination evidence. Crater coverage remains required. The JSON records missing components and effective weights. A candidate missing coverage in an active layer is excluded from ranking.

### Legacy CSV

~~~sh
python -m mission_analysis.cli analyze --config configs/legacy.yaml --output outputs/legacy
~~~

This renders a coordinate-only canvas with an explicit **xyxy** interpretation on a 416 × 416 reference grid. The reference dimensions come from sample tiles in Crater Explorer. The CSV rows match its checked-in export, but the exact corresponding raster, box format and whether the file includes more than one tile remain unresolved. The local Mars JPEG matches the upstream demo JPEG by SHA-256. The upstream server returns a canned image list and CSV, which does not establish the row-to-image relationship. The app exports the uncertainty and uses no legacy overlay on imagery. [Crater Explorer export](https://github.com/firestarx35/Crater-Explorer/blob/f90946e53268bdbec246c3e02ed2f2ace212e8d5/static/csv/pred_data.csv) · [Server source](https://github.com/firestarx35/Crater-Explorer/blob/f90946e53268bdbec246c3e02ed2f2ace212e8d5/server/main.py)

### Optional public lunar example

Save the public PNG as **data/external/gb_center_thumb.png** using the command below or your browser. Its SHA-256 is **ff2ced14fba81a43fa123db2331c9d60ad5fe4a146c5fe87cd22de3110bd2ce7**. This is the reduced Giordano Bruno NAC mosaic credited to NASA/GSFC/Arizona State University. The example treats it as an uncalibrated display raster and uses limited scoring with a snapshot brightness proxy. [Image source and credits](https://lroc.im-ldi.com/images/623)

~~~sh
python -c "from pathlib import Path; from urllib.request import urlretrieve; p=Path('data/external/gb_center_thumb.png'); p.parent.mkdir(parents=True, exist_ok=True); urlretrieve('https://lroc.im-ldi.com/news/uploads/gb_center_thumb.png', p)"
python -m mission_analysis.cli analyze --config configs/public-lunar.yaml --output outputs/public-lunar
~~~

### Optional lunar-trained inference and evaluation

The optional YOLO26s checkpoint was fine-tuned on LU3M6TGT crater boxes from LROC WAC patches. The adapter accepts a pinned MIT-licensed weight artifact and checks its SHA-256 before loading. The model uses Ultralytics letterboxing and input scaling and returns image-space XYXY boxes with confidence. The Ultralytics runtime has separate AGPL-3.0 or enterprise terms. This integration uses one model pass over the image at the requested input size. Large scenes should be prepared as separately registered crops. Performance can vary considerably from the checkpoint's training domain and scale. [Model card](https://huggingface.co/huseyincavus/lunar-trn-ft-real) · [Ultralytics license terms](https://www.ultralytics.com/license)

~~~sh
python -m pip install -r requirements-learned.txt
python -m mission_analysis.cli download-model --weights models/best.pt
python -m mission_analysis.cli analyze --config configs/public-lunar-yolo.yaml --output outputs/public-lunar-yolo
~~~

For fine-tuning or evaluation, obtain annotated single-class YOLO data with region or scene identifiers. The source dataset and usage terms are documented by the model authors. Create a UTF-8 manifest with headers **image,source_scene** and one image path, relative to the dataset root, per row. Keep neighboring or overlapping crops in the same group. Store each image under **images/**, with its corresponding YOLO text file under **labels/** and the same relative stem. Use empty label files for verified negative images. The splitter reserves whole groups and records their assignments and the manifest hash. For an independent evaluation of the shipped checkpoint, use regions held out from its original training as well. [Dataset provenance and terms](https://huggingface.co/datasets/huseyincavus/lunar-trn-datasets)

~~~sh
python scripts/prepare_yolo_split.py --manifest data/external/labels-manifest.csv --root data/external/lunar-yolo --output outputs/model-split --seed 23
yolo detect train cfg=configs/train-yolo.yaml
yolo detect val model=runs/craters/scene-disjoint/weights/best.pt data=outputs/model-split/dataset.yaml split=test imgsz=1024 conf=0.001 device=cpu workers=0
~~~

The training configuration starts from the pinned lunar checkpoint. For validation of the published checkpoint alone, use **model=models/best.pt** in the validation command. A separately trained model can provide a CSV through the supplied-input path or implement the **Detector** protocol in **mission_analysis/detection.py** and return canonical **Detections**. The bundled learned adapter intentionally accepts only its pinned artifact. This project ran inference smoke checks. Accuracy, precision, recall and mAP remain unmeasured here.

## Architecture and exports

- **scene.py**, **inputs.py**, and **craters.py** validate the inputs and transform detections into full bounding boxes on a shared local grid.
- **detection.py**, **learned.py**, **terrain.py**, and **illumination.py** provide evidence and explicit coverage.
- **candidates.py**, **scoring.py**, and **pipeline.py** generate footprints, apply hard constraints first, then score eligible footprints across all profiles.
- **cli.py** and **web.py** use the same pipeline. The browser interface lives in **frontend/** and is served by FastAPI on localhost. It uses standard HTML, CSS and JavaScript without a separate build step. **exports.py** provides the CLI reports and map.

The candidate CSV contains coordinates, status, rejection reasons, measurements, and the selected profile's scores and contributions. The JSON includes all profiles, data fingerprints, units, parameters, evidence types, missing components, and effective weights. Re-run with the same source files and configuration, using the hashes to check the files. The PNG shows rank, coverage status, and mapped crater boxes. For the exact formulas, limitations, and verification record, see [Methodology](docs/METHODOLOGY.md) and [Project status](PROJECT_STATUS.md).
