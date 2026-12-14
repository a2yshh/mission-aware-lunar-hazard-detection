# Mission-aware lunar landing-site assessment

A research prototype for comparing candidate landing sites on a lunar scene. The pipeline screens the entire landing footprint for crater overlap, terrain limits, and missing coverage before applying mission preferences. The browser app compares the same scene across standard, solar rover, and science profiles and exports the results.

![Browser dashboard showing the synthetic scene, crater exclusions, and ranked landing footprints](docs/web-demo.png)

## Run the web app

Requires **Python 3.12**. Clone the repository, then run the commands for your system from the repository folder.

~~~sh
git clone https://github.com/a2yshh/mission-aware-lunar-hazard-detection.git
cd mission-aware-lunar-hazard-detection
~~~

**Windows PowerShell**

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m mission_analysis.web
~~~

**Linux**

~~~bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m mission_analysis.web
~~~

Open [http://127.0.0.1:8766](http://127.0.0.1:8766). The synthetic demo loads automatically. Switch mission profiles to compare rankings, toggle map layers, or click **Configure run** to upload a scene. The demo runs offline after dependency installation.

In the demo, **51 of 60 footprints** pass the hard constraints. The solar rover profile ranks the brighter site at **(90, 6) m** first, while the science profile ranks the flatter site at **(6, 6) m** first. The footprint at **(54, 30) m** intersects the crater and is excluded for every mission.

## Run the CLI or tests

With your virtual environment activated, run:

~~~sh
python -m mission_analysis.cli demo --output outputs/demo
python -m mission_analysis.cli analyze --config configs/demo.yaml --output outputs/analysis
python -m mission_analysis.cli analyze --config configs/restrictive.yaml --output outputs/restrictive
python -m pytest -q
~~~

You can also use the virtual-environment Python executable shown above in place of **python**. Each CLI run writes **candidates.csv**, **assessment.json**, and **map.png**. The restrictive configuration demonstrates a valid result with zero eligible sites.

## Bring your own data

| Input | Supported format |
|---|---|
| Imagery | Single-frame 8-bit grayscale or RGB(A) PNG, JPEG, or TIFF. |
| Crater detections | CSV with declared **xyxy**, **xywh**, or **cxcywh** boxes in pixels or normalized units. Image-based detection is also available. |
| Elevation | Aligned 2-D NumPy array with declared elevation units and physical pixel scales. |
| Illumination | Aligned 2-D NumPy array of fractions. Imagery can supply a brightness proxy for a single snapshot. |
| Coverage | Optional aligned 2-D NumPy detection mask. Unavailable coverage excludes affected footprints. |

The standard, solar rover, and science profiles use different weights for crater clearance, terrain suitability, and illumination. A limited assessment explicitly records missing evidence and uses renormalized weights. The science profile measures terrain suitability as part of the landing assessment.

- [Usage and data formats](docs/USAGE.md) covers YAML configuration, the legacy CSV, and optional public lunar data and model weights.
- [Methodology](docs/METHODOLOGY.md) describes coordinate geometry, hard constraints, and scoring.
- [Project status](PROJECT_STATUS.md) records the verification and remaining evidence gaps.

The browser frontend is in [frontend/](frontend/). The [FastAPI server](mission_analysis/web.py) and [CLI](mission_analysis/cli.py) call the same [analysis pipeline](mission_analysis/pipeline.py). The browser interface requires no separate JavaScript build.

## Research limits

The detector outputs and thresholds are experimental. Detection accuracy and spacecraft safety thresholds remain unvalidated, and one image cannot establish long-term solar availability. The bundled legacy CSV is available as a coordinate-only example with a declared, unverified box interpretation.
