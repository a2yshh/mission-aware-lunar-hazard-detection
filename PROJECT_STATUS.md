# Project status

Implementation starts from **feature/ml-model** at **551b347**. The implementation branch was created in a separate clean checkout because the earlier checkout contains unpublished candidate, scoring and terrain experiments and a Mars image. That working copy and its untracked assets were preserved.

| Capability | Verification and status |
|---|---|
| Supplied detections | Verified all three explicit box representations, nonsquare normalized inputs, anisotropic scales, malformed boxes, confidence, missing coverage, and the 115-row legacy import. |
| Classical image detector | Verified a synthetic ring produces content-dependent detections and a flat image produces a valid empty result. The LROC Giordano Bruno display raster produced 208 experimental boxes and 92 eligible candidates in limited mode with its documented thresholds. |
| Learned detector | Verified download and SHA-256 of the pinned lunar YOLO26s artifact. The CPU smoke run produced one detection on the LROC example and 196 eligible candidates in limited mode. The output count is an execution observation and supplies no accuracy measure. |
| Terrain | Verified calibrated array DEMs, unequal spacing, flat and inclined planes, planar detrending, slope and roughness rejection, incompatible units, and nodata. |
| Illumination | Verified supplied fractions and the image-luma snapshot proxy. Missing layers and unknown pixels produce explicit assessment states. |
| Ranking | Verified eligibility precedes scoring, profile-dependent ordering on the same scene, deterministic ties and separation, and empty results. The offline demo has 51 eligible of 60 candidates, and the restrictive run has zero eligible. |
| Web app and CLI | The FastAPI web app serves a standalone browser interface. Automated tests cover demo parity with the CLI, uploads, and invalid metadata. CI is configured for Windows and Linux. |
| Exports | Verified reproducible JSON, CSV and PNG from the direct demo and YAML demo commands, with ranking, reasons, thresholds, evidence and provenance. |

## Outstanding evidence and optional extensions

- Independent, annotated lunar scenes with source-region IDs are needed to measure detection quality and validate transfer to a target mission scale. The model split helper and fine-tuning and evaluation commands are available. Neither model accuracy nor mission threshold validation was measured here.
- The bundled CSV matches the public Crater Explorer export row-for-row, and the local Mars image matches the public demo JPEG byte-for-byte. The CSV lacks per-record image identifiers and the public server uses canned test fixtures. Comparisons against the upstream annotated preview tiles did not establish a reliable pairing. The legacy study uses an explicitly assumed normalized XYXY interpretation on a 416 × 416 reference canvas and omits the background image. The original run artifacts or exporter revision that establishes geometry and per-row pairing would resolve the ambiguity. [Upstream repository](https://github.com/firestarx35/Crater-Explorer)
- Native GeoTIFF inputs, map projection and long-term illumination modeling are outside the implemented workflow. Pre-register your rasters on one grid and provide arrays and physical scales for this version.
- The public scene and model are optional external assets. The synthetic example has no external dependencies after installing the Python packages.
