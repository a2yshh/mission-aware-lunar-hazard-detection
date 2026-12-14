# Assessment methodology

## Scene and spatial contract

The common scene grid is axis-aligned, with image-edge origin at the upper left and x rightward and y downward. Cell (row, column) covers the rectangle from (column, row) to (column + 1, row + 1) in pixel coordinates. Its center is at the half-pixel offset. The domain includes the image edge. Feet or degrees of longitude and latitude are outside this contract. Convert and register geospatial data before export to **.npy**. The app checks the declared scene, orientation, registration, shape and physical scales where available. File agreement cannot independently establish that externally prepared rasters are co-registered.

First multiply normalized x values by the original width and normalized y values by the original height. Then turn **xyxy** (opposite edges), **xywh** (upper left and size), or **cxcywh** (center and size) into full axis-aligned boxes. The canonical fields are xmin, ymin, xmax and ymax in the active distance units, with optional confidence carried as evidence. Horizontal and vertical coordinates are scaled independently by dx and dy when both are provided. All Euclidean measurements then use the same local metric plane. Uncalibrated scenes use a pixel coordinate plane, without geographic coordinates. A small tolerance permits floating-point error at scene edges.

The candidate grid uses centers spaced by the configured distance, with the first center one-half spacing from each edge. A scene axis shorter than the spacing contributes its midpoint. Centers are identified by padded one-based row and column in scan order. The footprint is a disk in active distance units. It is a physical circle on a calibrated scene, including when the corresponding pixel footprint is elliptical.

## Eligibility

For each candidate and box, take the Euclidean distance from the candidate center to the nearest point of the closed rectangle and subtract the footprint radius. The minimum across boxes is the crater clearance. An overlap or tangency has clearance at most zero. A positive clearance below the buffer also rejects the candidate. The visualization draws the exact rectangles; the buffer is applied as distance from them. The complete footprint must fit inside the scene boundary, and every raster cell touching the disk must be covered in each active layer. This is a conservative coverage test. Expert threshold choices, a grid size small enough to sample relevant sites, and additional hazards such as boulders and regolith properties remain outside this prototype's validation.

Missing detections, valid empty results, failed detectors, and a mask containing unknown areas are distinct. A valid empty set leaves no detected exclusion to penalize within declared coverage and therefore saturates the crater clearance component. The clearance measurement is null and the report flags the empty detection set. A missing or failed detector bars every candidate from ranking. Candidate-specific coverage gaps bar that candidate even in limited mode. For an unassessed scene-wide terrain or illumination component, limited mode restricts the evaluation to a shared set of available components across all eligible candidates. Full mode requires all three components. A full result may use a declared image proxy for the illumination component and carries that flag.

## Terrain and illumination

The DEM's elevations are converted to meters. Gradients use central differences in the raster interior and one-sided differences at the edges. The slope is **degrees(atan(hypot(dz/dx, dz/dy)))** using calibrated horizontal spacings. The footprint's worst sampled slope is the maximum across all intersected cells. A missing cell in a required gradient stencil can make terrain unavailable for nearby candidates.

Roughness is the root-mean-square elevation residual after fitting a least-squares plane to the centers of intersected, valid cells. A tilted plane has near-zero detrended roughness but retains its slope. Footprints with fewer than three non-collinear samples lack sufficient terrain resolution. Either terrain measurement above its configured limit rejects the footprint.

Supplied illumination is a per-cell fraction from the source layer. Without a layer, display-space luma is **(0.2126 R + 0.7152 G + 0.0722 B) / 255**. Pixels at or above the brightness threshold receive 1 and the others receive 0. The result is a single-image non-shadow proxy affected by reflectance and exposure. For either input, the footprint fraction is the arithmetic mean over cells intersected by the disk. This is a cell-sampled approximation, with all touched cells counted equally. Resolution matters near a shadow or footprint edge. The prototype does not estimate temporal solar availability or model cast shadows.

## Scoring and rank selection

For eligible candidates, crater clearance increases linearly from **0 points at the buffer** to **100 at the clearance saturation distance**. Terrain is **100 × max(0, 1 − max(slope / slope limit, roughness / roughness limit))**. Illumination is **100 × illumination fraction**. The thresholds and radii are illustrative prototype parameters. The terrain thresholds apply whenever a DEM is active regardless of mission weights.

| Profile | Crater clearance | Terrain suitability | Illumination |
|---|---:|---:|---:|
| Standard | 0.50 | 0.30 | 0.20 |
| Solar rover | 0.40 | 0.20 | 0.40 |
| Science | 0.40 | 0.40 | 0.20 |

The science profile prioritizes terrain suitability and makes no assessment of geological science value. Set **settings.mission_weights** in YAML to map a profile name to **crater_safety**, **terrain**, and **illumination** weights. All three weights must be finite and nonnegative with a positive sum. Profiles normalize to unit total. Limited mode renormalizes only available weights. A profile with zero weight on every available component yields no ranking. The weighted sum and the contribution from each component are retained at full precision. Scores are sorted descending, then by candidate ID ascending. The selection walks this order and accepts centers at least the configured separation from every previously selected center until top K is reached. All failed and unassessed candidates remain in the export with their rejection reasons.

## Detection methods

Supplied predictions are accepted as provided after format, extent, confidence, alignment, and coverage checks. They can have missed or spurious hazards. The classical detector converts to display luma, boosts local contrast with CLAHE, smooths with a Gaussian, finds circular proposals with a gradient Hough transform, filters them by sampled Canny edge support and valid image extent, and suppresses overlapping boxes. Parameters are saved in the output. The baseline expects a crop of at most 1,800 pixels per side. It can miss partial, faint, sharply oblique or edge-clipped rims and can confuse other circular structures for craters. The absence of predictions does not show the absence of hazards.

The separately installed YOLO backend uses a content-hashed, externally trained lunar checkpoint. YOLO predictions are in pixels before application scaling. The model card identifies the training domain as LROC WAC patches and documents limits on transfer and small crater detection. Both detector backends are experimental. [Checkpoint methods and limitations](https://huggingface.co/huseyincavus/lunar-trn-ft-real)
