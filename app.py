"""Streamlit interface for the shared lunar assessment."""
from io import BytesIO
from pathlib import Path

from PIL import Image as PilImage
import streamlit as st

from mission_analysis.craters import FORMATS, load_craters
from mission_analysis.demo import demo_scene, demo_settings
from mission_analysis.detection import ClassicalDetector
from mission_analysis.exports import candidate_rows, csv_bytes, json_bytes, map_png
from mission_analysis.inputs import INPUT_ERRORS, decode_image, detection_coverage, read_layer
from mission_analysis.inputs import run_detector, source_record
from mission_analysis.learned import LunarYoloDetector
from mission_analysis.pipeline import Scene, Settings, assess
from mission_analysis.scene import Grid
from mission_analysis.scoring import MISSION_WEIGHTS

PROFILE_LABELS = {"standard": "Standard", "solar_rover": "Solar rover", "science": "Science"}
MODEL_PATH = Path(__file__).parent / "models" / "best.pt"
PROTOTYPE_HELP = "Distances use local meters when both pixel scales are supplied, otherwise pixels."


def optional_number(label, **kwargs):
    return st.number_input(label, value=None, **kwargs)


def uploaded_scene():
    imagery = st.file_uploader("Source imagery", type=["png", "jpg", "jpeg", "tiff", "tif"])
    sources = ["Supplied crater CSV", "Experimental classical detector", "No crater input"]
    if MODEL_PATH.is_file():
        sources.insert(2, "Experimental lunar YOLO")
    crater_source = st.selectbox("Crater input", sources)
    table = coverage = fmt = coords = None
    detection_source = ""
    if crater_source == "Supplied crater CSV":
        table = st.file_uploader("Crater predictions", type=["csv"])
        coverage = st.file_uploader("Detection coverage mask (.npy, optional)", type=["npy"])
        left, right = st.columns(2)
        fmt = left.selectbox("Bounding-box format", FORMATS, index=None,
                             help="Choose the format declared by your export.")
        coords = right.selectbox("Detection coordinate units", ["pixels", "normalized"], index=None)
        detection_source = st.text_input("Prediction source", placeholder="Detector or catalogue name")
    dem = st.file_uploader("Elevation array (.npy, optional)", type=["npy"])
    light = st.file_uploader("Illumination fractions (.npy, optional)", type=["npy"])
    scene_id = st.text_input("Scene ID", placeholder="Unique ID for this grid")
    width = height = None
    if not imagery:
        left, right = st.columns(2)
        width = left.number_input("Source width (px)", value=None, min_value=1, step=1)
        height = right.number_input("Source height (px)", value=None, min_value=1, step=1)
    st.caption("Origin is the upper-left image edge. x increases right and y increases down.")
    dx = dy = None
    if st.checkbox("Use physical pixel scales (required for elevation)"):
        left, right = st.columns(2)
        dx = left.number_input("Horizontal scale (m/px)", value=None, min_value=1e-9, format="%.6f")
        dy = right.number_input("Vertical scale (m/px)", value=None, min_value=1e-9, format="%.6f")
        if dx is None or dy is None:
            dx = 0 if dx is None else dx
            dy = 0 if dy is None else dy
    elevation_unit = dem_nodata = light_nodata = None
    if dem:
        elevation_unit = st.selectbox("Elevation units", ["m", "km", "cm"])
        dem_nodata = optional_number("Elevation nodata (optional)")
    if light:
        light_nodata = optional_number("Illumination nodata (optional)")
    same_grid = not (table or dem or light) or st.checkbox(
        "I confirm the supplied layers use this exact scene grid and orientation")
    return dict(imagery=imagery, crater_source=crater_source, table=table, coverage=coverage,
                fmt=fmt, coords=coords, detection_source=detection_source, dem=dem, light=light,
                scene_id=scene_id, width=width, height=height, dx=dx, dy=dy,
                elevation_unit=elevation_unit, dem_nodata=dem_nodata, light_nodata=light_nodata,
                same_grid=same_grid)


def build_uploaded(form):
    if not form["same_grid"]:
        raise ValueError("Confirm registration before analyzing the supplied layers")
    imagery = form["imagery"]
    width, height = form["width"], form["height"]
    if imagery:
        with PilImage.open(BytesIO(imagery.getvalue())) as image:
            width, height = image.size
    grid = Grid(form["scene_id"], width, height, form["dx"], form["dy"])
    scene = Scene(grid)
    if imagery:
        scene.image = decode_image(imagery.getvalue(), grid, imagery.name)
    source = form["crater_source"]
    if source == "Supplied crater CSV":
        table, mask = form["table"], form["coverage"]
        if table is None or not form["detection_source"].strip():
            raise ValueError("Upload the predictions CSV and name its source")
        provenance = {"name": table.name, "kind": "user_supplied", "source": form["detection_source"]}
        coverage = None
        if mask:
            raw = mask.getvalue()
            coverage = detection_coverage(raw, grid, mask.name)
            provenance["coverage_source"] = source_record(raw, mask.name)
        scene.detections = load_craters(table.getvalue(), grid, bbox_format=form["fmt"],
                                        coordinates=form["coords"], provenance=provenance,
                                        coverage=coverage)
    elif source == "Experimental classical detector":
        run_detector(scene, ClassicalDetector())
    elif source == "Experimental lunar YOLO":
        run_detector(scene, LunarYoloDetector(MODEL_PATH))
    dem, light = form["dem"], form["light"]
    if dem:
        scene.dem = read_layer(dem.getvalue(), grid, dem.name, unit=form["elevation_unit"],
                               method="supplied_elevation", nodata=form["dem_nodata"])
    if light:
        scene.illumination = read_layer(light.getvalue(), grid, light.name, unit="fraction",
                                        method="supplied_illumination", nodata=form["light_nodata"])
    return scene


def settings_form(defaults, synthetic):
    with st.form("analysis_settings", border=False):
        st.subheader("Assessment settings")
        a, b, c = st.columns(3)
        mission = a.selectbox("Mission profile", tuple(MISSION_WEIGHTS),
                              format_func=PROFILE_LABELS.get)
        mode = b.selectbox("Required evidence", ("full", "limited"),
                           format_func={"full": "Require all inputs",
                                        "limited": "Allow limited assessment"}.get)
        restrictive = c.checkbox("Restrictive demo", disabled=not synthetic,
                                 help="Raises the buffer so the demo yields zero eligible footprints.")
        a, b, c = st.columns(3)
        radius = a.number_input("Footprint radius", min_value=.001, value=float(defaults.radius))
        spacing = b.number_input("Grid spacing", min_value=.001, value=float(defaults.spacing))
        buffer = c.number_input("Crater buffer", min_value=0., value=float(defaults.crater_buffer))
        a, b, c = st.columns(3)
        clearance = a.number_input("Clearance saturation distance", min_value=.001,
                                   value=float(defaults.clearance_target))
        slope = b.number_input("Maximum slope (deg)", min_value=.001, max_value=90., value=15.)
        roughness = c.number_input("Maximum roughness (m RMS)", min_value=.001, value=.5)
        a, b, c = st.columns(3)
        top = a.number_input("Recommendation count", min_value=1, max_value=100, value=5)
        separation = b.number_input("Minimum center separation", min_value=0.,
                                    value=float(defaults.separation))
        threshold = c.number_input("Brightness threshold", min_value=0., max_value=1., value=.35)
        st.caption(PROTOTYPE_HELP + " Limits are illustrative prototype settings.")
        submitted = st.form_submit_button("Run assessment", type="primary")
    if not submitted:
        return None
    if restrictive and synthetic:
        buffer, clearance = 200., 230.
    return Settings(radius=radius, spacing=spacing, crater_buffer=buffer, clearance_target=clearance,
                    max_slope_deg=slope, max_roughness_m=roughness, top_k=top, separation=separation,
                    mode=mode, mission=mission, shadow_threshold=threshold)


def show_result(analysis):
    report = analysis.report
    mission = st.selectbox("View rankings for", tuple(report["rankings"]),
                           index=list(report["rankings"]).index(report["settings"]["mission"]),
                           format_func=PROFILE_LABELS.get, key="result_mission")
    ranks = report["rankings"][mission]
    a, b, c = st.columns(3)
    a.metric("Candidates evaluated", len(report["candidates"]))
    b.metric("Eligible footprints", report["eligible_count"])
    c.metric("Ranked for this profile", len(ranks))
    if report["assessment_mode"] == "limited":
        st.warning("Limited ranking. Missing evidence: " + ", ".join(report["missing_components"]))
    elif report["assessment_mode"] == "insufficient_data":
        st.warning("Insufficient evidence. Missing: " + ", ".join(report["missing_components"]))
    if not ranks:
        st.info("This profile returned no ranked footprints. See assessment details for the reasons.")
    provenance = report["provenance"]
    st.caption("Detection status: " + provenance["detections"]["status"].replace("_", " "))
    if provenance["detections"]["error"]:
        st.error(provenance["detections"]["error"])
    if provenance["detections"]["status"] == "valid_empty":
        st.info("No craters were detected in declared coverage. Hazards may still be present.")
    illumination_method = provenance["illumination"]
    if illumination_method and illumination_method["method"] == "image_brightness_snapshot_proxy":
        st.info("Illumination uses a single-image brightness proxy. Long-term solar availability is unknown.")

    scene_tab, sites_tab, detail_tab = st.tabs(["Scene map", "Site comparison", "Assessment details"])
    with scene_tab:
        st.subheader("Scene map")
        a, b, c, d = st.columns(4)
        craters = a.checkbox("Crater boxes", True, disabled=analysis.scene.detections is None)
        terrain = b.checkbox("Slope layer", disabled=analysis.slope is None)
        light = c.checkbox("Illumination", disabled=analysis.illumination is None)
        eligibility = d.checkbox("Eligibility", True)
        figure = map_png(analysis, mission, craters=craters, terrain=terrain,
                         illumination=light, eligibility=eligibility)
        st.image(figure, width="stretch")
    with sites_tab:
        st.subheader("Mission ranking comparison")
        st.caption("The science profile gives more weight to terrain suitability.")
        st.dataframe([{"Profile": PROFILE_LABELS.get(key, key), "First footprint": ids[0] if ids else None,
                       "Ranked footprints": ", ".join(ids)} for key, ids in report["rankings"].items()],
                     hide_index=True, width="stretch")
        rows = [row for row in candidate_rows(report, mission) if row["rank"] is not None]
        if rows:
            best = sorted(rows, key=lambda row: row["rank"])
            st.dataframe([{key: round(value, 3) if isinstance(value, float) else value
                           for key, value in row.items() if key not in
                           ("flags", "reasons", "mission", "eligible", "status", "assessment_mode")}
                          for row in best], hide_index=True, width="stretch")
            selected = st.selectbox("Inspect footprint", best, format_func=lambda row: row["id"])
            contributions = [{"Evidence": key.replace("_", " ").title(),
                              "Weight used": round(weight, 4),
                              "Points": (round(selected[f"{key}_contribution"], 3)
                                         if selected[f"{key}_contribution"] is not None else None)}
                             for key, weight in report["effective_weights"][mission].items()]
            st.dataframe(contributions, hide_index=True)
    with detail_tab:
        st.write("Eligibility and coverage")
        st.json(report["rejection_counts"])
        st.write("Evidence provenance and assessment flags")
        st.json({"provenance": provenance, "flags": report["flags"],
                 "effective_weights": report["effective_weights"][mission]})
        inspect = st.selectbox("Candidate ID", report["candidates"], format_func=lambda site: site["id"])
        st.json(inspect)
    st.caption("Downloads reflect the selected profile and map overlays.")
    a, b, c = st.columns(3)
    display_report = dict(report, settings=dict(report["settings"], mission=mission),
                          outcome=("recommendations_available" if report["assessment_mode"] == "full"
                                   else "limited_ranking_available") if ranks else (
                                       "no_positive_weight_for_available_components"
                                       if report["eligible_count"] else "no_eligible_candidates"))
    a.download_button("Candidate CSV", csv_bytes(report, mission), "candidates.csv", "text/csv")
    b.download_button("Assessment JSON", json_bytes(display_report), "assessment.json", "application/json")
    c.download_button("Annotated PNG", figure, "map.png", "image/png")


st.set_page_config(page_title="Lunar Landing Site Assessment", layout="wide")
st.title("Lunar landing-site assessment")
st.caption("Research prototype for comparing landing footprints and mission preferences.")
source = st.radio("Study area", ("Synthetic demonstration", "Upload a scene"), horizontal=True)
synthetic = source == "Synthetic demonstration"
if synthetic:
    st.info("The offline example uses a fictitious crater, an analytic elevation model, and assigned illumination.")
else:
    with st.expander("Scene inputs and registration", expanded=True):
        form = uploaded_scene()

try:
    requested = settings_form(demo_settings() if synthetic else Settings(), synthetic)
    if requested is not None:
        st.session_state.pop("analysis", None)
        st.session_state.pop("result_mission", None)
        with st.spinner("Evaluating candidate footprints"):
            scene = demo_scene() if synthetic else build_uploaded(form)
            st.session_state.analysis = (source, assess(scene, requested))
except INPUT_ERRORS as error:
    st.session_state.pop("analysis", None)
    st.error(str(error))

saved = st.session_state.get("analysis")
if saved and saved[0] == source:
    show_result(saved[1])
