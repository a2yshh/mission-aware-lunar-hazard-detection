"""Portable reports and a consistent map for CLI and Streamlit."""
import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Rectangle
import numpy as np


def candidate_rows(report, mission):
    ranks = {site_id: rank for rank, site_id in enumerate(report["rankings"][mission], 1)}
    for site in report["candidates"]:
        row = {key: val for key, val in site.items() if key not in
               {"flags", "reasons", "component_scores", "mission_scores"}}
        mission_result = site["mission_scores"].get(mission, {})
        row.update(mission=mission, rank=ranks.get(site["id"]), score=mission_result.get("score"),
                   reasons="; ".join(site["reasons"]), flags="; ".join(site["flags"]))
        for key in ("crater_safety", "terrain", "illumination"):
            row[f"{key}_score"] = site["component_scores"].get(key)
            row[f"{key}_contribution"] = mission_result.get("contributions", {}).get(key)
        yield row


def csv_bytes(report, mission=None):
    rows = list(candidate_rows(report, mission or report["settings"]["mission"]))
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def json_bytes(report):
    return (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


MAP_LOCK = Lock()


def map_png(analysis, mission=None, *, craters=True, terrain=False, illumination=False,
            eligibility=True):
    # Matplotlib's font cache and rendering state are shared by Streamlit threads.
    with MAP_LOCK:
        return _render_map(analysis, mission, craters, terrain, illumination, eligibility)


def _render_map(analysis, mission, craters, terrain, illumination, eligibility):
    report, grid = analysis.report, analysis.scene.grid
    settings = report["settings"]
    mission = mission or settings["mission"]
    rank = {key: i for i, key in enumerate(report["rankings"][mission], 1)}
    panel = "#18222c"
    ink = "#e8edf2"
    fig = Figure(figsize=(10, 6.5), facecolor="#101820", layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(facecolor=panel)
    if analysis.scene.image is not None:
        source = analysis.scene.image
        rgba = np.dstack((source.rgb, source.valid.astype(np.uint8) * 255))
        ax.imshow(rgba, extent=grid.extent, interpolation="nearest")
        base = "Synthetic scene" if analysis.scene.kind == "synthetic" else "Source imagery"
    else:
        ax.grid(color="#526170", alpha=.35)
        base = "Coordinate canvas · no source image"
    if terrain and analysis.slope is not None:
        shaded = ax.imshow(analysis.slope, extent=grid.extent, cmap="magma", alpha=.6,
                           interpolation="nearest", vmin=0, vmax=settings["max_slope_deg"])
        bar = fig.colorbar(shaded, ax=ax, fraction=.031, pad=.025, label="Slope (deg)", extend="max")
        bar.ax.tick_params(colors=ink)
        bar.ax.yaxis.label.set_color(ink)
    if illumination and analysis.illumination is not None:
        shaded = ax.imshow(analysis.illumination.values, extent=grid.extent, cmap="cividis",
                           alpha=.58, interpolation="nearest", vmin=0, vmax=1)
        method = analysis.illumination.method
        label = "Brightness proxy" if method == "image_brightness_snapshot_proxy" else "Illumination fraction"
        bar = fig.colorbar(shaded, ax=ax, fraction=.031, pad=.025, label=label)
        bar.ax.tick_params(colors=ink)
        bar.ax.yaxis.label.set_color(ink)
    legend = []
    if craters and analysis.scene.detections is not None:
        boxes = analysis.scene.detections.boxes
        for box in boxes:
            width, height = box.xmax - box.xmin, box.ymax - box.ymin
            ax.add_patch(Rectangle((box.xmin, box.ymin), width, height,
                                   facecolor="#ff7866", alpha=.22, zorder=3))
            ax.add_patch(Rectangle((box.xmin, box.ymin), width, height,
                                   fill=False, edgecolor="#ff8c78", linewidth=1, zorder=4))
        if boxes:
            legend.append(Patch(facecolor="#ff8c78", label="Crater exclusion box"))
    if eligibility:
        for status, color, marker, label in (
            ("eligible", "#a9d9e3", ".", "Eligible center"),
            ("rejected", "#ff9279", "x", "Hazard rejection"),
            ("insufficient_data", "#ffdf85", "+", "Insufficient data"),
        ):
            xy = [(site["x"], site["y"]) for site in report["candidates"] if site["status"] == status]
            if xy:
                ax.scatter(*zip(*xy), c=color, marker=marker, s=19, linewidths=.8, zorder=5)
                legend.append(Line2D([0], [0], color=color, marker=marker, ls="", label=label))
    for site in report["candidates"]:
        if site["id"] not in rank:
            continue
        x, y = site["x"], site["y"]
        ax.add_patch(Circle((x, y), settings["radius"], edgecolor="#73f2d3", linewidth=1.7,
                            facecolor=(.10, .76, .68, .24), zorder=6))
        ax.text(x, y, str(rank[site["id"]]), color="white", ha="center", va="center",
                weight="bold", fontsize=10, zorder=7,
                bbox={"facecolor": "#184b48", "edgecolor": "none", "boxstyle": "circle,pad=.16"})
    if rank:
        label = "Ranked footprint (limited)" if report["assessment_mode"] == "limited" else "Ranked footprint"
        legend.append(Patch(edgecolor="#73f2d3", facecolor="#295e59", label=label))
    if legend:
        ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3,
                  frameon=False, labelcolor=ink, fontsize=9)
    mode = report["assessment_mode"].replace("_", " ")
    title = mission.replace("_", " ").title() + " profile" + f"  /  {mode.title()}"
    ax.set_title(f"{base}\n{title}", loc="left", color=ink, linespacing=1.5, pad=12)
    ax.set(xlim=grid.extent[:2], ylim=grid.extent[2:], aspect="equal",
           xlabel=f"x ({grid.unit})", ylabel=f"y ({grid.unit})")
    ax.tick_params(colors=ink)
    ax.xaxis.label.set_color(ink)
    ax.yaxis.label.set_color(ink)
    for spine in ax.spines.values():
        spine.set_color("#526170")
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=130, metadata={"Software": "mission_analysis"})
    return buffer.getvalue()


def write_exports(analysis, destination):
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=True)
    files = {"candidates.csv": csv_bytes(analysis.report), "assessment.json": json_bytes(analysis.report),
             "map.png": map_png(analysis)}
    for name, data in files.items():
        with NamedTemporaryFile(dir=output, delete=False) as temporary:
            temp_path = Path(temporary.name)
            temporary.write(data)
        try:
            os.replace(temp_path, output / name)
        finally:
            temp_path.unlink(missing_ok=True)
