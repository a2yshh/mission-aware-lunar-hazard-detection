import { drawMap, loadPreviews } from "./map.js";

const $ = (id) => document.getElementById(id);
const form = $("settings-form");
const dialog = $("settings-dialog");
const labels = { standard: "Standard", solar_rover: "Solar rover", science: "Science" };
const components = { crater_safety: "Crater clearance", terrain: "Terrain", illumination: "Illumination" };
const fields = ["radius", "spacing", "crater_buffer", "clearance_target", "max_slope_deg",
  "max_roughness_m", "top_k", "separation", "shadow_threshold"];
const fileKeys = ["image", "detections", "coverage", "dem", "illumination"];
let options, report, images = {}, sites = new Map(), mission, selected;
let running = false;

function element(tag, text, className) {
  const node = document.createElement(tag);
  node.textContent = text;
  if (className) node.className = className;
  return node;
}

function title(key) {
  return key.replaceAll("_", " ");
}

function display(value, digits = 2) {
  return value == null ? "Unavailable" : Number(value.toFixed(digits)).toLocaleString("en-US");
}

function notify(text) {
  $("notification").textContent = text;
  $("notification").hidden = !text;
}

function defaults(source) {
  for (const [key, value] of Object.entries(options[source + "_defaults"])) {
    if (key !== "mission_weights") form.elements[key].value = value;
  }
}

function switchDetector() {
  const area = $("detection-fields");
  area.disabled = area.hidden = $("detector").value !== "supplied";
}

function switchSource() {
  const upload = $("source").value === "upload";
  $("upload-fields").disabled = $("upload-fields").hidden = !upload;
  $("restrictive-row").hidden = upload;
  switchDetector();
}

function requestFromForm() {
  const input = new FormData(form);
  const source = input.get("source");
  const settings = Object.fromEntries(fields.map((key) => [key, Number(input.get(key))]));
  settings.mission = input.get("mission");
  settings.mode = input.get("mode");
  const payload = { source, settings };
  const body = new FormData();
  if (source === "demo" && input.has("restrictive")) {
    Object.assign(settings, { crater_buffer: 200, clearance_target: 230 });
  } else if (source === "upload") {
    const number = (key) => input.get(key) ? Number(input.get(key)) : null;
    payload.scene = {
      scene_id: input.get("scene_id"), width: number("width"), height: number("height"),
      dx_m: number("dx_m"), dy_m: number("dy_m"), detector: input.get("detector"),
      aligned: input.has("aligned"), bbox_format: input.get("bbox_format"),
      coordinates: input.get("coordinates"), detection_source: input.get("detection_source"),
      elevation_unit: input.get("elevation_unit"), dem_nodata: number("dem_nodata"),
      illumination_nodata: number("illumination_nodata"),
    };
    for (const key of fileKeys) {
      const file = input.get(key);
      if (file?.name) body.append(key, file);
    }
  }
  body.append("request", JSON.stringify(payload));
  return body;
}

async function analyze(body) {
  if (running) return;
  running = true;
  $("load-demo").disabled = $("run-assessment").disabled = true;
  $("run-assessment").textContent = "Assessing…";
  $("form-error").hidden = true;
  if (!dialog.open) notify("Evaluating landing footprints…");
  try {
    const response = await fetch("/api/assess", { method: "POST", body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "The assessment request failed.");
    const previews = await loadPreviews(data.previews);
    report = data.assessment;
    images = previews;
    sites = new Map(report.candidates.map((site) => [site.id, site]));
    mission = report.settings.mission;
    selected = report.rankings[mission][0];
    $("map-placeholder").hidden = true;
    for (const key of ["slope", "light"]) {
      const control = $("layer-" + key);
      control.disabled = !images[key === "light" ? "illumination" : key];
      if (control.disabled) control.checked = false;
    }
    for (const key of ["map", "csv", "json"]) $("download-" + key).disabled = false;
    if (dialog.open) dialog.close();
    showResult();
  } catch (error) {
    if (dialog.open) {
      $("form-error").textContent = error.message;
      $("form-error").hidden = false;
    } else {
      notify(error.message);
    }
  } finally {
    running = false;
    $("load-demo").disabled = $("run-assessment").disabled = false;
    $("run-assessment").textContent = "Run assessment";
  }
}

function paint() {
  if (!report) return;
  drawMap($("scene-map"), report, mission, selected, images, {
    boxes: $("layer-boxes").checked,
    status: $("layer-status").checked,
    slope: $("layer-slope").checked,
    illumination: $("layer-light").checked,
  });
}

function listPairs(items) {
  const list = element("dl", "", "detail-list");
  for (const [label, value] of items) list.append(element("dt", label), element("dd", value));
  return list;
}

function showSite() {
  const detail = $("site-detail");
  const site = sites.get(selected);
  detail.hidden = !site;
  detail.replaceChildren();
  if (!site) return;
  const calculation = site.mission_scores[mission];
  const coordinate = site.coordinate_unit;
  const rows = [
    ["Crater clearance", site.crater_clearance == null ? "No measured clearance" : display(site.crater_clearance) + " " + coordinate],
    ["Maximum slope", site.max_slope_deg == null ? "Unavailable" : display(site.max_slope_deg) + "°"],
    ["Roughness", site.roughness_m == null ? "Unavailable" : display(site.roughness_m, 3) + " m"],
    ["Illumination", site.illuminated_fraction == null ? "Unavailable" : display(site.illuminated_fraction * 100) + "%"],
  ];
  for (const [key, description] of Object.entries(components)) {
    const points = calculation?.contributions[key];
    const weight = report.effective_weights[mission][key];
    rows.push([description + " contribution", points == null ? "Unavailable" :
      display(points) + " pts · " + display(weight * 100) + "% weight"]);
  }
  detail.append(element("h3", "Footprint " + site.id), listPairs(rows));
}

function selectSite(id) {
  selected = id;
  for (const button of $("ranking").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.site === id));
  }
  showSite();
  paint();
}

function showResult() {
  const ranks = report.rankings[mission];
  const mode = report.assessment_mode;
  $("metrics").replaceChildren(...[
    [report.candidates.length, "Evaluated"], [report.eligible_count, "Eligible"], [ranks.length, "Ranked"],
  ].map(([value, description]) => {
    const box = element("div", "", "metric");
    box.append(element("strong", value), element("span", description));
    return box;
  }));
  $("scene-kind").textContent = report.scene.kind === "synthetic" ? "Synthetic demonstration" : report.scene.scene_id;
  $("scene-summary").textContent = (mode === "full" ? "Full assessment" : title(mode)) + " · "
    + report.scene.width + " × " + report.scene.height + " px · local " + report.scene.distance_unit;
  const alerts = [];
  if (report.missing_components.length) alerts.push("Missing evidence: " + report.missing_components.map(title).join(", ") + ".");
  if (report.provenance.detections.error) alerts.push("Detector failed: " + report.provenance.detections.error);
  if (report.flags.includes("no_detections_in_declared_coverage")) alerts.push("No craters detected within declared coverage. Hazards may still be present.");
  if (report.flags.includes("illumination_is_brightness_proxy")) alerts.push("Illumination is a single-image brightness proxy.");
  notify(alerts.join(" "));
  $("profiles").replaceChildren(...Object.keys(report.rankings).map((name) => {
    const button = element("button", labels[name] ?? name, "quiet");
    button.type = "button";
    button.setAttribute("aria-pressed", String(name === mission));
    button.addEventListener("click", () => {
      mission = name;
      selected = report.rankings[mission][0];
      showResult();
      $("profiles").querySelector('[aria-pressed="true"]').focus();
    });
    return button;
  }));
  const ranking = $("ranking");
  ranking.replaceChildren(...ranks.map((id, index) => {
    const site = sites.get(id);
    const item = element("li", "");
    const button = element("button", "", "rank-row");
    button.type = "button";
    button.dataset.site = id;
    button.setAttribute("aria-pressed", String(id === selected));
    button.addEventListener("click", () => selectSite(id));
    const name = element("span", id);
    name.append(element("small", "(" + display(site.x) + ", " + display(site.y) + ") " + site.coordinate_unit));
    button.append(element("span", index + 1, "rank-index"), name,
      element("span", display(site.mission_scores[mission].score), "score"));
    item.append(button);
    return item;
  }));
  if (!ranks.length) ranking.append(element("li", "No ranked footprints for this profile.", "muted"));
  $("comparison").replaceChildren(listPairs(Object.entries(report.rankings)
    .map(([name, ids]) => [labels[name] ?? name, ids[0] ?? "No eligible choice"])));
  const evidence = [
    "Crater input: " + title(report.provenance.detections.method ?? report.provenance.detections.status),
    "Terrain: " + (report.provenance.terrain?.method ?? "unavailable"),
    "Illumination: " + title(report.provenance.illumination?.method ?? "unavailable"),
  ];
  $("evidence-summary").replaceChildren(...evidence.map((line) => element("p", line, "muted")));
  $("provenance-data").textContent = JSON.stringify({
    provenance: report.provenance, effective_weights: report.effective_weights[mission],
    rejection_counts: report.rejection_counts, limitations: report.limitations,
  }, null, 2);
  const inspector = $("candidate-inspector");
  const previous = inspector.value;
  inspector.replaceChildren(...report.candidates.map((site) => new Option(site.id + " · " + title(site.status), site.id)));
  if (sites.has(previous)) inspector.value = previous;
  inspectCandidate();
  showSite();
  paint();
}

function inspectCandidate() {
  $("candidate-data").textContent = JSON.stringify(sites.get($("candidate-inspector").value), null, 2);
}

function download(content, type, name) {
  const blob = content instanceof Blob ? content : new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function downloadCsv() {
  const ranks = new Map(report.rankings[mission].map((id, index) => [id, index + 1]));
  const keys = Object.keys(components);
  const measures = ["crater_clearance", "max_slope_deg", "roughness_m", "illuminated_fraction"];
  const columns = ["id", "x", "y", "coordinate_unit", "assessment_mode", "status", "eligible",
    ...measures, "mission", "rank", "score", "reasons", "flags",
    ...keys.flatMap((key) => [key + "_score", key + "_contribution"])];
  const quote = (value) => {
    const text = String(value ?? "");
    return /[",\r\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
  };
  const rows = report.candidates.map((site) => {
    const score = site.mission_scores[mission];
    return [site.id, site.x, site.y, site.coordinate_unit, site.assessment_mode, site.status,
      site.eligible, ...measures.map((key) => site[key]), mission, ranks.get(site.id),
      score?.score, site.reasons.join("; "), site.flags.join("; "),
      ...keys.flatMap((key) => [site.component_scores[key], score?.contributions[key]])];
  });
  download([columns, ...rows].map((row) => row.map(quote).join(",")).join("\n") + "\n",
    "text/csv", "candidates.csv");
}

function downloadJson() {
  const outcome = report.rankings[mission].length
    ? (report.assessment_mode === "full" ? "recommendations_available" : "limited_ranking_available")
    : (report.eligible_count ? "no_positive_weight_for_available_components" : "no_eligible_candidates");
  const body = { ...report, outcome, settings: { ...report.settings, mission } };
  download(JSON.stringify(body, null, 2) + "\n", "application/json", "assessment.json");
}

async function init() {
  try {
    const response = await fetch("/api/options");
    if (!response.ok) throw new Error("Unable to connect to the analysis server.");
    options = await response.json();
    const learned = $("detector").querySelector('[value="learned"]');
    learned.hidden = learned.disabled = !options.learned_model_available;
    defaults("demo");
    switchSource();
    $("source").addEventListener("change", () => { defaults($("source").value); switchSource(); });
    $("detector").addEventListener("change", switchDetector);
    $("edit-settings").addEventListener("click", () => dialog.showModal());
    $("cancel-settings").addEventListener("click", () => dialog.close());
    $("load-demo").addEventListener("click", loadDemo);
    form.addEventListener("submit", (event) => { event.preventDefault(); analyze(requestFromForm()); });
    for (const key of ["boxes", "status", "slope", "light"]) $("layer-" + key).addEventListener("change", paint);
    $("candidate-inspector").addEventListener("change", inspectCandidate);
    $("download-map").addEventListener("click", () => $("scene-map").toBlob((blob) =>
      download(blob, "image/png", "map.png")));
    $("download-csv").addEventListener("click", downloadCsv);
    $("download-json").addEventListener("click", downloadJson);
    loadDemo();
  } catch (error) {
    notify(error.message);
    $("map-placeholder").textContent = "Scene unavailable";
  }
}

function loadDemo() {
  $("source").value = "demo";
  form.elements.restrictive.checked = false;
  defaults("demo");
  switchSource();
  analyze(requestFromForm());
}

init();
