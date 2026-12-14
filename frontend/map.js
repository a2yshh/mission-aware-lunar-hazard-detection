export async function loadPreviews(previews) {
  const pairs = await Promise.all(Object.entries(previews).map(async ([name, source]) => {
    const image = new Image();
    image.src = source;
    await image.decode();
    return [name, image];
  }));
  return Object.fromEntries(pairs);
}

export function drawMap(canvas, report, mission, selected, images, overlays) {
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  const scene = report.scene;
  const worldWidth = scene.width * (scene.dx_m ?? 1);
  const worldHeight = scene.height * (scene.dy_m ?? 1);
  const scale = Math.min((width - 118) / worldWidth, (height - 132) / worldHeight);
  const w = worldWidth * scale;
  const h = worldHeight * scale;
  const left = (width - w) / 2 + 12;
  const top = (height - h) / 2 + 2;
  const x = (value) => left + value * scale;
  const y = (value) => top + value * scale;
  const ranked = new Map(report.rankings[mission].map((id, i) => [id, i + 1]));
  ctx.fillStyle = "#111918";
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = "#1a2525";
  ctx.fillRect(left, top, w, h);
  if (images.image) ctx.drawImage(images.image, left, top, w, h);
  for (const layer of ["slope", "illumination"]) {
    if (overlays[layer] && images[layer]) {
      ctx.globalAlpha = .57;
      ctx.drawImage(images[layer], left, top, w, h);
      ctx.globalAlpha = 1;
    }
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, w, h);
  ctx.clip();
  if (overlays.boxes) {
    ctx.strokeStyle = "#ff9b89";
    ctx.fillStyle = "#ff8b733b";
    ctx.lineWidth = 2;
    for (const box of report.detection_boxes) {
      const widthPx = (box.xmax - box.xmin) * scale;
      const heightPx = (box.ymax - box.ymin) * scale;
      ctx.fillRect(x(box.xmin), y(box.ymin), widthPx, heightPx);
      ctx.strokeRect(x(box.xmin), y(box.ymin), widthPx, heightPx);
    }
  }
  for (const site of report.candidates) {
    const centerX = x(site.x);
    const centerY = y(site.y);
    const rank = ranked.get(site.id);
    if (rank) {
      const radius = report.settings.radius * scale;
      ctx.beginPath();
      ctx.arc(centerX, centerY, radius, 0, 2 * Math.PI);
      ctx.fillStyle = site.id === selected ? "#61d6b660" : "#66d4b132";
      ctx.strokeStyle = site.id === selected ? "#d2ffe7" : "#8ef2cd";
      ctx.lineWidth = site.id === selected ? 4 : 2;
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#122d25";
      ctx.beginPath();
      ctx.arc(centerX, centerY, Math.min(12, radius), 0, 2 * Math.PI);
      ctx.fill();
      ctx.fillStyle = "#eefcf4";
      ctx.font = "bold 16px system-ui";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(String(rank), centerX, centerY + 1);
    } else if (overlays.status) {
      ctx.strokeStyle = site.status === "rejected" ? "#ff9b89" : "#f4d582";
      ctx.fillStyle = "#cae9eb";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      if (site.status === "eligible") {
        ctx.arc(centerX, centerY, 2.8, 0, 2 * Math.PI);
        ctx.fill();
      } else if (site.status === "rejected") {
        ctx.moveTo(centerX - 4, centerY - 4);
        ctx.lineTo(centerX + 4, centerY + 4);
        ctx.moveTo(centerX + 4, centerY - 4);
        ctx.lineTo(centerX - 4, centerY + 4);
        ctx.stroke();
      } else {
        ctx.moveTo(centerX - 4, centerY);
        ctx.lineTo(centerX + 4, centerY);
        ctx.moveTo(centerX, centerY - 4);
        ctx.lineTo(centerX, centerY + 4);
        ctx.stroke();
      }
    }
  }
  ctx.restore();

  ctx.strokeStyle = "#79908a";
  ctx.lineWidth = 1;
  ctx.strokeRect(left, top, w, h);
  ctx.font = "16px ui-monospace, monospace";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "#afc5bd";
  const format = (number) => Number(number.toPrecision(4)).toString();
  for (let i = 0; i <= 5; i += 1) {
    ctx.textAlign = "center";
    ctx.fillText(format(worldWidth * i / 5), left + w * i / 5, top + h + 19);
    ctx.textAlign = "right";
    ctx.fillText(format(worldHeight * i / 5), left - 9, top + h * i / 5);
  }
  ctx.textAlign = "left";
  ctx.fillText("x, y (" + scene.distance_unit + ") · " + (images.image ? "Scene imagery" : "Coordinate canvas"),
    24, height - 19);
  ctx.textAlign = "right";
  ctx.fillText(mission.replaceAll("_", " ") + " · " + report.assessment_mode.replaceAll("_", " "),
    width - 24, height - 19);
}
