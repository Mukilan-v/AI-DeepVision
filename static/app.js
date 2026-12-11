const imageInput = document.getElementById("imageInput");
const videoInput = document.getElementById("videoInput");
const webcamStartBtn = document.getElementById("webcamStartBtn");
const stopStreamBtn = document.getElementById("stopStreamBtn");
const rotateImageBtn = document.getElementById("rotateImageBtn");
const sampleBtn = document.getElementById("sampleBtn");
const clearAlertsBtn = document.getElementById("clearAlertsBtn");

const previewImage = document.getElementById("previewImage");
const videoStream = document.getElementById("videoStream");
const placeholderState = document.getElementById("placeholderState");

const globalStatusPill = document.getElementById("globalStatusPill");
const sourceLabel = document.getElementById("sourceLabel");
const alertReason = document.getElementById("alertReason");

const metricCount = document.getElementById("metricCount");
const metricDensity = document.getElementById("metricDensity");
const metricPeakZone = document.getElementById("metricPeakZone");
const metricLatency = document.getElementById("metricLatency");
const zoneGrid = document.getElementById("zoneGrid");
const alertList = document.getElementById("alertList");

const warnCountInput = document.getElementById("warnCount");
const overcrowdCountInput = document.getElementById("overcrowdCount");
const zoneLimitInput = document.getElementById("zoneLimit");
const confRange = document.getElementById("confRange");
const confVal = document.getElementById("confVal");
const showHeatmap = document.getElementById("showHeatmap");
const showBoxes = document.getElementById("showBoxes");
const showGrid = document.getElementById("showGrid");
const detectionMode = document.getElementById("detectionMode");

let pollTimer = null;

function setStatusPill(status) {
  globalStatusPill.textContent = status;
  globalStatusPill.className = "status-pill";
  if (status === "OVERCROWDED") {
    globalStatusPill.classList.add("status-overcrowded");
  } else if (status === "WARNING") {
    globalStatusPill.classList.add("status-warning");
  } else {
    globalStatusPill.classList.add("status-normal");
  }
}

function renderMetrics(metrics, source) {
  if (!metrics) return;
  setStatusPill(metrics.status);
  if (source) sourceLabel.textContent = source;
  alertReason.textContent = metrics.alert_reason;
  metricCount.textContent = metrics.count;
  metricDensity.textContent = metrics.density_score;
  metricPeakZone.textContent = metrics.peak_zone_count;
  metricLatency.textContent = `${metrics.inference_ms} ms`;

  const zoneLimit = Number(zoneLimitInput.value) || 5;
  const cells = [];
  metrics.zone_counts.forEach((row, rIdx) => {
    row.forEach((val, cIdx) => {
      const hotClass = val >= zoneLimit ? "zone-cell hot" : "zone-cell";
      cells.push(`<div class="${hotClass}">Z${rIdx + 1}-${cIdx + 1}<br/><strong>${val}</strong></div>`);
    });
  });
  zoneGrid.innerHTML = cells.join("");
}

function renderAlerts(alerts) {
  if (!alerts || alerts.length === 0) {
    alertList.innerHTML = `<li class="muted">No alerts recorded yet.</li>`;
    return;
  }
  alertList.innerHTML = alerts
    .map((item) => {
      const cls = item.status === "OVERCROWDED" ? "alert-item overcrowded" : "alert-item";
      return `<li class="${cls}"><strong>[${item.time}] ${item.status}</strong> (${item.count})<br/>${item.reason}</li>`;
    })
    .join("");
}

function showMode(mode) {
  placeholderState.classList.add("hidden");
  if (mode === "image") {
    videoStream.src = "";
    videoStream.classList.add("hidden");
    previewImage.classList.remove("hidden");
    stopStreamBtn.disabled = true;
    rotateImageBtn.disabled = false;
  } else if (mode === "stream") {
    previewImage.classList.add("hidden");
    videoStream.classList.remove("hidden");
    videoStream.src = `/video_feed?t=${Date.now()}`;
    stopStreamBtn.disabled = false;
    rotateImageBtn.disabled = true;
  } else {
    previewImage.classList.add("hidden");
    videoStream.src = "";
    videoStream.classList.add("hidden");
    placeholderState.classList.remove("hidden");
    stopStreamBtn.disabled = true;
    rotateImageBtn.disabled = true;
  }
}

async function syncConfig() {
  confVal.textContent = Number(confRange.value).toFixed(2);
  await fetch("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      warn_count: Number(warnCountInput.value),
      overcrowd_count: Number(overcrowdCountInput.value),
      zone_overcrowd_count: Number(zoneLimitInput.value),
      conf_threshold: Number(confRange.value),
      show_heatmap: showHeatmap.checked,
      show_boxes: showBoxes.checked,
      show_grid: showGrid.checked,
      detection_mode: detectionMode.value,
      high_accuracy: detectionMode.value !== "fast",
    }),
  });
}

function startPolling() {
  if (pollTimer) clearInterval(pollTimer);
  pollTimer = setInterval(async () => {
    const res = await fetch("/api/live-metrics");
    const data = await res.json();
    if (data.metrics) {
      renderMetrics(data.metrics, data.source);
    }
    renderAlerts(data.alerts);
    if (!data.running) {
      stopStreamBtn.disabled = true;
      if (data.error) {
        alertReason.textContent = data.error;
      }
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }, 450);
}

imageInput.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  await fetch("/api/stream/stop", { method: "POST" });
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/analyze-image", { method: "POST", body: form });
  const data = await res.json();
  if (data.error) {
    alert(data.error);
    return;
  }
  previewImage.src = data.image_data_url;
  showMode("image");
  renderMetrics(data.metrics, file.name);
  renderAlerts(data.snapshot.alerts);
  imageInput.value = "";
});

videoInput.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/upload-video", { method: "POST", body: form });
  const data = await res.json();
  if (data.ok) {
    showMode("stream");
    startPolling();
  }
  videoInput.value = "";
});

webcamStartBtn.addEventListener("click", async () => {
  const res = await fetch("/api/stream/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ camera_index: 0 }),
  });
  const data = await res.json();
  if (data.ok) {
    showMode("stream");
    startPolling();
  }
});

stopStreamBtn.addEventListener("click", async () => {
  await fetch("/api/stream/stop", { method: "POST" });
  stopStreamBtn.disabled = true;
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  sourceLabel.textContent = "Stopped";
});

if (sampleBtn) {
  sampleBtn.addEventListener("click", async () => {
    await fetch("/api/stream/stop", { method: "POST" });
    const res = await fetch("/api/analyze-sample", { method: "POST" });
    const data = await res.json();
    if (data.error) {
      alert(data.error);
      return;
    }
    previewImage.src = data.image_data_url;
    showMode("image");
    renderMetrics(data.metrics, "Sample Crowd Image");
    renderAlerts(data.snapshot.alerts);
  });
}

rotateImageBtn.addEventListener("click", async () => {
  const res = await fetch("/api/rotate-image", { method: "POST" });
  const data = await res.json();
  if (data.error) {
    alert(data.error);
    return;
  }
  previewImage.src = data.image_data_url;
  showMode("image");
  renderMetrics(data.metrics, sourceLabel.textContent);
  renderAlerts(data.snapshot.alerts);
});

clearAlertsBtn.addEventListener("click", async () => {
  await fetch("/api/alerts/clear", { method: "POST" });
  renderAlerts([]);
});

[
  warnCountInput,
  overcrowdCountInput,
  zoneLimitInput,
  confRange,
  showHeatmap,
  showBoxes,
  showGrid,
  detectionMode,
].forEach((el) => el.addEventListener("change", syncConfig));

confRange.addEventListener("input", () => {
  confVal.textContent = Number(confRange.value).toFixed(2);
});
