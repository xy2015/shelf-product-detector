const detector = window.ShelfDetector;

const elements = {
  fileInput: document.getElementById("image-input"),
  dropZone: document.getElementById("drop-zone"),
  fileName: document.getElementById("file-name"),
  backend: document.getElementById("backend-select"),
  threshold: document.getElementById("threshold-range"),
  thresholdValue: document.getElementById("threshold-value"),
  iou: document.getElementById("iou-range"),
  iouValue: document.getElementById("iou-value"),
  run: document.getElementById("run-detection"),
  sample: document.getElementById("load-sample"),
  reset: document.getElementById("reset-page"),
  count: document.getElementById("detection-count"),
  imageSize: document.getElementById("image-size"),
  backendValue: document.getElementById("backend-value"),
  backendLabel: document.getElementById("backend-label"),
  canvas: document.getElementById("result-canvas"),
  list: document.getElementById("detection-list"),
  status: document.getElementById("status-text"),
  downloadJson: document.getElementById("download-json"),
  downloadCsv: document.getElementById("download-csv"),
};

const colorMap = Object.fromEntries(
  detector.PRODUCTS.map((product) => [
    product.id,
    `rgb(${product.color[0]}, ${product.color[1]}, ${product.color[2]})`,
  ])
);

let sourceCanvas = detector.createSampleShelfCanvas();
let currentImageName = "示例货架 shelf.jpg";
let currentReport = null;
let reportBlobUrl = "";
let csvBlobUrl = "";

function formatScore(score) {
  return `${(score * 100).toFixed(2)}%`;
}

function readOptions() {
  return {
    threshold: Number(elements.threshold.value),
    iouThreshold: Number(elements.iou.value),
  };
}

function canvasFromImage(image) {
  const canvas = document.createElement("canvas");
  canvas.width = image.naturalWidth || image.width;
  canvas.height = image.naturalHeight || image.height;
  canvas.getContext("2d").drawImage(image, 0, 0);
  return canvas;
}

function drawResult(report) {
  const ctx = elements.canvas.getContext("2d");
  elements.canvas.width = sourceCanvas.width;
  elements.canvas.height = sourceCanvas.height;
  ctx.drawImage(sourceCanvas, 0, 0);

  report.detections.forEach((detection) => {
    const color = colorMap[detection.sku_id] ?? "#2563a8";
    const lineWidth = Math.max(3, Math.round(elements.canvas.width / 300));
    ctx.strokeStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.strokeRect(detection.x, detection.y, detection.w, detection.h);

    const label = `${detection.sku_id} ${formatScore(detection.score)}`;
    const fontSize = Math.max(14, Math.round(elements.canvas.height / 45));
    ctx.font = `700 ${fontSize}px sans-serif`;
    const labelWidth = ctx.measureText(label).width;
    const labelY = Math.max(20, detection.y - 10);
    ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
    ctx.fillRect(
      detection.x,
      Math.max(0, detection.y - 28),
      labelWidth + 12,
      24
    );
    ctx.fillStyle = "#1f2937";
    ctx.fillText(label, detection.x + 6, labelY);
  });
}

function renderDetectionList(report) {
  elements.list.innerHTML = "";

  if (!report.detections.length) {
    const empty = document.createElement("li");
    empty.className = "detection-item";
    empty.textContent = "未检测到符合阈值的商品，请调整阈值或上传更清晰的货架图片。";
    elements.list.append(empty);
    return;
  }

  report.detections.forEach((detection) => {
    const item = document.createElement("li");
    item.className = "detection-item";
    item.style.setProperty(
      "--item-color",
      colorMap[detection.sku_id] ?? "#2563a8"
    );

    const head = document.createElement("div");
    head.className = "detection-head";

    const title = document.createElement("div");
    const id = document.createElement("span");
    id.className = "detection-id";
    id.textContent = detection.sku_id;
    const name = document.createElement("div");
    name.className = "detection-name";
    name.textContent = detection.sku_name;
    title.append(id, name);

    const score = document.createElement("span");
    score.className = "score";
    score.textContent = formatScore(detection.score);
    head.append(title, score);

    const meta = document.createElement("div");
    meta.className = "meta";
    [
      `框坐标 x=${detection.x}, y=${detection.y}`,
      `框尺寸 w=${detection.w}, h=${detection.h}`,
      `SKU ${detection.sku_id}`,
      `图像 ${report.image}`,
    ].forEach((text) => {
      const span = document.createElement("span");
      span.textContent = text;
      meta.append(span);
    });

    item.append(head, meta);
    elements.list.append(item);
  });
}

function updateReportLinks(report) {
  if (reportBlobUrl) URL.revokeObjectURL(reportBlobUrl);
  if (csvBlobUrl) URL.revokeObjectURL(csvBlobUrl);

  const jsonBlob = new Blob([JSON.stringify(report, null, 2)], {
    type: "application/json;charset=utf-8",
  });
  // The BOM keeps Excel (especially on Windows) from rendering CJK SKU names as
  // mojibake; the column order matches the CLI's report.csv.
  const header = "sku_id,sku_name,x,y,w,h,score,center_x,center_y";
  const csvRows = [
    header,
    ...report.detections.map(
      (detection) =>
        [
          detection.sku_id,
          `"${detection.sku_name}"`,
          detection.x,
          detection.y,
          detection.w,
          detection.h,
          detection.score.toFixed(6),
          (detection.x + detection.w / 2).toFixed(1),
          (detection.y + detection.h / 2).toFixed(1),
        ].join(",")
    ),
  ].join("\r\n");
  const csvBlob = new Blob([`\ufeff${csvRows}`], {
    type: "text/csv;charset=utf-8",
  });

  reportBlobUrl = URL.createObjectURL(jsonBlob);
  csvBlobUrl = URL.createObjectURL(csvBlob);
  elements.downloadJson.href = reportBlobUrl;
  elements.downloadCsv.href = csvBlobUrl;
}

function renderReport(report) {
  elements.count.textContent = String(report.detection_count);
  elements.imageSize.textContent = `${report.width}×${report.height}`;
  elements.backendValue.textContent =
    elements.backend.value === "onnx" ? "ONNX / YOLO" : "颜色分割";
  elements.backendLabel.textContent =
    elements.backend.value === "onnx"
      ? "ONNX 后端未在静态页面启用"
      : "浏览器离线颜色分割";
  elements.status.textContent = report.detection_count
    ? `已完成检测，共识别 ${report.detection_count} 个商品（评分为颜色相似度，不是模型置信度）。`
    : "当前图片未识别到符合阈值的商品。";

  drawResult(report);
  renderDetectionList(report);
  updateReportLinks(report);
}

function runDetection() {
  const options = readOptions();
  const detections = detector.detectProducts(sourceCanvas, options);
  currentReport = {
    image: currentImageName,
    width: sourceCanvas.width,
    height: sourceCanvas.height,
    detection_count: detections.length,
    detections,
  };
  renderReport(currentReport);
}

function loadSampleImage() {
  sourceCanvas = detector.createSampleShelfCanvas();
  currentImageName = "示例货架 shelf.jpg";
  elements.fileName.textContent = "已加载内置示例货架图片";
  runDetection();
}

function handleFile(file) {
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const image = new Image();
    image.onload = () => {
      sourceCanvas = canvasFromImage(image);
      currentImageName = file.name;
      elements.fileName.textContent = file.name;
      runDetection();
    };
    image.onerror = () => {
      elements.status.textContent = "图片读取失败，请更换 JPG、PNG 或 WebP 图片后重试。";
    };
    image.src = reader.result;
  };
  reader.readAsDataURL(file);
}

elements.fileInput.addEventListener("change", (event) => {
  handleFile(event.target.files[0]);
});

elements.dropZone.addEventListener("click", () => {
  elements.fileInput.click();
});

elements.dropZone.addEventListener("keydown", (event) => {
  if (event.key === "Enter" || event.key === " ") elements.fileInput.click();
});

elements.dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  elements.dropZone.classList.add("dragging");
});

elements.dropZone.addEventListener("dragleave", () => {
  elements.dropZone.classList.remove("dragging");
});

elements.dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  elements.dropZone.classList.remove("dragging");
  handleFile(event.dataTransfer.files[0]);
});

elements.threshold.addEventListener("input", () => {
  elements.thresholdValue.textContent = `${Math.round(
    Number(elements.threshold.value) * 100
  )}%`;
  if (currentReport) runDetection();
});

elements.iou.addEventListener("input", () => {
  elements.iouValue.textContent = `${Math.round(
    Number(elements.iou.value) * 100
  )}%`;
  if (currentReport) runDetection();
});

elements.backend.addEventListener("change", () => {
  if (currentReport) renderReport(currentReport);
});

elements.run.addEventListener("click", runDetection);
elements.sample.addEventListener("click", loadSampleImage);
elements.reset.addEventListener("click", loadSampleImage);

loadSampleImage();
