const report = window.REPORT;
const svg = document.getElementById("annotated-svg");
const SVG_NS = "http://www.w3.org/2000/svg";

const skuColors = {
  "sku-a": "#e6963c",
  "sku-b": "#50aa5a",
  "sku-c": "#3c82dc",
  "sku-d": "#c84646",
  "sku-e": "#825aaa",
  "sku-f": "#50aa78",
};

function formatScore(score) {
  return `${(score * 100).toFixed(2)}%`;
}

function svgElement(name, attributes) {
  const element = document.createElementNS(SVG_NS, name);
  Object.entries(attributes || {}).forEach(([key, value]) => {
    element.setAttribute(key, value);
  });
  return element;
}

function renderDetectionSvg(data) {
  svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${data.width} ${data.height}`);

  svg.append(
    svgElement("rect", {
      x: 0,
      y: 0,
      width: data.width,
      height: data.height,
      fill: "#ebecec",
    })
  );

  [332, 602].forEach((y) => {
    svg.append(
      svgElement("line", {
        x1: 40,
        y1: y,
        x2: data.width - 40,
        y2: y,
        stroke: "#b4b4b4",
        "stroke-width": 3,
      })
    );
  });

  [...data.detections]
    .sort((a, b) => a.y - b.y || a.x - b.x)
    .forEach((detection) => {
      const color = skuColors[detection.sku_id] ?? "#2563a8";
      const { x, y, w, h } = detection;

      svg.append(
        svgElement("rect", { x, y, width: w, height: h, fill: color, rx: 4 }),
        svgElement("rect", {
          x: x + 12,
          y: y + 12,
          width: w - 24,
          height: 55,
          fill: "#ffffff",
          rx: 3,
        }),
        svgElement("rect", {
          x: x + 12,
          y: y + h - 42,
          width: w - 24,
          height: 30,
          fill: "rgba(0, 0, 0, 0.22)",
          rx: 3,
        }),
        svgElement("rect", {
          x,
          y,
          width: w,
          height: h,
          fill: "none",
          stroke: "#1f2937",
          "stroke-width": 3,
        })
      );

      const label = svgElement("text", {
        x,
        y: y - 12,
        fill: "#1f2937",
        "font-size": 18,
        "font-weight": 700,
      });
      label.textContent = `${detection.sku_id}  ${formatScore(detection.score)}`;
      svg.append(label);
    });
}

function renderReport(data) {
  document.getElementById("detection-count").textContent =
    String(data.detection_count ?? data.detections.length);
  document.getElementById("image-size").textContent = `${data.width}×${data.height}`;

  const list = document.getElementById("detection-list");
  list.innerHTML = "";

  [...data.detections]
    .sort((a, b) => b.score - a.score)
    .forEach((detection) => {
      const item = document.createElement("li");
      item.className = "detection-item";
      item.style.setProperty(
        "--item-color",
        skuColors[detection.sku_id] ?? "#2563a8"
      );

      const head = document.createElement("div");
      head.className = "detection-head";

      const title = document.createElement("div");
      title.innerHTML = `<span class="detection-id">${detection.sku_id}</span>
        <div class="detection-name">${detection.sku_name}</div>`;

      const score = document.createElement("span");
      score.className = "score";
      score.textContent = formatScore(detection.score);

      head.append(title, score);

      const meta = document.createElement("div");
      meta.className = "meta";
      meta.innerHTML = `
        <span>框坐标 <strong>x=${detection.x}, y=${detection.y}</strong></span>
        <span>框尺寸 <strong>w=${detection.w}, h=${detection.h}</strong></span>
        <span>SKU <strong>${detection.sku_id}</strong></span>
        <span>图像 <strong>${data.image}</strong></span>
      `;

      item.append(head, meta);
      list.append(item);
    });
}

if (report) {
  renderReport(report);
  renderDetectionSvg(report);
} else {
  document.getElementById("detection-list").innerHTML =
    '<li class="detection-item">Report data is unavailable on this static page.</li>';
}
