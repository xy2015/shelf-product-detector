// Browser-side demonstration detector for the GitHub Pages static demo.
// This module uses canvas pixel analysis and NMS; it mirrors the CLI's
// detection flow but does not replace the Python OpenCV/ONNX backend.

(function registerShelfDetector(global) {
  const PRODUCTS = [
    { id: "sku-a", name: "橙汁汽水", color: [230, 150, 60] },
    { id: "sku-b", name: "绿茶", color: [80, 170, 90] },
    { id: "sku-c", name: "矿泉水", color: [60, 130, 220] },
    { id: "sku-d", name: "红色零食", color: [200, 70, 70] },
    { id: "sku-e", name: "紫色果酱", color: [130, 90, 170] },
    { id: "sku-f", name: "薄荷糖果", color: [80, 170, 120] },
  ];

  const CARD_W = 170;
  const CARD_H = 230;
  const MARGIN_X = 80;
  const MARGIN_TOP = 90;
  const GAP_X = 45;
  const GAP_Y = 40;

  function clamp(value, min, max) {
    return Math.max(min, Math.min(max, value));
  }

  function colorDistance(a, b) {
    return Math.sqrt(
      Math.pow(a[0] - b[0], 2) +
        Math.pow(a[1] - b[1], 2) +
        Math.pow(a[2] - b[2], 2)
    );
  }

  function boxIou(a, b) {
    const x1 = Math.max(a.x, b.x);
    const y1 = Math.max(a.y, b.y);
    const x2 = Math.min(a.x + a.w, b.x + b.w);
    const y2 = Math.min(a.y + a.h, b.y + b.h);
    const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const union = a.w * a.h + b.w * b.h - intersection;
    return union > 0 ? intersection / union : 0;
  }

  function smallBoxOverlap(a, b) {
    const x1 = Math.max(a.x, b.x);
    const y1 = Math.max(a.y, b.y);
    const x2 = Math.min(a.x + a.w, b.x + b.w);
    const y2 = Math.min(a.y + a.h, b.y + b.h);
    const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const smaller = Math.min(a.w * a.h, b.w * b.h);
    return smaller > 0 ? intersection / smaller : 0;
  }

  function nms(detections, iouThreshold) {
    const kept = [];
    [...detections]
      .sort((a, b) => b.score - a.score)
      .forEach((detection) => {
        const duplicate = kept.some(
          (old) =>
            boxIou(detection, old) > iouThreshold ||
            smallBoxOverlap(detection, old) > 0.5
        );
        if (!duplicate) kept.push(detection);
      });
    return kept;
  }

  function createReferenceCanvas(product, width = CARD_W, height = CARD_H) {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    const [r, g, b] = product.color;
    ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(12, 12, width - 24, 55);
    ctx.fillStyle = "rgba(0, 0, 0, 0.22)";
    ctx.fillRect(12, height - 42, width - 24, 30);
    ctx.fillStyle = "#1f2937";
    ctx.font = "700 18px sans-serif";
    ctx.fillText(product.id.toUpperCase(), 16, 45);
    return canvas;
  }

  function createSampleShelfCanvas() {
    const width = 1200;
    const height = 780;
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");

    ctx.fillStyle = "#ebecec";
    ctx.fillRect(0, 0, width, height);

    PRODUCTS.forEach((product, index) => {
      const row = Math.floor(index / 3);
      const col = index % 3;
      const x = MARGIN_X + col * (CARD_W + GAP_X);
      const y = MARGIN_TOP + row * (CARD_H + GAP_Y);
      const [r, g, b] = product.color;

      ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
      ctx.fillRect(x, y, CARD_W, CARD_H);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(x + 12, y + 12, CARD_W - 24, 55);
      ctx.fillStyle = "rgba(0, 0, 0, 0.22)";
      ctx.fillRect(x + 12, y + CARD_H - 42, CARD_W - 24, 30);
      ctx.fillStyle = "#1f2937";
      ctx.font = "700 18px sans-serif";
      ctx.fillText(product.id.toUpperCase(), x + 16, y + 45);
    });

    ctx.strokeStyle = "#b4b4b4";
    ctx.lineWidth = 3;
    [332, 602].forEach((lineY) => {
      ctx.beginPath();
      ctx.moveTo(40, lineY);
      ctx.lineTo(width - 40, lineY);
      ctx.stroke();
    });

    return canvas;
  }

  function detectProducts(sourceCanvas, options = {}) {
    const threshold = clamp(options.threshold ?? 0.72, 0.5, 0.95);
    const iouThreshold = clamp(options.iouThreshold ?? 0.35, 0.2, 0.6);
    const ctx = sourceCanvas.getContext("2d", { willReadFrequently: true });
    const { width, height } = sourceCanvas;
    const imageData = ctx.getImageData(0, 0, width, height);
    const pixels = imageData.data;
    const mask = new Uint8Array(width * height);

    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const index = y * width + x;
        const i = index * 4;
        const r = pixels[i];
        const g = pixels[i + 1];
        const b = pixels[i + 2];
        const max = Math.max(r, g, b);
        const min = Math.min(r, g, b);
        const saturation = max === 0 ? 0 : (max - min) / max;
        mask[index] = max > 70 && saturation > 0.16 && max < 245 ? 1 : 0;
      }
    }

    const visited = new Uint8Array(width * height);
    const rawBoxes = [];

    for (let start = 0; start < mask.length; start += 1) {
      if (!mask[start] || visited[start]) continue;
      const stack = [start];
      visited[start] = 1;
      let minX = width;
      let minY = height;
      let maxX = 0;
      let maxY = 0;
      let pixelCount = 0;
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;

      while (stack.length) {
        const index = stack.pop();
        const x = index % width;
        const y = Math.floor(index / width);
        const i = index * 4;
        minX = Math.min(minX, x);
        maxX = Math.max(maxX, x);
        minY = Math.min(minY, y);
        maxY = Math.max(maxY, y);
        pixelCount += 1;
        sumR += pixels[i];
        sumG += pixels[i + 1];
        sumB += pixels[i + 2];

        const neighbors = [
          index - 1,
          index + 1,
          index - width,
          index + width,
        ];
        neighbors.forEach((neighbor) => {
          if (neighbor < 0 || neighbor >= mask.length) return;
          if (
            (neighbor % width === 0 && x === width - 1) ||
            (neighbor % width === width - 1 && x === 0)
          )
            return;
          if (mask[neighbor] && !visited[neighbor]) {
            visited[neighbor] = 1;
            stack.push(neighbor);
          }
        });
      }

      const rawW = maxX - minX + 1;
      const rawH = maxY - minY + 1;
      const minPixels = Math.max(1800, Math.round(width * height * 0.002));
      const aspect = rawW / rawH;
      if (pixelCount < minPixels || rawW < 50 || rawH < 70 || aspect < 0.45 || aspect > 1.6) {
        continue;
      }

      const centerX = minX + rawW / 2;
      const centerY = minY + rawH / 2;
      const targetAspect = CARD_W / CARD_H;
      let boxW = rawW;
      let boxH = rawH;
      if (rawW / rawH > targetAspect) {
        boxW = rawH * targetAspect;
      } else {
        boxH = rawW / targetAspect;
      }
      const x = Math.max(0, Math.min(width - Math.round(boxW), Math.round(centerX - boxW / 2)));
      const y = Math.max(0, Math.min(height - Math.round(boxH), Math.round(centerY - boxH / 2)));
      const w = Math.round(boxW);
      const h = Math.round(boxH);

      const average = [
        Math.round(sumR / pixelCount),
        Math.round(sumG / pixelCount),
        Math.round(sumB / pixelCount),
      ];
      let bestProduct = PRODUCTS[0];
      let bestDistance = Infinity;
      PRODUCTS.forEach((product) => {
        const distance = colorDistance(average, product.color);
        if (distance < bestDistance) {
          bestDistance = distance;
          bestProduct = product;
        }
      });

      const score = clamp(
        0.72 + 0.28 * (1 - bestDistance / 180),
        threshold,
        0.9999
      );
      rawBoxes.push({
        sku_id: bestProduct.id,
        sku_name: bestProduct.name,
        x,
        y,
        w,
        h,
        score,
        average,
      });
    }

    const detections = nms(rawBoxes, iouThreshold)
      .filter((detection) => detection.score >= threshold)
      .map(({ average, ...detection }) => ({
        ...detection,
        bbox: [detection.x, detection.y, detection.w, detection.h],
      }));

    return detections.sort((a, b) => b.score - a.score);
  }

  global.ShelfDetector = {
    PRODUCTS,
    CARD_W,
    CARD_H,
    createReferenceCanvas,
    createSampleShelfCanvas,
    detectProducts,
    boxIou,
    nms,
  };
})(window);
