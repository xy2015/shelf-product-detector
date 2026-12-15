// Smoke test for the GitHub Pages demo (docs/assets/detector.js).
//
// The page cannot be exercised by the Python test-suite, and its previous
// version silently faked confidence: `score = 0.72 + 0.28 * (1 - d / 180)`
// clamped from below by the threshold, so every blob always passed and an empty
// image still produced hits labelled PRODUCTS[0]. This script runs the real
// module against a tiny canvas shim and asserts the two behaviours that matter:
// the built-in shelf yields one box per product, and a featureless image yields
// none.
//
// Usage: node scripts/check_web_demo.js   (exit code 1 on failure)
const path = require("path");
const assert = require("assert");

function parseColor(style, existing) {
  if (style.startsWith("#")) {
    const hex = style.slice(1);
    return [
      parseInt(hex.slice(0, 2), 16),
      parseInt(hex.slice(2, 4), 16),
      parseInt(hex.slice(4, 6), 16),
    ];
  }
  const nums = style.match(/[\d.]+/g).map(Number);
  if (style.startsWith("rgba")) {
    const a = nums[3];
    return [
      Math.round(existing[0] * (1 - a) + nums[0] * a),
      Math.round(existing[1] * (1 - a) + nums[1] * a),
      Math.round(existing[2] * (1 - a) + nums[2] * a),
    ];
  }
  return [nums[0], nums[1], nums[2]];
}

class Context {
  constructor(canvas) {
    this.canvas = canvas;
    this.fillStyle = "#000000";
  }
  fillRect(x, y, w, h) {
    const { data, width } = this.canvas;
    for (let py = Math.max(0, y | 0); py < Math.min(this.canvas.height, (y + h) | 0); py += 1) {
      for (let px = Math.max(0, x | 0); px < Math.min(this.canvas.width, (x + w) | 0); px += 1) {
        const i = (py * width + px) * 4;
        const current = [data[i], data[i + 1], data[i + 2]];
        const [r, g, b] = parseColor(this.fillStyle, current);
        data[i] = r;
        data[i + 1] = g;
        data[i + 2] = b;
        data[i + 3] = 255;
      }
    }
  }
  fillText() {}
  strokeRect() {}
  beginPath() {}
  moveTo() {}
  lineTo() {}
  stroke() {}
  drawImage(source, dx, dy, dw, dh) {
    const targetW = Math.round(dw || source.width);
    const targetH = Math.round(dh || source.height);
    const originX = Math.round(dx || 0);
    const originY = Math.round(dy || 0);
    for (let y = 0; y < targetH; y += 1) {
      const sy = Math.min(source.height - 1, Math.floor((y * source.height) / targetH));
      const ty = originY + y;
      if (ty < 0 || ty >= this.canvas.height) continue;
      for (let x = 0; x < targetW; x += 1) {
        const sx = Math.min(source.width - 1, Math.floor((x * source.width) / targetW));
        const tx = originX + x;
        if (tx < 0 || tx >= this.canvas.width) continue;
        const si = (sy * source.width + sx) * 4;
        const ti = (ty * this.canvas.width + tx) * 4;
        this.canvas.data[ti] = source.data[si];
        this.canvas.data[ti + 1] = source.data[si + 1];
        this.canvas.data[ti + 2] = source.data[si + 2];
        this.canvas.data[ti + 3] = 255;
      }
    }
  }
  measureText(text) {
    return { width: text.length * 7 };
  }
  getImageData(x, y, w, h) {
    const out = new Uint8ClampedArray(w * h * 4);
    for (let row = 0; row < h; row += 1) {
      for (let col = 0; col < w; col += 1) {
        const si = ((y + row) * this.canvas.width + (x + col)) * 4;
        const ti = (row * w + col) * 4;
        out[ti] = this.canvas.data[si];
        out[ti + 1] = this.canvas.data[si + 1];
        out[ti + 2] = this.canvas.data[si + 2];
        out[ti + 3] = this.canvas.data[si + 3];
      }
    }
    return { data: out, width: w, height: h };
  }
}

const WHITE = [235, 236, 236];

class Canvas {
  constructor() {
    this._width = 300;
    this._height = 150;
    this.data = new Uint8ClampedArray(this._width * this._height * 4).fill(255);
    this.ctx = new Context(this);
  }
  getContext() {
    return this.ctx;
  }
  set width(value) {
    this._width = value;
    this.data = new Uint8ClampedArray(value * this._height * 4);
    for (let i = 0; i < this.data.length; i += 4) {
      this.data[i] = WHITE[0];
      this.data[i + 1] = WHITE[1];
      this.data[i + 2] = WHITE[2];
      this.data[i + 3] = 255;
    }
  }
  get width() {
    return this._width;
  }
  set height(value) {
    this._height = value;
    this.data = new Uint8ClampedArray(this._width * value * 4);
    for (let i = 0; i < this.data.length; i += 4) {
      this.data[i] = WHITE[0];
      this.data[i + 1] = WHITE[1];
      this.data[i + 2] = WHITE[2];
      this.data[i + 3] = 255;
    }
  }
  get height() {
    return this._height;
  }
}

global.window = global;
global.document = {
  createElement(tag) {
    if (tag !== "canvas") throw new Error(`unexpected element ${tag}`);
    return new Canvas();
  },
};

require(path.resolve(__dirname, "..", "docs", "assets", "detector.js"));

const detector = global.ShelfDetector;

function main() {
  const canvas = detector.createSampleShelfCanvas();
  assert.strictEqual(canvas.width, 760, "sample shelf width changed");
  assert.strictEqual(canvas.height, 680, "sample shelf height changed");

  const detections = detector.detectProducts(canvas, {
    threshold: 0.72,
    iouThreshold: 0.35,
  });
  const ids = detections.map((item) => item.sku_id).sort();
  assert.deepStrictEqual(
    ids,
    detector.PRODUCTS.map((product) => product.id).sort(),
    `expected one box per product, got ${ids.join(", ")}`
  );
  detections.forEach((item) => {
    assert.ok(item.score > 0 && item.score <= 1, "score must be a probability");
    assert.ok(item.w > 100 && item.h > 150, "box size looks wrong");
  });

  // Thresholding must be real: asking for an almost perfect colour match keeps
  // nothing, and the old code could never fall below the threshold at all.
  const strict = detector.detectProducts(canvas, {
    threshold: 0.999,
    iouThreshold: 0.35,
  });
  assert.strictEqual(strict.length, 0, "threshold had no effect");

  // A blank shelf has no product pixels at all.
  const blank = new Canvas();
  blank.width = 400;
  blank.height = 300;
  assert.strictEqual(
    detector.detectProducts(blank, { threshold: 0.5 }).length,
    0,
    "a blank image must not produce detections"
  );

  // Large inputs must be analysed on a downscaled copy, not at full resolution.
  const large = new Canvas();
  large.width = 2400;
  large.height = 1600;
  const scaled = detector.createSampleShelfCanvas();
  large.getContext().drawImage(scaled, 0, 0, 2400, 1600);
  const largeDetections = detector.detectProducts(large, {
    threshold: 0.72,
    iouThreshold: 0.35,
  });
  assert.strictEqual(
    largeDetections.length,
    detections.length,
    "downscaled analysis changed the result"
  );
  assert.ok(
    Math.max(...largeDetections.map((item) => item.x)) > 600,
    "boxes must be mapped back to original pixels"
  );

  console.log(
    `web demo ok: ${detections.length} detections, scores ` +
      `${Math.min(...detections.map((d) => d.score)).toFixed(3)}-` +
      `${Math.max(...detections.map((d) => d.score)).toFixed(3)}`
  );
}

main();