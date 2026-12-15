# Changelog

## 0.2.0

重构版本，重点在检测质量、可维护性与可复现的工程实践。不兼容变更列在最后。

### 检测

- 新增粗到细流水线：灰度降采样粗扫 → 局部极大值取候选 → 彩色局部窗口复核。
- 候选提取从"top-N 像素"改为 `dilate` 局部极大值，重复排面不再被单一强匹配挤掉。
- 尺度网格从 5 档 `(0.85…1.15)` 扩展为 9 档 `(0.60…1.70)` + 每候选 3 档细化，
  实测整图缩放覆盖 0.55–1.80；原来下界只有 4/6。
- 向量化 NMS（IoU + 小框重叠率），1000 框从 293 ms 降到毫秒级。
- 模板缩放结果按 `(sku_id, shape, factor)` 缓存；`TemplateDetector.clear_cache()` 可手动失效。
- 新增 `candidate_margin` / `max_candidates_per_sku`，把复核阶段的成本压到可控范围。

### ONNX 后端

- 修复 `len(names)` 被当模型类别数导致的转置错位（80 类模型配 6 个 names 的经典场景）。
- 支持 YOLOv5 的 `5+nc` 输出（objectness 乘进置信度）。
- 后处理全向量化，不再逐锚点建对象；NMS 在置信度筛选之后执行。
- 输入尺寸从模型读取，新增 `--input-size`；类别数与 `names` 不一致时给出告警。

### 配置与模型

- 新增 `config.py`：`TemplateConfig`、`OnnxConfig`、`AnalysisConfig` 三个 frozen dataclass，
  构造即校验，坏参数立刻报错而不是产出垃圾结果。
- `models.py` 增加 `SkuSummary`、`DimensionScore`、`AnalysisResult`，报告带 `schema_version=2`、
  `elapsed_ms`、`params`；每个 `Detection` 增加 `row` / `layer`。

### 陈列分析（新增）

- 四维评分：排面 / 缺货 / 整齐度 / 错位，权重 0.3/0.3/0.2/0.2，A–D 等级。
- 所有阈值相对检测框尺寸或图像尺寸，720p 与 4K 结论一致（旧实现写死 `50 px` 与 `expected_ar=1.0`）。
- 错位判定改为"同一 SKU 在一排内被打断成多个连续块"，不再把"同一 SKU 出现在多层货架"误判为异常。

### 报告

- `report.csv`、`summary.csv` 改为 UTF-8 with BOM，Excel 打开中文不再乱码。
- 新增每 SKU 汇总 `summary.csv`（排面数、占比、平均分、层）。

### CLI

- 新增 `python -m shelf_detector`（`shelf-detector`）入口与 `batch` / `validate` / `analyze` 子命令。
- `detect --json` 输出机器可读报告；`batch` 支持目录/glob/递归/`--limit`/`--continue-on-error`
  并写 `batch_summary.json`。
- `--iou-threshold` 对 template 后端不再静默失效；`--model` 缺失在解析参数后立刻以退出码 2 报错；
  新增 `--refine-factors`、`--verify-max-dim`、`--overlay-summary`。
- 新增 `scripts/run_demo.ps1`（Windows）并更新 `run_demo.sh`。

### 工程质量

- 测试从 9 个用例扩展到 155 个（几何、检测、分析、标注、报告、SKU 库、ONNX、CLI）。
- 新增 `benchmarks/benchmark.py`（延迟 / 密集场景 / 尺度鲁棒性 / 吞吐）。
- 新增 `scripts/check_web_demo.js`，用 Node 冒烟测试静态演示，接入 CI。
- CI：Python 3.10–3.13 矩阵 + Windows/macOS 单版本 + `ruff` + CLI 端到端 + 网页冒烟。
- `pyproject.toml` 补 metadata、`[tool.ruff]`、`[tool.pytest.ini_options]`、`[tool.mypy]`。

### 网页演示

- 修复"置信度永远高于阈值"的假评分：改为颜色相似度，低于阈值直接丢弃。
- 阈值过滤移到 NMS 之前；移除 `PRODUCTS[0]` 兜底（空白图不再产生假阳性）。
- 大图先降采样到 1000 px 再 `getImageData`，框坐标映射回原图；CSV 下载加 BOM。
- `docs/assets/report*.{json,csv,js}` 改为 `scripts/build_docs_assets.py` 从真实运行生成。

### 不兼容变更

- 报告结构升级到 schema v2（新增 `schema_version` / `summary` / `analysis` / `params`）。
  只读 `detections` 的消费者不受影响。
- 陈列分析的维度键由 `scatter` 改为 `misplace`，`AnalysisConfig.scatter_*` 被
  `min_block_facings` / `misplace_penalty` 取代。
- 纯色参考图默认报错（旧实现静默产出虚高分数），需要旧行为时用
  `TemplateConfig(strict_templates=False)`。
- `shelf_detector.cli` 不再是唯一入口，推荐 `python -m shelf_detector`。

## 0.1.0

初始版本：OpenCV 模板匹配 demo、ONNX/YOLO 后端、JSON/CSV 报告、GitHub Pages 静态演示。