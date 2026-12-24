# Changelog

## 0.3.6

- 2026-12-24：所有 HTTP 响应统一加安全响应头
  `X-Content-Type-Options: nosniff`、`X-Frame-Options: SAMEORIGIN`、
  `Referrer-Policy: strict-origin-when-cross-origin`，防 MIME 嗅探、
  第三方 iframe 点击劫持与来源 URL 泄露；API 错误响应同样生效，
  新增后端回归测试 1 项。

## 0.3.5

- 2026-12-23：CSV 导出防公式注入。SKU 名称/编号为用户可控输入，以
  `=`/`+`/`-`/`@` 开头的值在 Excel/Sheets 打开时会被当公式执行；内核
  `save_csv`/`save_summary_csv` 与后端报告导出统一经 `csv_safe_cell`
  前缀单引号中和，数值单元格不受影响；新增公式注入回归测试 3 项。

## 0.3.4

- 2026-12-21：新增图片像素上限（默认 40 百万像素，`MAX_IMAGE_MEGAPIXELS`
  可调）。`save_upload` 在落盘与 cv2 解码前先解析 PNG/JPEG/BMP/WebP 图片头
  尺寸，压缩体积小但尺寸巨大的图片（解压炸弹）直接拒绝，四处上传入口
  （货架图、标注数据集、SKU 参考图×2）统一生效；新增像素上限测试 5 项。
- 2026-12-22：SKU 创建时 `reference_image` 改走路径沙箱
  （`resolve_reference_path`），`../` 穿越、绝对路径、符号链接逃逸与非图片
  类型一律拒绝，且参考图须可解码；删除/复制 SKU 时对存量路径同样校验，
  避免任意文件删除/读取；新增 `tests/test_reference_path.py` 与端点回归测试。

## 0.3.3

- 2026-12-20：四处图片上传（货架图、标注数据集、SKU 参考图×2）改为分块限量
  读取（`read_upload_limited`），最多读入上限+1 字节即拒绝超大文件，不再先把
  整个请求体读进内存再查大小；新增 `tests/test_upload_limit.py` 守住该行为。

## 0.3.2

- 2026-12-19：`shelf_detector` 改为 PEP 562 懒加载 OpenCV 相关导出，未装 `cv2` 时
  `import shelf_detector`、`__version__` 与 models/config/analysis 仍可用，访问检测/
  标注等名字时才报带安装提示的 `ImportError`；新增 `tests/test_lazy_import.py` 守住该行为。

## 0.3.1

- 修复 `shelf_detector.__version__` 停留在 0.2.0 的版本漂移，新增版本一致性测试守住全部版本副本。

## 0.3.0

按 `shelf-goods-vi` 的工程结构补齐 Web 控制台：检测内核不变，新增服务端、前端与训练闭环。

### 服务端

- 新增 `backend/`：`config.py`、`database/`（SQLAlchemy 模型 + CRUD + seed）、`models/`（请求模型 +
  `DetectionService`）、`routers/`（upload / detection / skus / report / annotate / training）、
  `services/`（上传校验、路径沙箱、后台任务）、`training/`（prepare / train / export_onnx）。
- SKU 库从 `skus.json` 扩展到 SQLite，参考图仍落盘；`DetectionService` 用 SKU 行签名缓存库与引擎，
  编辑 SKU 后自动失效。
- 新增路径沙箱：`image_path` 只接受上传/数据集目录内的绝对路径，堵住"接口可读任意文件"的问题。
- 检测记录落库（四维分数、等级、耗时、完整 `detail`），提供分页历史、统计与 CSV/JSON 导出
  （CSV 带 UTF-8 BOM）。
- 标注工具打通检测 → 训练：`POST /api/annotate/from-record/{id}` 把检测框写成 YOLO 标签并复制原图。
- 训练/导出以子进程任务运行，落 `runs/logs/`，可查状态与日志；未装 `ultralytics` 时接口明确拒绝。
- 启动时自动生成 6 个合成演示 SKU 与演示货架图，空环境也能一次跑通。

### 前端

- 新增 `frontend/`：Vue3 + TypeScript + Element Plus + Vite，六个页面（仪表盘、商品检测、
  检测记录、SKU 库、标注工具、模型训练），`/api`、`/uploads` 由 Vite 代理。
- 构建产物存在时由 FastAPI 托管，前端路由回落到 `index.html`，单进程即可部署。

### 交付与运维

- 新增 `Dockerfile`（Node 构建 + Python 运行两阶段）与 `docker-compose.yml`（`/data` 卷持久化）。
- 新增 `docs/manual.md` 使用手册；README 重写为"内核 + 控制台"双入口。
- 新增 `tests/test_backend.py`（8 个集成用例，临时数据目录 + `TestClient`），内核单测仍为 155 个。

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