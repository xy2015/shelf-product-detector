# Shelf Product Detector

本地货架商品检测系统：用 OpenCV 模板匹配（可选 ONNX / YOLO 后端）在货架照片里定位 SKU 商品，
输出标注图、结构化 JSON 报告、CSV 清单和陈列分析评分。示例数据由脚本在本地生成，克隆后无需下载
数据集或模型权重即可跑通全流程。

两个入口共用同一套检测内核：

- **命令行 / Python 库**（`shelf_detector/`）：无服务依赖，适合批处理与嵌入脚本；
- **Web 控制台**（`backend/` FastAPI + `frontend/` Vue3）：SKU 库管理、图片检测、历史记录与报表、
  标注工具、训练与 ONNX 导出，工程结构参照 [shelf-goods-vi](https://github.com/xy2015/shelf-goods-vi)
  的 `config.py` / `database/` / `models/` / `routers/` / `training/` 分层。

> 版本历史：0.2.0 重构检测流水线（粗到细、可校验配置、修复 ONNX 后处理、155 个单测）；
> 0.3.0 补齐全栈控制台（SQLite 持久化、REST API、Vue 控制台、训练闭环、Docker）。
> 问题清单与修复对照见 [REFACTORING.md](REFACTORING.md)，使用手册见 [docs/manual.md](docs/manual.md)，
> 版本变更见 [CHANGELOG.md](CHANGELOG.md)。

## 在线演示

GitHub Pages：<https://xy2015.github.io/shelf-product-detector/>

网页端是**零依赖的演示实现**：浏览器内做颜色分割 + 最近邻匹配 + NMS，用于展示交互与报告格式，
它不是 Python 侧的模板匹配引擎，也没有后端能力。真实照片与完整流程请用下面的 Web 控制台或 CLI。

## Web 控制台

```bash
git clone https://github.com/xy2015/shelf-product-detector.git
cd shelf-product-detector

python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
pip install -e .                                        # 让后端 import 到 shelf_detector

cd frontend && npm install && npm run build && cd ..     # 可选：不构建则只用 API

cd backend
uvicorn main:app --host 0.0.0.0 --port 8000             # 打开 http://localhost:8000
```

首次启动会建表并**自动生成 6 个合成演示 SKU**（参考图 + 演示货架图都落在 `backend/uploads/`），
所以不用准备素材就能点「演示图片」看到完整结果。前端构建产物存在时，`main.py` 会顺带托管
`/`（含 `/detection` 这类前端路由），一个进程即可对外服务；只跑 API 时删掉 `frontend/dist` 即可。

### 页面

| 页面 | 做什么 |
|---|---|
| 仪表盘 | 累计/今日检测数、平均总分、四维平均分、SKU 排面排行、最近结果缩略图 |
| 商品检测 | 上传或演示图 → 调阈值/后端 → 标注图与原图对照、SKU 汇总表、排面明细、导出 CSV/JSON |
| 检测记录 | 分页历史 + 详情弹窗（四维分数、问题数、SKU 汇总）、删除、整表 CSV 导出 |
| SKU 库 | 参考图上传与替换、阈值编辑、`validate` 校验问题列表、一键重建演示库 |
| 标注工具 | 数据集图片管理、Canvas 拖框/右键删框、YOLO 标签读写、**从检测记录一键预标注** |
| 模型训练 | 数据集统计、生成 `dataset.yaml`、提交 YOLOv8 训练 / ONNX 导出任务、查看任务日志 |

### API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/upload/image` | 上传货架图，返回绝对 `filepath` 与 `/uploads/...` URL |
| POST | `/api/detection/run` | `{image_path, threshold?, backend?}` → 检测 + 分析 + 落库 |
| POST | `/api/detection/demo` | 用内置合成货架图跑一次 |
| GET | `/api/detection/history` `/record/{id}` | 历史与详情（含完整 `detail`） |
| GET/POST/PUT/DELETE | `/api/skus` `/api/skus/{sku_id}` | SKU 库增删改查、参考图上传/替换、`/validate` |
| GET | `/api/report/statistics` `/records` | 仪表盘统计、全量记录 |
| GET | `/api/report/export/record/{id}?fmt=csv\|json` | 单次检测导出（CSV 带 UTF-8 BOM） |
| GET/POST | `/api/annotate/...` | 类别、图片、标签读写、`from-record/{id}` 预标注 |
| GET/POST | `/api/training/...` | 状态、`prepare`、`train`、`export`、任务列表与日志 |

完整参数、目录约定与排障见 [docs/manual.md](docs/manual.md)。

## 主要能力

| 能力 | 说明 |
|---|---|
| 多尺度模板匹配 | 9 级尺度（0.60–1.70）+ 每候选 3 档细化，实测覆盖整图缩放 0.55–1.80 |
| 粗到细流水线 | 灰度降采样粗扫 → 平台/局部极大值取候选 → 彩色局部窗口复核 |
| 候选去重 | 向量化 NMS，同时用 IoU 与小框重叠率，兼容同一商品的尺度变体 |
| 陈列分析 | 排面 / 缺货 / 整齐度 / 错位 四维评分 + A–D 等级，阈值全部相对化 |
| 可插拔后端 | `template`（默认，离线）与 `onnx`（YOLOv5/v8 输出布局自动识别） |
| 报告 | `report.json`（schema v2）、`report.csv`（UTF-8 BOM）、`summary.csv` |
| 批处理 | 目录/glob、递归、`--limit`、`--continue-on-error`、`batch_summary.json` |
| 库校验 | `validate` 子命令检查缺文件、坏 JSON、重复 id、阈值越界、参考图无纹理 |
| Web 控制台 | 六个页面：仪表盘、商品检测、检测记录、SKU 库、标注工具、模型训练 |
| REST API | 上传、检测、SKU 增删改查、统计与 CSV/JSON 导出、YOLO 标签读写、训练/导出任务与日志 |
| 数据闭环 | 检测结果 → 一键生成 YOLO 预标注 → 生成 dataset.yaml → 微调 → 导出 ONNX → 切 `onnx` 后端 |

## 命令行快速开始

```bash
git clone https://github.com/xy2015/shelf-product-detector.git
cd shelf-product-detector
python3 -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

ONNX 后端是可选依赖，只在 `--backend onnx` 时需要：`pip install onnxruntime`。
想用 `shelf-detector` 命令而不是 `python -m shelf_detector`，改成 `pip install -e .`。

### 一键跑通示例

```bash
./scripts/run_demo.sh            # macOS / Linux
pwsh -File scripts\run_demo.ps1  # Windows PowerShell
```

等价于三条命令（`PYTHONPATH=.` 用于免安装运行）：

```bash
python -m shelf_detector demo --out examples
python -m shelf_detector validate --sku-dir examples/references
python -m shelf_detector detect --image examples/shelf.jpg \
  --sku-dir examples/references --out-dir examples/output
```

`examples/output/` 会得到 `annotated.jpg`、`report.json`、`report.csv`、`summary.csv`。

### 用真实照片

1. 把每个 SKU 的正面包装裁成参考图（尽量只保留包装，比例与实拍一致），放到同一个目录；
2. 写 `skus.json`（格式见下）；
3. `python -m shelf_detector validate --sku-dir <目录>` 先确认参考图可用；
4. `python -m shelf_detector detect ...` 检测，参考图与实拍的商品尺寸比应落在 0.55–1.80，
   超出这个范围时用 `--scales` 覆盖默认尺度网格。

## 命令行

```text
shelf-detector demo     --out DIR [--layout "sku-a,sku-b;sku-c,sku-d"]
shelf-detector detect   --image IMG --sku-dir DIR --out-dir DIR [选项]
shelf-detector batch    --images DIR|GLOB --sku-dir DIR --out-dir DIR [选项]
shelf-detector validate --sku-dir DIR
shelf-detector analyze  --report report.json [--out new.json]
```

| 选项 | 作用 |
|---|---|
| `--backend {template,onnx}` | 选择检测后端，默认 `template` |
| `--threshold F` | 覆盖每个 SKU 的接收阈值（探索用，正式报告建议用库内阈值） |
| `--scales "a,b,c"` | 覆盖模板尺度网格 |
| `--refine-factors "a,b,c"` | 覆盖候选细化倍数（相对粗尺度） |
| `--search-max-dim N` / `--verify-max-dim N` | 粗扫 / 复核阶段的最长边，`0` 表示不缩放 |
| `--search-threshold F` | 粗扫门限，只影响候选召回，低于接收阈值是有意为之 |
| `--iou-threshold F` | NMS 的 IoU 门限（两个后端都生效） |
| `--json` | 把报告 JSON 打到 stdout（仍会写文件） |
| `--no-analysis` / `--overlay-summary` | 关闭陈列分析 / 在标注图叠 SKU 面板 |
| `--model` `--names` `--confidence` `--input-size` | ONNX 后端参数 |

`batch` 额外支持 `--recursive`、`--limit N`、`--continue-on-error`；
`validate` 与 `detect` 用退出码表意（0 成功、1 有错误、2 参数错误），便于接 CI。

## SKU 库格式

`skus.json`（与参考图同目录）：

```json
{
  "skus": [
    {
      "id": "CM34108",
      "name": "倍舒特 CM34108",
      "reference": "CM34108.png",
      "threshold": 0.70,
      "category": "tissue",
      "brand": "倍舒特"
    }
  ]
}
```

- `id` 唯一，重复会被拒绝；`reference` 不允许指向 `skus.json` 所在目录之外（防止路径逃逸）；
- `threshold` 必须是 `[0, 1]` 内的数，缺省 0.72；
- 参考图会被解码一次并缓存，批量跑图不会再重复 `imread`；
- 纯色参考图（标准差 < 1）无法做归一化相关，默认直接报错，可用
  `TemplateConfig(strict_templates=False)` 跳过并记录告警。

## 检测流程

1. **粗扫**：图像灰度化并按 `search_max_dim` 降采样，对每个 SKU、每个尺度做
   `TM_CCOEFF_NORMED`；用 `dilate` 找**局部极大值**而不是"分数最高的 N 个像素"——
   后者会被单一强匹配的邻域占满，漏掉同款商品的第 2..N 个排面。
2. **候选裁剪**：每个 SKU 内按"比自己最高分低 `candidate_margin` 以上就丢弃"过滤，
   再做向量化 NMS；这一步决定了复核阶段的成本。
3. **复核**：候选先灰度细化尺度（`refine_factors`），再用**彩色**参考在
   `verify_max_dim` 分辨率下的局部窗口里匹配一次，得到最终分数与像素级位置。
4. **全局 NMS**：跨 SKU 去重，避免相似包装留下重复框。

## 陈列分析

`analyze` 把检测框换算成四个维度（权重 0.3 / 0.3 / 0.2 / 0.2，满分 100，A≥90、B≥75、C≥60）：

| 维度 | 判定 | 用到的相对量 |
|---|---|---|
| `facing` 排面 | 检出框长宽比偏离该 SKU 参考图比例 | `facing_tolerance` |
| `stockout` 缺货 | 同一排相邻两框的水平间隙过大 | `stockout_gap_ratio` × 中位框宽 |
| `neatness` 整齐度 | 排内中心线散布、间距变异系数、高度不一致 | `alignment_tolerance`、`spacing_cv_tolerance`、`height_tolerance` |
| `misplace` 错位 | 同一 SKU 在一排内被打断成多个连续块 | `min_block_facings` |

所有阈值都相对检测框尺寸或图像尺寸，因此 720p 与 4K 照片得到同一结论；行聚类容差是
`row_tolerance_ratio × 中位框高`，不再是写死的 50 px。

## 报告格式

`report.json` 顶层带 `schema_version`、`backend`、`elapsed_ms`、`params`（回显本次参数）、
`detections`、`summary`、`warnings`，开启分析时还带 `analysis`（四维分数、问题明细、SKU 汇总）。
每个检测框含 `xywh`、`xyxy`、`center`、`score`、`row`、`layer`。

`report.csv` 使用 **UTF-8 with BOM**，Excel 直接打开中文 SKU 名不乱码；`summary.csv` 汇总每 SKU 的
排面数、占比、平均分与所在层。

## ONNX / YOLO 后端

```bash
python -m shelf_detector detect --image shelf.jpg --sku-dir refs --out-dir out \
  --backend onnx --model models/shelf-yolo.onnx --names refs/names.json --confidence 0.35
```

- 输出布局按张量形状推断：`(1, 4+nc, N)`、`(1, N, 4+nc)`、YOLOv5 的 `(1, N, 5+nc)` 都支持，
  `--names` 的数量**不再**被当作模型类别数（旧实现会因此返回转置错位的数组且不报错）；
  类别数与 `names` 不一致时给出告警。
- `--input-size 0` 时从模型输入形状读取，不再写死 640。
- 后处理完全向量化：先按置信度筛选，再一次性做 NMS，不再为每个锚点构造 `Detection`。

## 性能

同一台机器（6 核、Python 3.13、OpenCV 5.0）同一张 760×680 合成货架、6 个 SKU：

| 实现 | 单图耗时 | 尺度覆盖 |
|---|---|---|
| 重构前（5 尺度、全分辨率、彩色）+ 取 top-N 像素 | ≈ 2270 ms | 0.85–1.25（下界 4/6） |
| 重构后（9 尺度、粗到细、局部极大值） | ≈ 380 ms | 0.55–1.80（全部 6/6） |

`python benchmarks/benchmark.py` 会输出当前机器上的完整数字：

```text
scenario              size  facings  found   best ms  median ms
demo_2x3           760x685        6      6     366.8      381.0
dense_4x5        1058x1136       20     20     452.3      458.3
wide_2x6          1280x660       12     12     232.2      234.2
scale_x0.75        570x514        6      6     359.1      368.7
scale_x1.5       1140x1028        6      6     406.8      425.5
```

复用同一个 `TemplateDetector` / `SkuLibrary` 时模板缩放结果会被缓存，批处理不会重复解码参考图。

## 开发与测试

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v   # 163 个用例（155 内核 + 8 后端集成）
pip install -e ".[dev]"
ruff check .
node scripts/check_web_demo.js                          # 静态演示的回归检查
python benchmarks/benchmark.py --repeats 5 --json benchmarks/results.json
python scripts/build_docs_assets.py                     # 重新生成 docs/ 的示例报告
cd frontend && npm run build                            # 控制台构建（产物由 FastAPI 托管）
```

后端集成测试用 `TestClient` 打真实路由，数据目录与 SQLite 都在临时目录里，不会污染
`backend/uploads`；覆盖上传、检测、记录、SKU 增删改查、报表导出、标注回写与数据集生成。

CI 覆盖 Python 3.10–3.13（Linux）+ Windows/macOS 单版本、`ruff`、网页演示冒烟测试与后端集成测试。

## 目录结构

```text
shelf_detector/            # 检测内核（CLI 与后端共用）
├── config.py         # TemplateConfig / OnnxConfig / AnalysisConfig（构造即校验）
├── models.py         # Sku / Detection / SkuSummary / AnalysisResult / Report
├── geometry.py       # 向量化 NMS、局部极大值、letterbox、坐标映射
├── sku_library.py    # 元数据加载、缓存、路径沙箱、validate()
├── detector.py       # 粗到细模板匹配引擎
├── analysis.py       # 四维陈列分析
├── annotator.py      # 稳定配色、带底板标签、可选汇总面板
├── report.py         # JSON / CSV（BOM）导出
├── demo_data.py      # 带纹理的合成货架与参考图生成
├── backends/         # template / onnx_yolo + 注册表工厂
└── cli.py            # demo / detect / batch / validate / analyze

backend/                   # FastAPI 服务（结构对齐 shelf-goods-vi）
├── main.py                 # 应用装配、静态托管、/api/health、/api/meta
├── config.py               # 路径/阈值/端口，全部可用环境变量覆盖
├── database/               # SQLAlchemy 模型、CRUD、建表与演示库 seed
├── models/                 # 请求模型 + DetectionService（库缓存、后端选择、分析）
├── routers/                # upload / detection / skus / report / annotate / training
├── services/               # 上传校验、路径沙箱、后台任务与日志
├── training/               # prepare_dataset / train / export_onnx
└── requirements.txt        # 运行依赖；ml-requirements.txt 为训练可选项

frontend/                  # Vue3 + TS + Element Plus + Vite 控制台
└── src/{api,router,views}/ # 六个视图 + axios 客户端 + 路由

docs/                      # GitHub Pages 静态演示 + manual.md 使用手册
benchmarks/ scripts/ tests/ examples/
Dockerfile docker-compose.yml
```

## Docker 部署

```bash
docker compose up --build      # http://localhost:8000
```

镜像两阶段构建：Node 阶段产出 `frontend/dist`，Python 阶段安装 `backend/requirements.txt` 与
`shelf_detector` 并托管构建产物；`uploads/`、`dataset/`、`runs/`、`weights/`、`exports/` 通过卷挂载到
宿主机，重建容器不丢数据与训练结果。

## 适用范围与限制

- 模板匹配适合包装固定、拍摄角度接近正面的商品；旋转超过十几度、强反光、遮挡、包装改版都会掉分，
  这类场景建议改用 ONNX / YOLO 后端并为同一 SKU 补多张参考图。
- 尺度覆盖是 0.55–1.80 倍（参考图与实拍商品的尺寸比），更极端的缩放需要 `--scales` 扩展网格，
  代价是线性增加的匹配耗时。
- 陈列分析的"缺货"是基于水平间隙的估计，不是真实库存；货架层板高度剧烈变化时应调整
  `AnalysisConfig.row_tolerance_ratio`。

## License

MIT，详见 [LICENSE](LICENSE)。