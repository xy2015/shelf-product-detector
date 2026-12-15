# Shelf Product Detector

本地货架商品检测工具：用 OpenCV 模板匹配（可选 ONNX / YOLO 后端）在货架照片里定位 SKU 商品，
输出标注图、结构化 JSON 报告、CSV 清单和陈列分析评分。示例数据由脚本在本地生成，克隆后无需下载
数据集或模型权重即可跑通全流程。

> 0.2.0 是一次完整重构：粗到细的检测流水线、可校验的配置对象、相对量化的陈列分析、
> 修复过的 ONNX 后处理、Windows 脚本与 155 个单元测试。问题清单与修复对照见
> [REFACTORING.md](REFACTORING.md)，版本变更见 [CHANGELOG.md](CHANGELOG.md)。

## 在线演示

GitHub Pages：<https://xy2015.github.io/shelf-product-detector/>

网页端是**零依赖的演示实现**：浏览器内做颜色分割 + 最近邻匹配 + NMS，用于展示交互与报告格式，
它不是 Python 侧的模板匹配引擎。真实照片请用下面的 CLI。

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

## 快速开始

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
PYTHONPATH=. python3 -m unittest discover -s tests -v   # 155 个用例
pip install -e ".[dev]"
ruff check .
node scripts/check_web_demo.js                          # 静态演示的回归检查
python benchmarks/benchmark.py --repeats 5 --json benchmarks/results.json
python scripts/build_docs_assets.py                     # 重新生成 docs/ 的示例报告
```

CI 覆盖 Python 3.10–3.13（Linux）+ Windows/macOS 单版本、`ruff` 与网页演示冒烟测试。

## 目录结构

```text
shelf_detector/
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
├── cli.py            # demo / detect / batch / validate / analyze
└── __main__.py       # python -m shelf_detector
benchmarks/benchmark.py     # 延迟、密集场景、尺度鲁棒性
scripts/                    # run_demo.sh / run_demo.ps1 / build_docs_assets.py / check_web_demo.js
docs/                       # GitHub Pages 静态演示（数据由脚本生成）
tests/                      # 155 个 unittest 用例
```

## 适用范围与限制

- 模板匹配适合包装固定、拍摄角度接近正面的商品；旋转超过十几度、强反光、遮挡、包装改版都会掉分，
  这类场景建议改用 ONNX / YOLO 后端并为同一 SKU 补多张参考图。
- 尺度覆盖是 0.55–1.80 倍（参考图与实拍商品的尺寸比），更极端的缩放需要 `--scales` 扩展网格，
  代价是线性增加的匹配耗时。
- 陈列分析的"缺货"是基于水平间隙的估计，不是真实库存；货架层板高度剧烈变化时应调整
  `AnalysisConfig.row_tolerance_ratio`。

## License

MIT，详见 [LICENSE](LICENSE)。