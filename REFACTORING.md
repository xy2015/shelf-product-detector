# 重构说明：问题清单与修复对照

本次重构以同机实测为依据，逐条记录"原有缺陷 → 触发方式 → 修复 → 验证方式"。
所有耗时数字取自 6 核 CPU、Python 3.13.12、OpenCV 5.0.0、NumPy 2.5.3。

## 0. 0.3.0：按 shelf-goods-vi 补齐全栈工程结构

0.1.x 是一个"能跑的单文件 demo + 静态网页"，0.2.0 把检测内核做成了可维护的库，0.3.0 解决
**工程形态**问题：没有服务端、没有持久化、标注与训练脱节、网页只是浏览器内的近似实现。

| 原状 | 问题 | 现在 |
|---|---|---|
| 只有 CLI 与 `skus.json` | 多用户/多轮使用没有状态，历史记录只能靠文件目录 | `backend/` + SQLite：SKU 表、检测记录表、训练任务表；`skus.json` 仍可被 CLI 读取 |
| `docs/index.html` 的 JS 近似实现 | 与 Python 结果不一致，曾被质疑"分数是假的" | FastAPI 直接跑真实引擎；控制台与 CLI 共用同一个 `TemplateDetector` |
| 无上传接口 | 浏览器无法把图交给 Python 侧 | `POST /api/upload/image`（类型/大小校验 + 可解码性检查） |
| 无标注流程 | 想换 YOLO 后端只能手工画框 | 标注工具 + `from-record` 预标注，检测结果直接变 YOLO 标签 |
| 训练只有 README 里的命令 | 无法在界面上看到训练状态与日志 | `training/prepare_dataset｜train｜export_onnx` + 后台任务表 + 日志查看 |
| 参考项目 `main.py` 接受任意 `image_path` | 接口可被用来读取服务器上任意文件 | `services/files.resolve_image_path` 限定在上传/数据集目录内，越界 400 |
| 参考项目训练页只给 CLI 提示 | 用户以为按钮坏了 | 状态、数据集生成、训练/导出、任务日志全部可点 |

对齐的约定：`backend/config.py` 环境变量化、`database/{models,crud,database,init_db}`、
`models/` 放业务服务、`routers/` 一资源一路由、`training/` 三个脚本、`docs/manual.md` 手册、
`Dockerfile` + `docker-compose.yml`。差异见 `docs/manual.md` 第 8 节（本项目默认模板匹配、
分析维度用 `misplace` 而非原项目的 `scatter`）。

## 1. 检测性能崩塌

**现象**：`Detector` 对每个 SKU 跑 5 个尺度、全分辨率、**彩色三通道** `matchTemplate`，
同一张 760×680 图 + 6 个 SKU 实测 **约 2270 ms/张**。

**原因**：`matchTemplate` 的代价随模板面积线性增长；再加上
`np.where(result >= threshold)` 之后又对全图候选排序，白算了大量像素。

**修复**：改为粗到细两级。
1. 灰度 + 降采样到 `search_max_dim=480` 做粗扫；
2. 只对粗候选在 `verify_max_dim=640` 的**局部窗口**用彩色参考复核；
3. 模板缩放结果按 `(sku_id, shape, factor)` 缓存。

**结果**：同图同 SKU **约 380 ms**（6× 提速），检出仍是 6/6。瓶颈随之变成 `matchTemplate`
本身（cProfile：810 次调用占 87% 时间），因此新增 `candidate_margin` 做候选裁剪
（每 SKU 只保留与自身最高分相差 0.18 以内的峰），把复核次数压下来。

## 2. 候选提取逻辑错误

**现象**：`np.where(result >= thr)` 后按分数取 top-N 像素。一个强匹配的 3×3 邻域就能占满列表，
同款商品的第 2..N 个排面拿不到候选；纯色模板则产生整片接近 1.0 的平台，置信度虚高。

**修复**：`geometry.local_maxima()` 用 `cv2.dilate` 找局部极大值，最小间距取模板短边的
`peak_min_distance_ratio`（默认 0.5），再按 SKU 做向量化 NMS。

**验证**：`tests/test_detector.py::RepeatedFacingTest` 覆盖 12 个重复排面与 25 格密集货架，
逐 SKU 计数与布局完全一致；`tests/test_geometry.py::LocalMaximaTest` 固定平台行为
（平台保留多个极大值，去重交给 NMS —— 若改成连通域合并，并排同款商品的分数脊线会被并成 1 个框）。

## 3. ONNX 后端严重 bug

| 缺陷 | 触发现象 | 修复 |
|---|---|---|
| `normalize_anchors` 用 `len(names)` 当模型类别数 | 80 类模型 `(1,84,8400)` 配上 6 个 names，返回转置错位的 `(84,8400)`，下游全是垃圾框且**不报错** | `infer_layout()` 按张量形状推断字段轴，names 只作提示；不一致时记 warning |
| 不支持 YOLOv5 的 `5+nc` | objectness 被当成类别分数 | 识别 `5+nc` 并把 objectness 乘进置信度 |
| 逐锚点 Python 循环（8400 锚点约 0.14 s），先建 `Detection` 再 NMS | 稠密输出时后处理成为瓶颈 | 全向量化：mask 过滤 → 坐标映射 → 一次 NMS → 只构造保留下来的框 |
| `input_size` 写死 640，CLI 无对应参数 | 非 640 模型输入被拒绝或错位 | 从模型输入形状推断，`--input-size` 可覆盖 |

**验证**：`tests/test_onnx_backend.py`（21 个用例）用 `FakeSession` 覆盖 `(1,84,8400)` + 6 names
的回归、`5+nc` objectness、letterbox 反变换、类别越界回退、NMS 去重与裁剪。

## 4. CLI 语义错误

- `--iou-threshold` 对默认 template 后端**静默无效**（旧 `Detector` 的 NMS 只用了默认值）
  → 现在透传到 `TemplateConfig.iou_threshold`，两个后端都生效。
- `--model` 对 onnx 不是必填，缺参在解码图片之后才失败 → 参数解析后立刻以退出码 2 报错。
- 无 `python -m shelf_detector`、无 `--json`、无批处理、无 `validate`、无 Windows 脚本
  → 新增 `__main__.py`、`detect --json`、`batch`（目录/glob/递归/limit/continue-on-error）、
  `validate`、`analyze`、`scripts/run_demo.ps1`。
- `--scales` 出错时抛裸 `ValueError` → 统一转为带参数名的 `SystemExit`。

## 5. 报告缺陷

| 缺陷 | 影响 | 修复 |
|---|---|---|
| CSV 纯 UTF-8 | Windows Excel 打开中文 SKU 名乱码 | 改 `utf-8-sig`（BOM），网页端下载同样加 BOM |
| 无每 SKU 汇总 | 只能自己数 | `summary` 段 + `summary.csv`（排面数、占比、平均分、层） |
| 无耗时、无参数回显、无 schema 版本 | 两次运行无法区分、下游无法判版本 | 加 `schema_version=2`、`elapsed_ms`、`params` |

**验证**：`tests/test_report.py`（11 个用例）断言 BOM 字节、表头字段、中文不被转义、空报告仍写表头。

## 6. `sku_library` 缺失校验与重复 IO

- 每个 SKU 每帧都 `cv2.imread`（6 SKU ≈ 3.8 ms/帧，批处理更糟）→ 解码一次并缓存。
- 坏 JSON / 缺字段 / 重复 id / 阈值越界 / 参考图不可读 → 全部转成带定位信息的
  `SkuLibraryError`，`validate()` 汇总所有问题并以退出码表意。
- 参考图路径未做防护 → `reference_path()` 用 `commonpath` 拦住目录逃逸。
- 纯色参考图 → `degenerate_std` 判定，默认报错，可配置为跳过并告警。

## 7. 尺度鲁棒性

**实测**：模板尺度误差 2% → NCC 0.82；5% → 0.70；10% → 0.54。阈值 0.70 的情况下，
尺度误差超过 5% 就基本不可能通过。

**旧实现**：5 个尺度 `(0.85, 0.92, 1.0, 1.08, 1.15)`，无细化。整图缩放到 0.85 只检出 4/6，
1.25 时 0/6。

**修复**：9 个粗尺度 `0.60…1.70`（约 15% 步进）+ 每候选 3 档细化 `(0.94, 1.00, 1.06)`。
**实测整图缩放 0.55–1.80 全部 6/6**；0.5 与 2.0 以上超出覆盖（README 已注明，可用 `--scales` 扩展）。

## 8. 网页 demo 造假

- `score = clamp(0.72 + 0.28 * (1 - dist/180), threshold, 0.9999)`：置信度被公式抬到阈值以上，
  **永远不可能低于阈值**，任何色块都被当成匹配。
- 先 `nms` 再按阈值过滤：低分重复框会挤掉高分框。
- 无匹配时回退 `PRODUCTS[0]`，空白图片也能产出"检测结果"。

**修复**：置信度改为纯颜色相似度（参考图用**同一套像素掩码**取平均色，保证可比），
低于 `MAX_COLOR_DISTANCE` 才保留；阈值过滤前移到 NMS 之前；无匹配直接丢弃。
另放大图 `getImageData` 前降采样到 1000 px（旧代码在手机拍的 12MP 图上会卡死浏览器），
框坐标映射回原图。

**验证**：`scripts/check_web_demo.js` 用 Node + 极简 canvas shim 跑真实模块，
断言内置货架 6 个 SKU 各一框、阈值 0.999 时 0 框、空白图 0 框、2400×1600 放大图仍是 6 框且坐标已还原。
该脚本已接入 CI。

## 9. 其它

- `demo_data` 的合成包装是近乎纯色，导致 NCC 平台 → 改为渐变 + 对角条纹 + 圆形 logo + 条码页脚。
- `docs/assets/report.json` 等静态数据是手写提交的，已与 760×680 的新示例脱节
  → 改为 `scripts/build_docs_assets.py` 从真实 CLI 运行生成。
- `examples/references/*.png` 未入库而 `skus.json` 入库，克隆后示例不可直接运行
  → 文档明确"示例由脚本生成"，`run_demo` 会重建参考图。
- 无 lint、无跨平台矩阵 → CI 加 `ruff`、Python 3.10–3.13 矩阵、Windows/macOS 单点与网页冒烟。
- `pyproject.toml` 缺 metadata / 工具配置 → 补 classifiers、urls、`[tool.ruff]`、`[tool.pytest.ini_options]`、`[tool.mypy]`。

## 附：如何复现数字

```bash
PYTHONPATH=. python3 benchmarks/benchmark.py --repeats 5
PYTHONPATH=. python3 -m unittest discover -s tests -v
node scripts/check_web_demo.js
```

"重构前"的对照数据来自 `git show 486cade:shelf_detector/detector.py` 在同一进程内直接运行，
使用同一张由 `demo_data.generate_demo()` 生成的图，因此可以公平比较。