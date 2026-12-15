# Shelf Product Detector 使用手册

本手册面向部署与日常使用，覆盖 Web 控制台、REST API、模型训练和常见故障。算法原理与性能数据见
[README](../README.md)，重构过程与缺陷对照见 [REFACTORING](../REFACTORING.md)。

## 1. 系统组成

| 层 | 位置 | 职责 |
|---|---|---|
| 检测内核 | `shelf_detector/` | SKU 库、模板匹配 / ONNX 后端、陈列分析、标注、报告 |
| 服务端 | `backend/` | FastAPI 路由、SQLite 持久化、上传与路径沙箱、后台训练任务 |
| 控制台 | `frontend/` | Vue3 + Element Plus 六个页面，构建产物由服务端托管 |
| 训练 | `backend/training/` | 数据集划分、YOLOv8 微调、ONNX 导出 |

命令行（`python -m shelf_detector ...`）与 Web 控制台共用同一个内核，行为一致，只是控制台多了
持久化与文件上传。

## 2. 启动

### 2.1 源码运行

```bash
python3 -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
pip install -e .

cd frontend && npm install && npm run build && cd ..   # 仅用 API 时可跳过

cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

访问 <http://127.0.0.1:8000>。首次启动会：

1. 在 `backend/` 下创建 SQLite 库 `shelf_detector.db` 与 `uploads/`、`dataset/`、`runs/`、`weights/`、`exports/`；
2. 生成 6 个合成演示 SKU（参考图 `uploads/references/demo/`）与演示货架图 `uploads/images/demo_shelf.jpg`；
3. 若 `frontend/dist` 存在，则把控制台挂到 `/`（`/detection` 等前端路由回落到 `index.html`）。

只跑接口时可用 `uvicorn main:app --port 8000`，`/api/*` 与 `/uploads/*` 照常工作。

### 2.2 Docker

```bash
docker compose up --build
```

`Dockerfile` 两阶段构建（Node 产 `dist`、Python 装依赖），`docker-compose.yml` 挂载五个数据目录，
容器重建不丢数据。关闭演示库：`SEED_DEMO_ON_STARTUP=0`。

## 3. 数据目录

所有路径都能用环境变量覆盖（见第 6 节），默认都在 `backend/` 下：

| 目录 | 内容 | 是否入库 |
|---|---|---|
| `uploads/images/` | 上传的原始货架图 | 否 |
| `uploads/results/` | 带框标注的结果图 | 否 |
| `uploads/references/` | SKU 参考图（含 `demo/` 演示图） | 否 |
| `dataset/images/`、`dataset/labels/` | 标注图片与 YOLO 标签 | 否 |
| `dataset/classes.txt`、`dataset/dataset.yaml` | 类别顺序与训练配置 | 否 |
| `runs/`、`runs/logs/` | 训练输出与任务日志 | 否 |
| `weights/best.pt`、`exports/model.onnx` | 训练权重与导出模型 | 否 |
| `shelf_detector.db` | 检测记录、SKU、任务表 | 否 |

## 4. 功能操作

### 4.1 SKU 库

1. 每个 SKU 一张**正面包装**参考图，尽量只保留包装本体，长宽比与实拍一致；
2. 「新增 SKU」先上传参考图（写入 `uploads/references/`），再填写编码、名称、阈值；
3. 阈值默认 0.72：调高更严（漏检增加），调低更松（误检增加）；单图可在检测页临时覆盖；
4. 「校验参考图」会检查文件缺失、无法解码、尺寸过小、纯色无纹理、路径逃逸，并列出问题。

参考图尺寸与实拍商品的尺寸比应落在 **0.55–1.80**；超出时用 CLI 的 `--scales` 扩展，或在
`TemplateConfig` 中自定义网格。参考图旋转超过十几度、强反光、包装改版都会显著掉分。

### 4.2 商品检测

上传（或点「演示图片」）→ 选阈值与后端 → 运行。返回内容：

- 标注图（按 SKU 稳定配色，带底板标签）与结果图 URL；
- 总分与 A–D 等级，四维分数：排面、缺货、整齐度、错位；
- SKU 排面汇总（数量、占比、平均相似度、所在层）与逐框明细；
- 可下载单次 CRUD 之外的 CSV/JSON（CSV 为 UTF-8 BOM，Excel 直接打开中文不乱码）。

后端选择：

| 后端 | 何时用 | 依赖 |
|---|---|---|
| `template` | 默认，完全离线，包装固定、近正面拍摄 | 仅 OpenCV |
| `onnx` | 遮挡、角度变化、包装多样 | `onnxruntime` + `model.onnx` + 类别顺序文件 |

`onnx` 的类别名默认取 SKU 库顺序，也可用 `ONNX_NAMES_PATH` 指定 JSON 数组（训练时的
`classes.txt` 顺序必须一致）。

### 4.3 检测记录与统计

「检测记录」支持分页、详情弹窗、删除与整表导出；「仪表盘」展示累计/今日次数、平均总分、
四维平均分、SKU 排面排行（最近 50 次）与最近结果缩略图。

删除记录不会删除上传的原图；清理磁盘需手动清 `uploads/`。

### 4.4 标注工具

- 类别顺序来自 `dataset/classes.txt`，缺失时回落到 SKU 库顺序；改动类别顺序会让已有标签错位，慎改；
- 画布左键拖拽新增框、右键点击框删除；保存写入 `dataset/labels/<同名>.txt`，格式
  `class_id cx cy w h`（全部归一化到 0–1）；
- 「从记录预标注」把某次检测的框写成标签并复制原图进数据集，人工只需修正错框，是补数据最快的路径；
- 标签里的类别索引必须小于类别数，越界会被拒绝。

### 4.5 模型训练

```bash
pip install -r backend/ml-requirements.txt      # ultralytics / onnxruntime / onnx
```

控制台顺序：**生成数据集**（可调验证集比例）→ **微调 YOLOv8** → **导出 ONNX** → 把
`backend/exports/model.onnx` 配到 `ONNX_MODEL_PATH`，在检测页切到 `onnx` 后端。

命令行等价：

```bash
python backend/training/prepare_dataset.py --val-ratio 0.2
python backend/training/train.py --data backend/dataset/dataset.yaml \
  --model yolov8n.pt --epochs 50 --imgsz 640 --batch 16 --device cpu
python backend/training/export_onnx.py --weights backend/weights/best.pt --imgsz 640
```

任务在后台子进程执行，日志写入 `runs/logs/`，控制台「任务日志」可查看末尾 400 行；状态为
`succeeded` / `failed` 并带退出码。CPU 训练 50 epoch 通常是小时级，建议先用 5–10 个 epoch 验证流程。

## 5. API 速查

| 方法 | 路径 | 关键参数 |
|---|---|---|
| GET | `/api/health`、`/api/meta` | — |
| POST | `/api/upload/image` | multipart `file` → `{filepath, url, width, height}` |
| POST | `/api/detection/run` | `{image_path, threshold?, backend?, save_result?, with_analysis?}` |
| POST | `/api/detection/demo` | — |
| GET | `/api/detection/history` | `skip`、`limit` |
| GET/DELETE | `/api/detection/record/{id}` | — |
| GET | `/api/detection/backends` | — |
| GET/POST | `/api/skus` | 列表 / 创建（需先 `POST /api/skus/reference`） |
| PUT/DELETE | `/api/skus/{sku_id}` | — |
| POST | `/api/skus/{sku_id}/reference` | multipart `file` |
| GET | `/api/skus/validate` | 返回 `{ok, problems}` |
| POST | `/api/skus/seed-demo` | 重建演示库 |
| GET | `/api/report/statistics`、`/records` | — |
| GET | `/api/report/export/record/{id}` | `fmt=csv\|json` |
| GET | `/api/report/export/records.csv` | — |
| GET/POST | `/api/annotate/labels/{name}` | `{boxes:[{cls,cx,cy,w,h}]}` |
| POST | `/api/annotate/from-record/{id}` | 预标注并复制图片 |
| GET | `/api/annotate/{classes,images,stats}` | — |
| POST | `/api/annotate/upload`、`/api/annotate/dataset/classes` | 上传数据集图片 / 写类别 |
| GET | `/api/training/status`、`/jobs`、`/jobs/{id}/log` | — |
| POST | `/api/training/prepare` | `{val_ratio}` |
| POST | `/api/training/train` | `{epochs,imgsz,batch,device,model,data?}` |
| POST | `/api/training/export` | `{weights?,imgsz,opset}` |

`image_path` 必须是上传接口返回的绝对路径，且位于上传或数据集目录内；其他路径一律 400（防止
接口被用来读取任意文件）。

## 6. 配置项

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `SHELF_DATA_DIR` | `backend/` | 数据根目录，会派生下面各项 |
| `UPLOAD_DIR` / `DATASET_DIR` / `RUNS_DIR` / `WEIGHTS_DIR` / `EXPORT_DIR` | 见第 3 节 | 单独覆盖目录 |
| `DATABASE_URL` | `sqlite:///backend/shelf_detector.db` | 可换 PostgreSQL 等 |
| `DETECTOR_BACKEND` | `template` | 默认后端 |
| `DEFAULT_THRESHOLD` | `0.72` | 新 SKU 与记录展示用的阈值 |
| `ANALYSIS_ENABLED` | `1` | 关闭后只检测不评分 |
| `SEED_DEMO_ON_STARTUP` | `1` | 空库时生成演示 SKU |
| `ONNX_MODEL_PATH` / `ONNX_NAMES_PATH` / `ONNX_CONFIDENCE` | 空 / 空 / `0.35` | onnx 后端 |
| `MAX_UPLOAD_MB` | `25` | 单文件上限 |
| `BASE_MODEL` | `yolov8n.pt` | 训练基础权重 |
| `FRONTEND_DIST` | `frontend/dist` | 控制台产物位置 |
| `HOST` / `PORT` / `CORS_ORIGINS` | `0.0.0.0` / `8000` / `*` | 服务监听与跨域 |

前端开发模式（`npm run dev`，端口 3000）通过 Vite 代理把 `/api`、`/uploads` 转到 8000，无需配 CORS。

## 7. 排障

| 现象 | 原因与处理 |
|---|---|
| `ModuleNotFoundError: cv2` | 装了精简 Python；`pip install opencv-python-headless` 或换官方安装包 |
| 启动即报 `SKU 库为空` | 演示库被关且未添加 SKU：加 SKU，或设 `SEED_DEMO_ON_STARTUP=1` 重启 |
| 检测报 `图片不在允许的目录内` | `image_path` 传了任意路径；用上传接口返回的 `filepath` |
| 检测报 `参考图缺失 / 无纹理` | 先在 SKU 库页跑「校验参考图」，替换纯色或损坏的图 |
| 切 `onnx` 报 503 | 未配置 `ONNX_MODEL_PATH`，或 `weights/model.onnx` 不存在 |
| 训练按钮禁用 | 未装 `backend/ml-requirements.txt`（`ultralytics`） |
| 训练任务 `failed` + 退出码 1 | 看「任务日志」末尾；常见是数据集为空、标签越界、显存不足 |
| 页面空白但 API 正常 | `frontend/dist` 未构建或被删；重新 `npm run build` |
| SQLite `database is locked` | 多进程同时写；用单 worker，或换 PostgreSQL 并配 `DATABASE_URL` |
| CSV 在 Excel 里乱码 | 导出已加 BOM；若自行写文件请用 `utf-8-sig` |

日志：服务端 stdout（`uvicorn` 控制台）与 `runs/logs/*.log`；测试数据目录可用 `SHELF_DATA_DIR`
指向临时目录做隔离复现。

## 8. 与 shelf-goods-vi 的取舍

| 方面 | shelf-goods-vi | 本项目 |
|---|---|---|
| 检测 | 训练好的 YOLOv8 权重（7 SKU） | 默认离线模板匹配，`onnx` 后端可选 |
| 分析维度 | `scatter` 按坐标方差硬编码（`x_std>200`、`y_std>100`） | `misplace` 按"同 SKU 在一排内被打断成多块"，阈值全部相对化 |
| 训练页 | 只给 CLI 指引 | 后台任务 + 日志查看 + ONNX 导出 |
| 端到端 | 上传需外部路径 | 上传/检测/预标注/训练在同一控制台闭环 |

本项目不附带商品数据集与训练权重：模板匹配路径开箱可用，YOLO 路径需要自己标注、训练后导出。