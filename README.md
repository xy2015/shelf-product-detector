# Shelf Product Detector

本地货架商品检测 Demo：基于 OpenCV 模板匹配，在货架图片中定位 SKU 商品，输出标注图、JSON 报告和 CSV 清单。项目不依赖深度学习模型下载，示例数据由脚本本地生成，可直接离线运行。

## 在线演示

GitHub Pages 中文演示：<https://xy2015.github.io/shelf-product-detector/>

页面支持上传货架图片、运行浏览器内置简化模板匹配、查看标注框、坐标、置信度和 JSON / CSV 报告下载。完整 OpenCV 模板匹配与 ONNX / YOLO 后端仍通过本地 Python CLI 运行。

## 功能

- 网页端上传货架图片，浏览器离线运行示例商品定位
- 按 SKU 参考图在货架图片中匹配商品位置
- 多尺度模板匹配，适配轻微尺寸差异
- NMS 去重：同一商品只保留置信度最高的检测框
- 可插拔后端：默认 OpenCV 模板匹配，可选 ONNX Runtime YOLO 后端
- 输出标注图片、结构化 JSON 报告和 CSV 清单
- 内置合成示例图与单元测试，无需准备数据集

## Demo 结果

运行 `./scripts/run_demo.sh` 后，会在 `examples/output/` 生成：

| 文件 | 说明 |
|---|---|
| `examples/output/annotated.jpg` | 商品框、SKU 编号和置信度标注图 |
| `examples/output/report.json` | 检测框、坐标、置信度、图片尺寸 |
| `examples/output/report.csv` | 表格形式的检测清单，可导入 Excel |

## 快速开始

### 环境要求

- Python 3.10+
- OpenCV Headless
- NumPy

### 安装依赖

```bash
cd shelf-product-detector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

ONNX 后端为可选依赖；只有使用 `--backend onnx` 时才需要安装：

```bash
pip install onnxruntime
```

### 一键生成示例并检测

```bash
./scripts/run_demo.sh
```

等价于两条命令：

```bash
PYTHONPATH=. python3 -m shelf_detector.cli generate-demo --out examples
PYTHONPATH=. python3 -m shelf_detector.cli detect \
  --image examples/shelf.jpg \
  --sku-dir examples/references \
  --out-dir examples/output
```

### 运行测试

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

## 项目结构

```text
shelf-product-detector/
├── shelf_detector/
│   ├── __init__.py          # 包信息与版本
│   ├── models.py            # Sku、Detection、Report 数据模型
│   ├── sku_library.py       # SKU 元数据与参考图加载
│   ├── detector.py          # 模板匹配、候选框提取、NMS
│   ├── annotator.py         # 检测框与标签绘制
│   ├── report.py            # JSON / CSV 报告导出
│   ├── demo_data.py         # 合成货架图与参考图生成器
│   ├── backends/            # 可插拔检测后端
│   │   ├── base.py          # 后端接口
│   │   ├── template.py       # OpenCV 模板匹配后端
│   │   └── onnx_yolo.py     # ONNX Runtime YOLO 后端
│   └── cli.py               # 命令行入口
├── examples/
│   ├── shelf.jpg            # 示例货架图（脚本生成）
│   ├── references/          # SKU 参考图、skus.json 与 names.json
│   └── output/             # 标注图与检测报告
├── tests/
│   ├── test_detector.py     # 检测流程与 NMS 测试
│   ├── test_backends.py      # 后端工厂、letterbox 与 ONNX 解析测试
│   └── test_report.py       # JSON / CSV 导出测试
├── scripts/
│   └── run_demo.sh          # Demo 一键运行脚本
├── docs/                    # GitHub Pages 中文交互演示页面与资源
│   ├── index.html
│   └── assets/
│       ├── detector.js      # 浏览器端简化示例检测逻辑
│       └── app.js           # 上传、标注渲染、结果列表与报告导出
├── .github/workflows/
│   ├── tests.yml            # 单元测试 CI
│   └── pages.yml            # GitHub Pages 部署工作流
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## SKU 库格式

参考图目录下的 `skus.json`：

```json
{
  "skus": [
    {
      "id": "sku-a",
      "name": "Orange Soda",
      "reference": "sku-a.png",
      "threshold": 0.70
    }
  ]
}
```

- `id`：SKU 唯一编号，标注图中显示该编号
- `name`：商品名称，写入报告
- `reference`：参考图片文件名，相对于 `skus.json` 所在目录
- `threshold`：模板匹配置信度阈值，低于该值的候选框被丢弃

## ONNX / YOLO 后端

默认 Demo 使用 `template` 后端。切换到 ONNX 后端：

```bash
PYTHONPATH=. python3 -m shelf_detector.cli detect \
  --image examples/shelf.jpg \
  --sku-dir examples/references \
  --out-dir examples/output-onnx \
  --backend onnx \
  --model models/shelf-yolo.onnx \
  --names examples/references/names.json \
  --confidence 0.35
```

- `--model`：导出的 YOLO ONNX 模型路径；模型文件未随仓库提供。
- `--names`：模型类别索引到 SKU ID 的 JSON 数组，顺序需要与训练类别一致。
- 支持两种常见输出布局：`[1, 4+类别数, 锚点数]`（YOLOv8）和 `[1, 锚点数, 4+类别数]`。
- 预处理包含 letterbox 缩放、RGB 归一化和 CHW 张量转换；检测框会映射回原图尺寸。

## 检测流程

1. 按 `--backend` 选择模板匹配后端或 ONNX/YOLO 后端。
2. 模板后端在多个尺度下执行 `cv2.matchTemplate`（`TM_CCOEFF_NORMED`）；ONNX 后端执行模型推理并解析 YOLO 输出。
3. 提取超过阈值的候选框，并按置信度排序。
4. 全局 NMS 去除重叠重复框，同一位置保留分数最高的匹配。
5. 在原图上绘制框和标签，导出 JSON、CSV。

## 适用范围与限制

- 模板匹配适合包装固定、拍摄角度和尺寸变化不大的商品图。
- 旋转、遮挡、强反光、包装改版或完全不同的摆放角度，可能需要为同一 SKU 补充多张参考图。
- 当前 Demo 使用合成图片；接入真实货架照片后，建议先核对参考图与实拍图的光照、比例和裁切一致性。

## 可选扩展方向

- 网页端接入 ONNX Runtime Web 或后端 API，替换浏览器简化示例检测
- 同一 SKU 支持多张参考图
- 增加模板匹配与 ONNX 检测结果的对比模式
- 货架区域分割、商品行列统计和缺货检测

## License

MIT，详见 [LICENSE](LICENSE)。
