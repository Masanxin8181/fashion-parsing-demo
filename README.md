# 基于预训练模型的时尚图像服装检测与解析演示系统

本项目源WTU《时尚智能：理论、技术及应用》课程结课作业，满足调用预训练模型，对时尚图片完成目标检测、人体语义分割与**服装单品级解析**（可区分上衣、裤子、半身裙、连衣裙、腰带、鞋、帽子、太阳镜、围巾、包等单品）。

## 使用模型

| 阶段 | 模型 | 任务 |
| --- | --- | --- |
| 目标检测 | Faster R-CNN (ResNet-50 FPN, COCO 预训练) | 检测 person、handbag、suitcase 等目标，输出检测框与置信度 |
| 语义分割 | DeepLabV3 (ResNet-50, COCO/VOC 预训练) | 提取 person 语义区域作为服装主体掩码 |
| 服装单品解析 | SegFormer-B2（`mattmdjaga/segformer_b2_clothes`，ATR 服装解析数据集微调） | 逐像素识别服装单品，输出 18 类解析结果 |

服装单品解析的 18 个类别：背景、帽子、头发、太阳镜、上衣、半身裙、裤子、连衣裙、腰带、左鞋、右鞋、面部、左腿、右腿、左臂、右臂、包、围巾。其中帽子、太阳镜、上衣、半身裙、裤子、连衣裙、腰带、左鞋、右鞋、包、围巾共 11 类属于**服装/配饰单品**，其余为人体部位，用于统计服装占比。

## 环境要求

- Python 3.9+
- PyTorch + torchvision（0.13+）
- Pillow、matplotlib、numpy
- transformers、safetensors、huggingface_hub（已随系统放在 `py_deps/`，脚本会自动加入搜索路径，无需额外安装）

安装（CPU 版）：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install pillow matplotlib numpy
```

## 使用方法

```bash
python demo.py
```

或双击 `run_demo.bat`。默认处理 `test/` 下的全部图片，结果输出到 `results/`。

首次运行会自动下载权重到本地：Faster R-CNN（约 160MB）、DeepLabV3（约 150MB）下载到 `torch_cache/`，SegFormer-B2（约 109MB）下载到 `models/segformer_b2_clothes/`。解析模型下载失败时会自动切换国内镜像（`hf-mirror.com`）重试；也可手动设置 `HF_ENDPOINT` 环境变量指定镜像。

## 常用参数

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--images` | 输入图片目录 | `test` |
| `--output` | 输出目录 | `results` |
| `--threshold` | 检测置信度阈值 | `0.6` |
| `--classes` | 关注的检测类别，逗号分隔，小写 | `person,backpack,handbag,suitcase` |
| `--classes all` | 显示全部检测类别 | |
| `--device cuda` | 指定 GPU | 自动选择 |
| `--no-grid` | 不生成 2x2 对比图 | |
| `--no-parse` | 跳过服装单品解析 | |
| `--parse-model` | 指定单品解析模型目录 | `models/segformer_b2_clothes` |

## 输出说明

- `overlay_<图片名>.jpg`：检测框 + person 分割掩码叠加结果；
- `grid_<图片名>.jpg`：2x2 对比图（原图 / 目标检测 / 语义分割 / 叠加）；
- `parse_<图片名>.jpg`：服装单品解析图（原图 / 单品解析叠加 / 类别图例与像素占比）；
- `mask_<图片名>.png`：单品类别伪彩色蒙版（每类一种颜色，无损 PNG）；
- `summary.json`：每张图片的检测框、置信度、person 掩码占比、服装单品各类别像素占比与耗时；
- `summary.csv`：检测结果明细；
- `summary_parse.csv`：每张图片各单品类别的像素数与占比。

## 说明与局限

- 基础部分按题目要求使用 `torchvision.models.detection.fasterrcnn_resnet50_fpn(pretrained=True)` 与 `torchvision.models.segmentation.deeplabv3_resnet50(pretrained=True)`（新版 API 使用 weights 枚举），服装单品解析为在基础框架上的扩展。
- Faster R-CNN 为 COCO 预训练，默认只显示 person、backpack、handbag、suitcase 等与时尚相关的类别，避免无关背景目标干扰。
- SegFormer-B2 单品解析在 512x512 输入下逐像素输出 18 类标签，CPU 下每张约 1-2 秒；解析边界在小目标（腰带、太阳镜）上可能存在一定误差，属于正常现象。
- CPU 下检测与分割每张图约需 10-30 秒，GPU 上更快。
