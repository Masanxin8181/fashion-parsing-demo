"""时尚图像服装检测与解析演示系统

基于预训练模型：
  - Faster R-CNN (ResNet-50 FPN, COCO 预训练)  目标检测
  - DeepLabV3   (ResNet-50, COCO/VOC 预训练)   语义分割
  - SegFormer-B2 (mattmdjaga/segformer_b2_clothes)  服装单品级解析
对时尚图片输出检测框 + 分割掩码叠加结果，并按服装单品（上衣、裤子、裙子、
连衣裙、鞋等）逐像素分类，生成单品解析图与占比统计。
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "torch_cache")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("TORCH_HOME", CACHE_DIR)
# Windows 下避免 libomp.dll 与 torch 自带 OpenMP 运行时冲突
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# 解析模型依赖（transformers 等）安装在系统目录 py_deps 下；
# append 到 sys.path 末尾，避免覆盖已安装的 numpy/torch 版本。
DEPS_DIR = os.path.join(BASE_DIR, "py_deps")
if os.path.isdir(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.append(DEPS_DIR)

from torchvision.models.detection import (  # noqa: E402
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.segmentation import (  # noqa: E402
    DeepLabV3_ResNet50_Weights,
    deeplabv3_resnet50,
)

# DeepLabV3 (COCO/VOC 21 类) 中 person 的语义类别索引
PERSON_LABEL = 15

# 掩码叠加颜色 (红橙) 与检测框颜色 (绿色)
MASK_COLOR = (228, 92, 44)
BOX_COLOR = (34, 168, 96)
BOX_LABEL_BG = (34, 168, 96)

IMAGE_EXTS = (".jpg", ".jpeg", ".png")

# COCO 91 类名称（索引即类别编号，0 为背景），torchvision meta 缺失时兜底
COCO_CATEGORIES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]

# 服装单品解析模型（SegFormer-B2，mattmdjaga/segformer_b2_clothes）
CLOTHES_MODEL_DIR = os.path.join(BASE_DIR, "models", "segformer_b2_clothes")
CLOTHES_HF_REPO = "mattmdjaga/segformer_b2_clothes"

# 模型输出类别（ATR 服装解析 18 类）的中文名
CLOTHES_NAMES = {
    0: "背景", 1: "帽子", 2: "头发", 3: "太阳镜", 4: "上衣", 5: "半身裙",
    6: "裤子", 7: "连衣裙", 8: "腰带", 9: "左鞋", 10: "右鞋", 11: "面部",
    12: "左腿", 13: "右腿", 14: "左臂", 15: "右臂", 16: "包", 17: "围巾",
}
# 服装/配饰单品类别（排除背景、头发、面部与四肢）
GARMENT_LABELS = {1, 3, 4, 5, 6, 7, 8, 9, 10, 16, 17}

# 每个类别一个稳定配色（背景为黑），用于单品解析叠加图
CLOTHES_COLORS = {
    0: (0, 0, 0),          # 背景
    1: (214, 39, 40),      # 帽子
    2: (127, 127, 127),    # 头发
    3: (31, 119, 180),     # 太阳镜
    4: (44, 160, 44),      # 上衣
    5: (23, 190, 207),     # 半身裙
    6: (0, 0, 255),        # 裤子
    7: (148, 103, 189),    # 连衣裙
    8: (140, 86, 75),      # 腰带
    9: (255, 127, 14),     # 左鞋
    10: (227, 119, 194),   # 右鞋
    11: (255, 187, 120),   # 面部
    12: (196, 156, 148),   # 左腿
    13: (152, 223, 138),   # 右腿
    14: (174, 199, 232),   # 左臂
    15: (255, 152, 150),   # 右臂
    16: (188, 189, 34),    # 包
    17: (0, 128, 128),     # 围巾
}


def parse_args():
    parser = argparse.ArgumentParser(description="时尚图像服装检测与解析演示系统")
    parser.add_argument("--images", default=None, help="输入图片目录")
    parser.add_argument("--output", default=None, help="输出目录")
    parser.add_argument("--threshold", type=float, default=0.6,
                        help="检测置信度阈值 (默认 0.6)")
    parser.add_argument("--classes",
                        default="person,backpack,handbag,suitcase",
                        help="关注的服装相关类别，逗号分隔，小写；传 all 显示全部类别")
    parser.add_argument("--device", default=None, help="cuda 或 cpu，默认自动选择")
    parser.add_argument("--no-grid", action="store_true", help="不生成 2x2 对比图")
    parser.add_argument("--no-parse", action="store_true",
                        help="不进行服装单品级解析")
    parser.add_argument("--parse-model", default=None,
                        help="服装单品解析模型目录，默认 models/segformer_b2_clothes")
    return parser.parse_args()


def load_models(device):
    det_weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1
    det_model = fasterrcnn_resnet50_fpn(weights=det_weights).to(device).eval()
    seg_weights = DeepLabV3_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
    seg_model = deeplabv3_resnet50(weights=seg_weights).to(device).eval()
    return det_model, det_weights, seg_model, seg_weights


def category_name(label, categories):
    if 0 <= label < len(categories):
        return categories[label]
    return f"class_{label}"


def detect_objects(model, preprocess, pil_img, device, threshold, whitelist,
                   categories):
    """Faster R-CNN 检测，返回 [{name, score, box}]，box 坐标为原图坐标。"""
    orig_w, orig_h = pil_img.size
    tensor = preprocess(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(tensor)[0]
    _, _, h, w = tensor.shape
    sx, sy = w / orig_w, h / orig_h

    boxes = pred["boxes"].cpu().numpy().copy()
    labels = pred["labels"].cpu().numpy()
    scores = pred["scores"].cpu().numpy()
    boxes[:, 0] /= sx
    boxes[:, 2] /= sx
    boxes[:, 1] /= sy
    boxes[:, 3] /= sy

    dets = []
    for box, lbl, score in zip(boxes, labels, scores):
        if score < threshold:
            continue
        name = category_name(int(lbl), categories)
        if whitelist and name.lower() not in whitelist:
            continue
        dets.append({
            "name": name,
            "score": float(score),
            "box": [float(v) for v in box],
        })
    return dets


def segment_person(model, preprocess, pil_img, device):
    """DeepLabV3 语义分割，返回原图尺寸的 person 二值掩码 (PIL L 模式)。"""
    tensor = preprocess(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(tensor)["out"]
    labels = out[0].argmax(dim=0).cpu().numpy().astype(np.uint8)
    person = (labels == PERSON_LABEL).astype(np.uint8) * 255
    mask = Image.fromarray(person, mode="L")
    mask = mask.resize(pil_img.size, Image.Resampling.NEAREST)
    return mask


def seg_overlay(pil_img, mask, alpha=0.45):
    """将 person 掩码以半透明颜色叠加到原图。"""
    base = pil_img.convert("RGB")
    color = Image.new("RGB", base.size, MASK_COLOR)
    blended = Image.blend(base, color, alpha)
    return Image.composite(blended, base, mask)


def _box_font():
    for path in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"):
        try:
            return ImageFont.truetype(path, 18)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_detections(img, dets, font=None):
    """在原图上绘制检测框与类别+置信度标签。"""
    if not dets:
        return img
    font = font or _box_font()
    draw = ImageDraw.Draw(img)
    pad = 4
    for d in dets:
        x1, y1, x2, y2 = [float(v) for v in d["box"]]
        draw.rectangle([x1, y1, x2, y2], outline=BOX_COLOR, width=3)
        text = f"{d['name']} {d['score']:.2f}"
        bbox = draw.textbbox((x1, y1), text, font=font)
        draw.rectangle([bbox[0] - pad, bbox[1] - pad, bbox[2] + pad,
                        bbox[3] + pad], fill=BOX_LABEL_BG)
        draw.text((bbox[0], bbox[1]), text, fill="white", font=font)
    return img


def _setup_cjk_font():
    import matplotlib
    from matplotlib import font_manager
    candidates = ["Microsoft YaHei", "SimHei", "SimSun",
                  "Noto Sans CJK SC", "Source Han Sans SC", "PingFang SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return True
    return False


def save_grid(panels, save_path):
    """生成 2x2 对比图：原图 / 检测 / 分割 / 叠加。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cjk = _setup_cjk_font()
    titles = (["原图", "目标检测", "语义分割", "检测+分割叠加"] if cjk
              else ["Original", "Detection", "Segmentation", "Combined"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    for ax, panel, title in zip(axes.ravel(), panels, titles):
        ax.imshow(panel)
        ax.set_title(title, fontsize=15)
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_summary(summaries, output):
    json_path = os.path.join(output, "summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    csv_path = os.path.join(output, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "category", "score", "x1", "y1", "x2", "y2"])
        for item in summaries["images"]:
            for d in item["detections"]:
                x1, y1, x2, y2 = d["box"]
                writer.writerow([item["image"], d["name"], f"{d['score']:.3f}",
                                 f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}",
                                 f"{y2:.1f}"])


def ensure_clothes_model(model_dir):
    """模型目录缺失时从 HuggingFace 下载；连不上时自动切换国内镜像。"""
    if os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        return
    os.makedirs(model_dir, exist_ok=True)
    last_err = None
    for endpoint in (None, "https://hf-mirror.com"):
        try:
            if endpoint:
                os.environ["HF_ENDPOINT"] = endpoint
            from huggingface_hub import snapshot_download
            snapshot_download(CLOTHES_HF_REPO, local_dir=model_dir)
            return
        except Exception as e:  # noqa: BLE001 - 网络失败后切换镜像重试
            last_err = e
    raise RuntimeError(f"服装单品解析模型下载失败: {last_err}")


def load_clothes_model(device, model_dir):
    """加载 SegFormer-B2 服装解析模型与图像预处理器。"""
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
    model = AutoModelForSemanticSegmentation.from_pretrained(
        model_dir).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(model_dir)
    return model, processor


def parse_clothing(model, processor, pil_img, device):
    """逐像素分类，返回原图尺寸的类别标签数组 (H, W)。"""
    inputs = processor(images=pil_img, return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    labels = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
    labels = np.asarray(Image.fromarray(labels, mode="L").resize(
        pil_img.size, Image.Resampling.NEAREST))
    return labels


def clothing_stats(labels):
    """统计各单品类别像素数量与占比。"""
    total = labels.size
    classes, counts = np.unique(labels, return_counts=True)
    stats = {}
    for c, n in zip(classes, counts):
        c = int(c)
        stats[c] = {
            "label": c,
            "name": CLOTHES_NAMES.get(c, str(c)),
            "pixels": int(n),
            "pixel_ratio": round(float(n) / total, 6),
        }
    return stats


def colorize_labels(labels):
    """把类别标签数组转成每个类别一个颜色的 RGB 图。"""
    h, w = labels.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    for c in np.unique(labels):
        out[labels == c] = CLOTHES_COLORS.get(int(c), (255, 255, 255))
    return out


def parse_overlay(pil_img, labels, alpha=0.5):
    """把单品伪彩色掩码按透明度叠加到原图，背景保持原样。"""
    rgb = np.asarray(pil_img.convert("RGB")).copy()
    colored = colorize_labels(labels)
    mask = labels != 0
    rgb[mask] = (rgb[mask].astype(np.float32) * (1 - alpha)
                 + colored[mask].astype(np.float32) * alpha).astype(np.uint8)
    return Image.fromarray(rgb)


def save_parse_figure(original, overlay, stats, save_path):
    """生成解析图：原图 / 单品解析叠加 / 类别图例与占比。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    cjk = _setup_cjk_font()
    if cjk:
        title_o, title_p, title_l = "原图", "服装单品解析", "类别图例与像素占比"
    else:
        title_o, title_p, title_l = "Original", "Item Parsing", "Legend"

    present = [c for c in sorted(stats,
                                 key=lambda c: -stats[c]["pixel_ratio"])
               if c != 0 and stats[c]["pixel_ratio"] > 0]
    fig, axes = plt.subplots(1, 3, figsize=(18, 8))
    axes[0].imshow(original)
    axes[0].set_title(title_o, fontsize=16)
    axes[0].axis("off")
    axes[1].imshow(overlay)
    axes[1].set_title(title_p, fontsize=16)
    axes[1].axis("off")

    ax = axes[2]
    ax.axis("off")
    ax.set_title(title_l, fontsize=16, loc="left")
    handles = []
    for c in present:
        s = stats[c]
        color = tuple(v / 255.0
                      for v in CLOTHES_COLORS.get(c, (255, 255, 255)))
        handles.append(Patch(facecolor=color, edgecolor="black",
                             label=f"{s['name']}  {s['pixel_ratio']:.1%}"))
    if handles:
        ax.legend(handles=handles, loc="upper left", fontsize=13,
                  frameon=False, labelspacing=0.8)
    else:
        ax.text(0.05, 0.5,
                "未检测到服装单品" if cjk else "No clothing item",
                fontsize=15, ha="left", va="center")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_parse_summary(summaries, output):
    csv_path = os.path.join(output, "summary_parse.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "class", "label", "pixels", "pixel_ratio"])
        for item in summaries["images"]:
            parse = item.get("clothing_parse") or {}
            for s in parse.get("classes", {}).values():
                writer.writerow([item["image"], s["name"], s["label"],
                                 s["pixels"], f"{s['pixel_ratio']:.6f}"])


def main():
    args = parse_args()
    device_name = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    print(f"使用设备: {device}")

    images_dir = args.images or os.path.join(BASE_DIR, "test")
    output_dir = args.output or os.path.join(BASE_DIR, "results")
    os.makedirs(output_dir, exist_ok=True)
    print("加载预训练模型，首次运行会自动下载权重 ...")
    det_model, det_weights, seg_model, seg_weights = load_models(device)

    parse_model = parse_processor = None
    parse_model_dir = args.parse_model or CLOTHES_MODEL_DIR
    if args.no_parse:
        print("跳过服装单品解析 (--no-parse)")
    else:
        try:
            ensure_clothes_model(parse_model_dir)
            parse_model, parse_processor = load_clothes_model(
                device, parse_model_dir)
            print(f"服装单品解析模型已加载: {os.path.basename(parse_model_dir)}")
        except Exception as e:  # noqa: BLE001 - 解析模型不可用时降级运行
            print(f"服装单品解析模型不可用，本次跳过单品解析: {e}")
            parse_model = None

    categories = det_weights.meta.get("categories") or COCO_CATEGORIES
    if not categories or categories[0] != "__background__":
        categories = COCO_CATEGORIES
    whitelist = (set() if args.classes.strip().lower() == "all"
                 else {c.strip().lower() for c in args.classes.split(",")
                       if c.strip()})
    det_pre = det_weights.transforms()
    seg_pre = seg_weights.transforms()

    images = sorted(n for n in os.listdir(images_dir)
                    if n.lower().endswith(IMAGE_EXTS))
    if not images:
        print(f"目录 {images_dir} 中没有找到图片")
        return

    summaries = {
        "detection_model": "torchvision fasterrcnn_resnet50_fpn (COCO)",
        "segmentation_model": "torchvision deeplabv3_resnet50 (COCO/VOC)",
        "clothing_parse_model": CLOTHES_HF_REPO,
        "confidence_threshold": args.threshold,
        "target_classes": sorted(whitelist) or "all",
        "images": [],
    }

    for name in images:
        path = os.path.join(images_dir, name)
        pil_img = Image.open(path).convert("RGB")
        stem = os.path.splitext(name)[0]
        print(f"\n[{name}] 尺寸 {pil_img.size}")

        t0 = time.time()
        dets = detect_objects(det_model, det_pre, pil_img, device,
                              args.threshold, whitelist, categories)
        t_det = time.time() - t0
        text = ", ".join(f"{d['name']} {d['score']:.2f}" for d in dets)
        print(f"  检测到 {len(dets)} 个目标 ({t_det:.1f}s): {text or '无'}")

        t0 = time.time()
        mask = segment_person(seg_model, seg_pre, pil_img, device)
        t_seg = time.time() - t0
        mask_ratio = float(np.asarray(mask).mean()) / 255.0
        print(f"  person 区域占比 {mask_ratio:.1%} ({t_seg:.1f}s)")

        parse_stats = None
        if parse_model is not None:
            t0 = time.time()
            labels = parse_clothing(parse_model, parse_processor, pil_img,
                                    device)
            t_parse = time.time() - t0
            parse_stats = clothing_stats(labels)
            garment = {c: s for c, s in parse_stats.items()
                       if c in GARMENT_LABELS and s["pixel_ratio"] > 0}
            garment_ratio = sum(s["pixel_ratio"] for s in garment.values())
            parse_overlay_img = parse_overlay(pil_img, labels)
            mask_path = os.path.join(output_dir, f"mask_{stem}.png")
            # 单品蒙版用无损 PNG 保存，保证类别配色逐像素可核对
            Image.fromarray(colorize_labels(labels)).save(mask_path)
            parse_path = os.path.join(output_dir, f"parse_{stem}.jpg")
            save_parse_figure(pil_img, parse_overlay_img, parse_stats,
                              parse_path)
            found = "、".join(
                f"{s['name']} {s['pixel_ratio']:.1%}"
                for c, s in sorted(garment.items(),
                                   key=lambda kv: -kv[1]["pixel_ratio"]))
            print(f"  服装单品解析 {t_parse:.1f}s, 服装占比 {garment_ratio:.1%}: "
                  f"{found or '无'}")
            print(f"  单品蒙版已保存: {mask_path}")
            print(f"  单品解析图已保存: {parse_path}")

        overlay = draw_detections(seg_overlay(pil_img, mask), dets)
        overlay_path = os.path.join(output_dir, f"overlay_{stem}.jpg")
        overlay.save(overlay_path, quality=95)
        print(f"  叠加结果已保存: {overlay_path}")

        if not args.no_grid:
            det_only = draw_detections(pil_img.copy(), dets)
            seg_only = seg_overlay(pil_img, mask)
            grid_path = os.path.join(output_dir, f"grid_{stem}.jpg")
            save_grid([pil_img, det_only, seg_only, overlay], grid_path)
            print(f"  对比图已保存: {grid_path}")

        item = {
            "image": name,
            "size": list(pil_img.size),
            "detections": dets,
            "person_mask_ratio": round(mask_ratio, 4),
            "detection_time_s": round(t_det, 2),
            "segmentation_time_s": round(t_seg, 2),
        }
        if parse_stats is not None:
            garment = {c: s for c, s in parse_stats.items()
                       if c in GARMENT_LABELS and s["pixel_ratio"] > 0}
            item["clothing_parse"] = {
                "model": CLOTHES_HF_REPO,
                "classes": {str(c): s for c, s in parse_stats.items()},
                "garment_classes": {str(c): s for c, s in garment.items()},
                "garment_pixel_ratio": round(
                    sum(s["pixel_ratio"] for s in garment.values()), 6),
                "parse_time_s": round(t_parse, 2),
            }
        summaries["images"].append(item)

    write_summary(summaries, output_dir)
    write_parse_summary(summaries, output_dir)
    print(f"\n全部完成，结果保存在 {os.path.abspath(output_dir)}")


if __name__ == "__main__":
    main()
