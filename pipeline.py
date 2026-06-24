"""
Locate Anything + Segment Anything Pipeline
使用者輸入語意文字 → Grounding DINO 框出位置 → SAM 描繪輪廓
"""

import cv2
import torch
import numpy as np
import argparse
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import to_rgba
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  安裝依賴 (首次執行請先執行 install.sh)
# ─────────────────────────────────────────────

def check_dependencies():
    missing = []
    try:
        import groundingdino
    except ImportError:
        missing.append("groundingdino-py")
    try:
        import segment_anything
    except ImportError:
        missing.append("segment-anything")
    if missing:
        raise ImportError(
            f"缺少依賴: {missing}\n請先執行: bash install.sh"
        )

# ─────────────────────────────────────────────
#  Grounding DINO — 語意定位
# ─────────────────────────────────────────────

def load_grounding_dino(config_path: str, weights_path: str, device: str):
    from groundingdino.util.inference import load_model
    model = load_model(config_path, weights_path, device=device)
    return model


def predict_boxes(model, image_path: str, text_prompt: str,
                  box_threshold: float = 0.35,
                  text_threshold: float = 0.25,
                  device: str = "cpu"):
    """
    回傳 boxes (xyxy, normalized), logits, phrases
    """
    from groundingdino.util.inference import load_image, predict
    from groundingdino.util import box_ops

    image_source, image = load_image(image_path)
    h, w, _ = image_source.shape

    boxes, logits, phrases = predict(
        model=model,
        image=image,
        caption=text_prompt,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        device=device,
    )

    # 轉換成像素座標 (xyxy)
    boxes_xyxy = box_ops.box_cxcywh_to_xyxy(boxes) * torch.tensor([w, h, w, h])
    return image_source, boxes_xyxy.cpu().numpy(), logits.cpu().numpy(), phrases


# ─────────────────────────────────────────────
#  SAM — 輪廓分割
# ─────────────────────────────────────────────

def load_sam(checkpoint_path: str, model_type: str = "vit_h", device: str = "cpu"):
    from segment_anything import sam_model_registry, SamPredictor
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    sam.to(device=device)
    predictor = SamPredictor(sam)
    return predictor


def segment_with_boxes(predictor, image_rgb: np.ndarray,
                        boxes_xyxy: np.ndarray):
    """
    對每個 bounding box 執行 SAM 分割，回傳 masks list
    """
    predictor.set_image(image_rgb)
    all_masks = []

    if len(boxes_xyxy) == 0:
        return all_masks

    input_boxes = torch.tensor(boxes_xyxy, dtype=torch.float32)

    # 批次推論
    transformed_boxes = predictor.transform.apply_boxes_torch(
        input_boxes, image_rgb.shape[:2]
    )

    masks, scores, _ = predictor.predict_torch(
        point_coords=None,
        point_labels=None,
        boxes=transformed_boxes,
        multimask_output=False,
    )
    # masks shape: (N, 1, H, W)
    for i in range(masks.shape[0]):
        all_masks.append(masks[i, 0].cpu().numpy())

    return all_masks


# ─────────────────────────────────────────────
#  視覺化
# ─────────────────────────────────────────────

PALETTE = [
    "#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4",
    "#FFEAA7", "#DDA0DD", "#98D8C8", "#F7DC6F",
    "#BB8FCE", "#F0B27A", "#82E0AA", "#85C1E9",
]


def visualize_results(image_rgb: np.ndarray,
                       boxes: np.ndarray,
                       masks: list,
                       phrases: list,
                       logits: np.ndarray,
                       output_path: str = "result.png",
                       show: bool = True):
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    fig.patch.set_facecolor("#0D1117")

    titles = ["原始圖片", "Locate Anything\n(Grounding DINO)", "Segment Anything\n(SAM)"]
    for ax, title in zip(axes, titles):
        ax.set_facecolor("#0D1117")
        ax.set_title(title, color="white", fontsize=13, fontweight="bold", pad=10)
        ax.axis("off")

    # 1. 原始圖片
    axes[0].imshow(image_rgb)

    # 2. Grounding DINO 框
    axes[1].imshow(image_rgb)
    for i, (box, phrase, logit) in enumerate(zip(boxes, phrases, logits)):
        color = PALETTE[i % len(PALETTE)]
        x1, y1, x2, y2 = box
        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=2.5, edgecolor=color,
            facecolor="none", zorder=3
        )
        axes[1].add_patch(rect)
        label = f"{phrase} {logit:.2f}"
        axes[1].text(
            x1, y1 - 6, label,
            color="white", fontsize=9, fontweight="bold",
            bbox=dict(facecolor=color, alpha=0.85, pad=2, edgecolor="none"),
            zorder=4
        )

    # 3. SAM 輪廓疊加
    axes[2].imshow(image_rgb)
    overlay = np.zeros((*image_rgb.shape[:2], 4), dtype=np.float32)

    for i, mask in enumerate(masks):
        color = to_rgba(PALETTE[i % len(PALETTE)], alpha=0.45)
        colored = np.zeros((*mask.shape, 4), dtype=np.float32)
        colored[mask] = color
        overlay = np.where(
            colored[..., 3:4] > 0,
            colored,
            overlay
        )
        # 畫邊緣
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        contour_img = np.zeros_like(image_rgb)
        cv2.drawContours(contour_img, contours, -1, (255, 255, 255), 2)
        axes[2].imshow(contour_img, alpha=0.6)

    axes[2].imshow(overlay)

    # 加上 boxes 標籤
    for i, (box, phrase) in enumerate(zip(boxes, phrases)):
        color = PALETTE[i % len(PALETTE)]
        x1, y1, x2, y2 = box
        axes[2].text(
            x1, y1 - 6, phrase,
            color="white", fontsize=9, fontweight="bold",
            bbox=dict(facecolor=color, alpha=0.85, pad=2, edgecolor="none"),
            zorder=4
        )

    plt.tight_layout(pad=1.5)
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"✅ 結果已儲存至: {output_path}")

    if show:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────
#  主程式
# ─────────────────────────────────────────────

def run_pipeline(
    image_path: str,
    text_prompt: str,
    gdino_config: str,
    gdino_weights: str,
    sam_checkpoint: str,
    sam_model_type: str = "vit_h",
    box_threshold: float = 0.35,
    text_threshold: float = 0.25,
    output_path: str = "result.png",
    device: str = None,
    show: bool = True,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🔧 使用裝置: {device}")

    # --- Step 1: 載入 Grounding DINO ---
    print("📦 載入 Grounding DINO...")
    gdino_model = load_grounding_dino(gdino_config, gdino_weights, device)

    # --- Step 2: 語意定位 ---
    print(f"🔍 語意定位: '{text_prompt}'")
    image_rgb, boxes, logits, phrases = predict_boxes(
        gdino_model, image_path, text_prompt,
        box_threshold, text_threshold, device
    )
    print(f"   找到 {len(boxes)} 個物件: {phrases}")

    if len(boxes) == 0:
        print("⚠️  未找到符合語意的物件，請調低 box_threshold 或修改提示詞")
        return

    # --- Step 3: 載入 SAM ---
    print("📦 載入 SAM...")
    sam_predictor = load_sam(sam_checkpoint, sam_model_type, device)

    # --- Step 4: 輪廓分割 ---
    print("✂️  執行分割...")
    masks = segment_with_boxes(sam_predictor, image_rgb, boxes)

    # --- Step 5: 視覺化 ---
    print("🎨 繪製結果...")
    visualize_results(image_rgb, boxes, masks, phrases, logits,
                      output_path=output_path, show=show)


# ─────────────────────────────────────────────
#  CLI 入口
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Locate Anything + Segment Anything Pipeline"
    )
    parser.add_argument("--image", required=True, help="輸入圖片路徑")
    parser.add_argument("--text", required=True, help="語意提示，例如: 'red apple . person'")
    parser.add_argument("--gdino-config", default="weights/GroundingDINO_SwinT_OGC.py")
    parser.add_argument("--gdino-weights", default="weights/groundingdino_swint_ogc.pth")
    parser.add_argument("--sam-checkpoint", default="weights/sam_vit_h_4b8939.pth")
    parser.add_argument("--sam-model-type", default="vit_h",
                        choices=["vit_h", "vit_l", "vit_b"])
    parser.add_argument("--box-threshold", type=float, default=0.35)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--output", default="result.png")
    parser.add_argument("--device", default=None, help="cpu 或 cuda")
    parser.add_argument("--no-show", action="store_true")

    args = parser.parse_args()

    run_pipeline(
        image_path=args.image,
        text_prompt=args.text,
        gdino_config=args.gdino_config,
        gdino_weights=args.gdino_weights,
        sam_checkpoint=args.sam_checkpoint,
        sam_model_type=args.sam_model_type,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        output_path=args.output,
        device=args.device,
        show=not args.no_show,
    )
