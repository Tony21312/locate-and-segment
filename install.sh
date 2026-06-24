#!/bin/bash
# ============================================================
#  Locate Anything + Segment Anything — 一鍵安裝腳本
#  支援 Linux / macOS (需要 Python 3.8+, pip)
# ============================================================

set -e

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Locate + Segment Anything 環境安裝"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# ── 1. 基礎套件 ──────────────────────────────────
echo ""
echo "📦 安裝基礎套件..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu -q
pip install opencv-python-headless matplotlib Pillow gradio -q

# ── 2. Grounding DINO ────────────────────────────
echo ""
echo "📦 安裝 Grounding DINO..."
if [ ! -d "GroundingDINO" ]; then
    git clone https://github.com/IDEA-Research/GroundingDINO.git --quiet
fi
cd GroundingDINO
pip install -e . -q
cd ..

# ── 3. Segment Anything ──────────────────────────
echo ""
echo "📦 安裝 Segment Anything (SAM)..."
pip install git+https://github.com/facebookresearch/segment-anything.git -q

# ── 4. 建立權重目錄 ───────────────────────────────
mkdir -p weights

# ── 5. 下載 Grounding DINO 設定與權重 ────────────
echo ""
echo "⬇️  下載 Grounding DINO 設定檔..."
if [ ! -f "weights/GroundingDINO_SwinT_OGC.py" ]; then
    curl -sL "https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py" \
         -o weights/GroundingDINO_SwinT_OGC.py
    echo "   ✅ GroundingDINO_SwinT_OGC.py"
fi

echo "⬇️  下載 Grounding DINO 權重 (~694MB)..."
if [ ! -f "weights/groundingdino_swint_ogc.pth" ]; then
    curl -L "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth" \
         -o weights/groundingdino_swint_ogc.pth \
         --progress-bar
    echo "   ✅ groundingdino_swint_ogc.pth"
fi

# ── 6. 下載 SAM 權重 ──────────────────────────────
echo ""
echo "⬇️  下載 SAM ViT-H 權重 (~2.4GB)..."
if [ ! -f "weights/sam_vit_h_4b8939.pth" ]; then
    curl -L "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth" \
         -o weights/sam_vit_h_4b8939.pth \
         --progress-bar
    echo "   ✅ sam_vit_h_4b8939.pth"
fi

# ── 7. 建立範例圖片目錄 ───────────────────────────
mkdir -p examples
echo ""
echo "📁 範例圖片目錄已建立: examples/"
echo "   → 請放入你自己的圖片，或直接在 UI 上傳"

# ── 完成 ──────────────────────────────────────────
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  ✅ 安裝完成！"
echo ""
echo "  🖥️  啟動 Web UI:"
echo "       python app.py"
echo ""
echo "  📟  命令列執行:"
echo "       python pipeline.py \\"
echo "         --image your_image.jpg \\"
echo "         --text \"cat . dog . person\""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
