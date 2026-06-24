# ============================================================
#  Locate Anything + Segment Anything — Dockerfile
#  支援 CPU / NVIDIA GPU (CUDA 11.8)
# ============================================================

# 使用 CUDA 基底映像（如只用 CPU 可改為 python:3.10-slim）
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

# 避免互動式提示
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# ── 系統依賴 ─────────────────────────────────────
RUN apt-get update && apt-get install -y \
    python3.10 python3-pip python3.10-dev \
    git curl wget \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# python3 → python
RUN ln -sf /usr/bin/python3.10 /usr/bin/python && \
    ln -sf /usr/bin/pip3 /usr/bin/pip

WORKDIR /app

# ── Python 基礎套件 ──────────────────────────────
RUN pip install --no-cache-dir \
    torch==2.0.1 torchvision==0.15.2 \
    --index-url https://download.pytorch.org/whl/cu118

RUN pip install --no-cache-dir \
    opencv-python-headless \
    matplotlib \
    Pillow \
    gradio==4.31.0 \
    supervision

# ── Grounding DINO ───────────────────────────────
RUN git clone https://github.com/IDEA-Research/GroundingDINO.git && \
    cd GroundingDINO && pip install --no-cache-dir -e .

# ── Segment Anything ─────────────────────────────
RUN pip install --no-cache-dir \
    git+https://github.com/facebookresearch/segment-anything.git

# ── 複製專案程式碼 ───────────────────────────────
COPY pipeline.py app.py ./

# ── 建立目錄 ─────────────────────────────────────
RUN mkdir -p weights examples

# ── 下載模型權重（build 時下載，也可掛載 volume 跳過）──
# 若不想在 build 時下載，移除下面三行，改用 volume 掛載
RUN curl -L "https://raw.githubusercontent.com/IDEA-Research/GroundingDINO/main/groundingdino/config/GroundingDINO_SwinT_OGC.py" \
         -o weights/GroundingDINO_SwinT_OGC.py
RUN curl -L "https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth" \
         -o weights/groundingdino_swint_ogc.pth
RUN curl -L "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth" \
         -o weights/sam_vit_h_4b8939.pth

# ── 開放 Gradio 埠 ───────────────────────────────
EXPOSE 7860

# ── 啟動 Web UI ──────────────────────────────────
CMD ["python", "app.py"]
