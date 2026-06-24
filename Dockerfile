# ============================================================
#  LocateAnything (NVIDIA) + Segment Anything — GPU 版 Dockerfile
#  需要 NVIDIA GPU + nvidia-container-toolkit
#  CUDA 12.8（支援 Blackwell / RTX 50 系列等新顯卡，sm_120）
# ============================================================

FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
# Hugging Face 模型快取位置（建議在 docker-compose 用 volume 掛載，避免每次重建容器都重新下載 7.8GB）
ENV HF_HOME=/app/.cache/huggingface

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

# ── PyTorch（CUDA 12.8，支援含 RTX 50 系列 Blackwell 的新顯卡）──
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cu128

# ── 其餘 Python 套件（transformers / SAM / Flask 等，見 requirements.txt）──
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# ── 複製專案程式碼 ───────────────────────────────
COPY app.py ./

# ── 建立目錄（實際內容建議用 docker-compose volume 掛載，見下方說明）──
RUN mkdir -p weights examples output

# 注意：
#   1. 不在 build 階段下載 SAM 權重 —— 因為 docker-compose 會把 host 的
#      ./weights 掛載到 /app/weights，build 階段下載的檔案會被掛載蓋掉，等於做白工。
#      請先在 host 上依 README Step 5 下載好 sam_vit_h_4b8939.pth 至 ./weights/。
#   2. LocateAnything-3B 不需要手動下載，容器第一次執行時會自動透過
#      transformers 從 Hugging Face Hub 下載（約 7.8GB），請確保網路暢通，
#      並透過 volume 掛載 HF_HOME 目錄以保留快取，避免每次重啟容器都重新下載。

EXPOSE 7860

# ── 啟動 Web UI（Flask）──────────────────────────
CMD ["python", "app.py"]