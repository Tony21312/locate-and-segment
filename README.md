# 🔍✂️ LocateAnything (NVIDIA) + Segment Anything

語意驅動的零樣本物件定位與精確輪廓分割工具。

```
使用者輸入文字（例如 "cat . dog" 或 "people wearing red shirts"）
         ↓
LocateAnything-3B（NVIDIA 視覺語言模型，VLM）
  → 理解文字語意，在圖片中找出對應物件
  → 以 Parallel Box Decoding 直接生成 <box><x1><y1><x2><y2></box> 座標
         ↓
SAM（Segment Anything）
  → 接收 Bounding Box 作為「提示」(prompt)
  → 以 Box 為範圍，精確找出物件的像素輪廓
         ↓
合成視覺化結果
```

> ℹ️ 本專案原本使用 **Grounding DINO** 做語意定位，目前已改用 NVIDIA 發布的 **LocateAnything-3B**（同樣是零樣本開放詞彙定位，但底層是 VLM 而非偵測模型）。舊版程式碼保留在 `old_app.py` 供參考與比較。

---

## 📁 專案結構

```
locate_and_segment/
├── app.py                 # Flask Web UI（目前使用版本，LocateAnything-3B + SAM）
├── old_app.py              # 舊版（Grounding DINO + SAM），保留供參考
├── requirements.txt        # app.py 所需 Python 套件（不含 torch，見 Step 3 / Step 4）
├── install.sh              # ⚠️ 對應的是 old_app.py 的依賴（見下方「已知差異」）
├── weights/                 # SAM 模型權重（手動下載）
│   └── sam_vit_h_4b8939.pth
└── （LocateAnything-3B 不需手動下載，會在第一次執行時自動從 Hugging Face 下載）
```

> ⚠️ **已知差異**：目前的 `install.sh` 仍是針對舊版 `old_app.py`（Grounding DINO 路線）撰寫的，會安裝 CPU 版 PyTorch、複製 GroundingDINO 原始碼、下載 GroundingDINO 權重。若要執行目前的 `app.py`（LocateAnything-3B 路線），請依照下方「Step 3 ~ Step 6」手動安裝，**不要直接執行 `install.sh`**，或請先更新該腳本後再使用。

---

## 🐍 使用 Miniconda 建構環境

本專案使用 **Miniconda** 建立獨立環境，環境名稱為 `locate_sam`，避免和系統 Python 套件衝突。

### Step 1：安裝 Miniconda

前往 [docs.anaconda.com/miniconda](https://docs.anaconda.com/miniconda/) 下載並安裝。

安裝完成後，開啟 **Anaconda Prompt**（之後所有指令都在這裡執行）。

---

### Step 2：建立並啟動 conda 環境

```bash
conda create -n locate_sam python=3.10 -y
conda activate locate_sam
```

> ⚠️ 之後每次要使用本專案，都要先執行 `conda activate locate_sam`。

---

### Step 3：安裝 PyTorch（含 CUDA）

**請先確認自己的顯卡與驅動版本**：

```bash
nvidia-smi
```

右上角會顯示 `CUDA Version`（驅動支援的上限版本），再依照下表選擇對應的 PyTorch 安裝指令：

| 顯卡世代 | 範例型號 | 建議安裝指令 |
|---|---|---|
| RTX 20/30/40 系列 | RTX 2080, 3090, 4090 | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121` |
| **RTX 50 系列（Blackwell）** | RTX 5060 Ti, 5070, 5080, 5090 | `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` |

> 🚨 **新顯卡（RTX 50 系列）請特別注意**：Blackwell 架構的 compute capability 為 `sm_120`，舊版 PyTorch（cu118/cu121 等較舊 build）**不包含**對應的編譯 kernel，執行時會出現：
> ```
> RuntimeError: CUDA error: no kernel image is available for execution on the device
> ```
> 或是警告 `is not compatible with the current PyTorch installation`。請務必安裝 **cu128 以上**版本的 PyTorch。若安裝後仍有相容性問題，可改用 nightly 版本：
> ```bash
> pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu128
> ```

確認安裝成功且為 GPU 版本（注意版本號結尾不能是 `+cpu`）：

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

應該看到類似 `2.x.x+cu128`、CUDA 版本號（不是 `None`），以及 `True`。

---

### Step 4：安裝 LocateAnything-3B 與 SAM 相關套件

LocateAnything-3B 透過 Hugging Face `transformers` 以 `trust_remote_code=True` 載入（屬於 `custom_code` 模型），所需套件已整理在 `requirements.txt`：

```bash
conda activate locate_sam

pip install -r requirements.txt
```

> ⚠️ `requirements.txt` **不包含** `torch` / `torchvision`，請務必先完成 Step 3（依顯卡安裝對應 CUDA 版本的 PyTorch），再執行這一步，否則會裝到無對應 CUDA 版本的 torch。

> 💡 模型本身（`nvidia/LocateAnything-3B`，約 7.8 GB）**不需要手動下載**。第一次執行 `app.py` 並送出請求時，`transformers` 會自動從 Hugging Face Hub 下載並快取到本機（預設位置：`~/.cache/huggingface`），請確保網路暢通並保留足夠硬碟空間。

> 📜 **授權須知**：LocateAnything-3B 採用 NVIDIA 非商業研究授權（僅供學術與非商業研究使用），請依其授權條款使用，勿用於商業用途。

> 💡 如果改用 `old_app.py`（Grounding DINO 路線），則需另外安裝 Visual Studio Build Tools 並編譯 GroundingDINO，步驟可參考 `install.sh` 或舊版安裝流程；目前版本的 `app.py` **不需要**任何 C++ 編譯環境。

---

### Step 5：下載 SAM 模型權重

LocateAnything-3B 不需手動下載，但 SAM 仍需手動下載權重檔：

```bash
mkdir weights
cd weights

curl -L "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth" -o sam_vit_h_4b8939.pth

cd ..
```

| 檔案 | 大小 | 用途 |
|------|------|------|
| `sam_vit_h_4b8939.pth` | ~2.4 GB | SAM 權重（vit_h，最準確） |

> 若想改用較小、較快的 `vit_b` 或 `vit_l`，可至 [SAM 官方 Release](https://github.com/facebookresearch/segment-anything#model-checkpoints) 下載對應權重，並在 UI 進階設定中切換 SAM Model Type。

---

### Step 6：啟動

```bash
conda activate locate_sam
cd C:\projects\locate_sam
python app.py
```

看到以下訊息代表啟動成功：

```
==================================================
  🔍 LocateAnything (NVIDIA) + Segment Anything
  開啟瀏覽器: http://localhost:7860
==================================================
```

打開瀏覽器輸入 `http://localhost:7860` 即可使用。首次送出請求時會自動下載並載入 LocateAnything-3B 模型，需要等待較長時間，之後會快取於記憶體中加速後續請求。

---

## 🎯 使用流程（程式碼對應）

整個流程的核心邏輯在 `app.py` 的 `run()` 函式裡：

1. **LocateAnything-3B 定位**：依「任務類型」組成對應的提示語，呼叫模型生成結果
   ```python
   result = la_worker.ground_multi(pil_image, text_prompt, generation_mode=gen_mode)
   # 或 ground_single() / detect()
   ```

2. **解析座標**：模型輸出文字中夾帶 `<box><x1><y1><x2><y2></box>` 標籤，座標為 0~1000 正規化整數，需轉換回實際像素座標
   ```python
   boxes = la_worker.parse_boxes(answer, image_width, image_height)
   ```

3. **把 Box 當作提示交給 SAM**：SAM 接收 Bounding Box 作為 prompt，在框內找出精確輪廓
   ```python
   masks_tensor, _, _ = sam_predictor.predict_torch(boxes=transformed_boxes, ...)
   ```

---

## 🏷️ 任務類型與語意提示格式

UI 上的「任務類型」對應到 `LocateAnythingWorker` 的三個方法：

| 任務類型 | 對應方法 | 說明 |
|---|---|---|
| 多物件定位 | `ground_multi()` | 找出所有符合描述的物件，例如 `people wearing red shirts` |
| 單一物件定位 | `ground_single()` | 只找出一個最符合描述的物件 |
| 物件偵測 | `detect()` | 用逗號分隔多個類別，例如 `cat, dog, person` |

---

## ⚙️ 常用設定（UI 進階設定區）

| 設定 | 說明 |
|------|------|
| LocateAnything 模型 | 預設 `nvidia/LocateAnything-3B`，可改成本機路徑或其他相容模型 |
| SAM Checkpoint | SAM 權重檔路徑，需與下方 Model Type 配對 |
| SAM Model Type | `vit_h`（最準，需配對 `sam_vit_h_4b8939.pth`）/ `vit_l` / `vit_b`（最快） |
| 裝置 | CPU 或 GPU (CUDA) |
| 生成模式 | `hybrid`（平衡，預設推薦）/ `fast`（最快）/ `slow`（最穩，較準確但較慢） |

> ⚠️ **SAM Checkpoint 與 Model Type 必須配對**：用 `vit_h` 權重檔就要選 `vit_h`，混用會出現 `size mismatch` 錯誤。

---

## 🔧 常見問題

**Q: `RuntimeError: CUDA error: no kernel image is available for execution on the device`？**
→ 代表你安裝的 PyTorch 版本不支援目前顯卡的 compute capability（常見於 RTX 50 系列等新顯卡）。請參考 Step 3，安裝 cu128 以上版本的 PyTorch，並用以下指令確認版本與架構：
```python
import torch
print(torch.__version__)
print(torch.cuda.get_device_capability(0))
```

**Q: `AssertionError: Torch not compiled with CUDA enabled`？**
→ 代表目前裝的是 CPU 版 PyTorch（版本號結尾為 `+cpu`）。請依 Step 3 移除後重新安裝對應 CUDA 版本：
```bash
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

**Q: 第一次執行很慢、甚至卡住？**
→ 第一次呼叫時 `transformers` 會自動下載 LocateAnything-3B（約 7.8GB），請確認網路連線正常，下載完成後會快取在本機，之後啟動會快很多。

**Q: 模型載入時出現跟 `trust_remote_code` 相關的錯誤或詢問？**
→ LocateAnything-3B 屬於 `custom_code` 模型，需要執行模型作者提供的自訂程式碼，這已在 `app.py` 中以 `trust_remote_code=True` 處理，正常情況不需額外操作。

**Q: 找不到物件、或定位不準？**
→ 嘗試切換「任務類型」（例如改用單一物件定位），或將生成模式切換為 `slow` 換取更準確的結果；也可以修改提示詞描述，使其更具體。

**Q: `RuntimeError: Expected all tensors to be on the same device`？**
→ 確認 `boxes` tensor 有用 `.to(device)` 移到對應裝置（CPU/GPU）上，並確認 UI 上的「裝置」設定與實際可用的 GPU 一致。

---

## 💻 硬體需求

| 配置 | 備註 |
|------|------|
| CPU | 可執行，但 LocateAnything-3B（3B 參數）+ SAM ViT-H 推論會非常慢，僅建議測試用 |
| GPU（VRAM 8GB+） | 建議使用，需確認 PyTorch 版本支援該顯卡架構（見 Step 3） |
| GPU（VRAM 12GB+，bf16） | 較流暢的使用體驗，LocateAnything-3B 預設以 `bfloat16` 載入 |

> 💡 程式碼中 LocateAnything-3B 預設以 `torch.bfloat16` 精度載入；若顯卡或驅動對 bf16 支援不佳，可考慮修改 `app.py` 中 `LocateAnythingWorker` 的 `dtype` 參數。

---

## 📚 技術來源

- **LocateAnything-3B**: [nvidia/LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B)（NVIDIA，Eagle VLM 系列，採用 Parallel Box Decoding）
- **SAM**: [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything)
- **（舊版）Grounding DINO**: [IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)，程式碼保留於 `old_app.py`