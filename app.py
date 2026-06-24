"""
Flask Web UI — LocateAnything (NVIDIA) + Segment Anything
執行: python app.py
開啟瀏覽器: http://localhost:7860
"""

from flask import Flask, request, jsonify, render_template_string
import numpy as np
import cv2
import torch
import re
import base64
from io import BytesIO
from PIL import Image
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ── 全域模型快取 ──────────────────────────────
_la_worker = None
_sam_predictor = None
_loaded_config = {}

PALETTE = [
    (255, 107, 107), (78, 205, 196), (69, 183, 209), (150, 206, 180),
    (255, 234, 167), (221, 160, 221), (152, 216, 200), (247, 220, 111),
    (187, 143, 206), (240, 178, 122), (130, 224, 170), (133, 193, 233),
]

# ── HTML 模板 ─────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="zh-TW">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LocateAnything + Segment Anything</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #0f172a; color: #e2e8f0; min-height: 100vh; }
  header { text-align: center; padding: 2rem 1rem 1rem; }
  header h1 { font-size: 2rem; font-weight: 800;
    background: linear-gradient(135deg, #76b900, #818cf8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  header p { color: #94a3b8; margin-top: 0.5rem; font-size: 0.9rem; }
  .container { max-width: 1100px; margin: 0 auto; padding: 1.5rem; display: grid;
    grid-template-columns: 1fr 1.3fr; gap: 1.5rem; }
  @media (max-width: 768px) { .container { grid-template-columns: 1fr; } }
  .card { background: #1e293b; border-radius: 12px; padding: 1.5rem; border: 1px solid #334155; }
  label { display: block; font-size: 0.85rem; color: #94a3b8; margin-bottom: 0.4rem; margin-top: 1rem; }
  label:first-child { margin-top: 0; }
  input[type=text], select { width: 100%; padding: 0.6rem 0.8rem; background: #0f172a;
    border: 1px solid #334155; border-radius: 8px; color: #e2e8f0; font-size: 0.95rem; }
  input[type=text]:focus, select:focus { outline: none; border-color: #76b900; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
  button { width: 100%; margin-top: 1.2rem; padding: 0.75rem;
    background: linear-gradient(135deg, #76b900, #3b82f6);
    border: none; border-radius: 8px; color: white; font-size: 1rem;
    font-weight: 700; cursor: pointer; transition: opacity 0.2s; }
  button:hover { opacity: 0.88; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .drop-zone { border: 2px dashed #334155; border-radius: 10px; padding: 2rem;
    text-align: center; cursor: pointer; transition: border-color 0.2s;
    background: #0f172a; min-height: 180px; display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 0.5rem; }
  .drop-zone.drag { border-color: #76b900; background: #0c1f35; }
  .drop-zone img { max-width: 100%; max-height: 220px; border-radius: 8px; object-fit: contain; }
  .drop-zone span { color: #64748b; font-size: 0.9rem; }
  .result-img { width: 100%; border-radius: 10px; object-fit: contain;
    background: #0f172a; min-height: 200px; display: block; }
  .status { margin-top: 1rem; padding: 0.8rem 1rem; background: #0f172a;
    border-radius: 8px; font-size: 0.88rem; line-height: 1.6;
    border: 1px solid #334155; white-space: pre-wrap; min-height: 5rem; color: #94a3b8; }
  .spinner { display: none; margin: 1rem auto; width: 36px; height: 36px;
    border: 4px solid #334155; border-top-color: #76b900;
    border-radius: 50%; animation: spin 0.8s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  details { margin-top: 1.5rem; }
  summary { cursor: pointer; color: #64748b; font-size: 0.88rem; padding: 0.4rem 0; }
  .adv { background: #1e293b; border: 1px solid #334155; border-radius: 10px;
    padding: 1rem; margin-top: 0.5rem; }
  .badge { display: inline-block; background: #76b900; color: #0f172a; font-weight: 700;
    font-size: 0.7rem; padding: 0.15rem 0.5rem; border-radius: 4px; margin-left: 0.4rem; }
</style>
</head>
<body>
<header>
  <h1>🔍 LocateAnything <span class="badge">NVIDIA</span> + ✂️ Segment Anything</h1>
  <p>輸入語意文字 → LocateAnything 框出位置 → SAM 描繪精確輪廓</p>
</header>

<div class="container">
  <!-- 左欄：輸入 -->
  <div class="card">
    <label>📷 輸入圖片（點擊或拖曳）</label>
    <div class="drop-zone" id="dropZone">
      <span>📂 點擊選擇或拖曳圖片到此處</span>
      <input type="file" id="fileInput" accept="image/*" style="display:none">
    </div>

    <label>🏷️ 語意提示</label>
    <input type="text" id="textPrompt" placeholder="例如: people wearing red shirts" value="">

    <label>任務類型</label>
    <select id="taskType">
      <option value="ground_multi" selected>多物件定位（找出所有符合描述的物件）</option>
      <option value="ground_single">單一物件定位（找出一個最符合的物件）</option>
      <option value="detect">物件偵測（用逗號分隔多個類別）</option>
    </select>

    <button id="runBtn" onclick="runPipeline()">🚀 執行定位與分割</button>

    <details>
      <summary>⚙️ 進階設定（模型路徑與裝置）</summary>
      <div class="adv">
        <label>LocateAnything 模型</label>
        <input type="text" id="la_model" value="nvidia/LocateAnything-3B">

        <div class="row">
          <div>
            <label>SAM Checkpoint</label>
            <input type="text" id="sam_ckpt" value="weights/sam_vit_h_4b8939.pth">
          </div>
          <div>
            <label>SAM Model Type</label>
            <select id="sam_type">
              <option value="vit_h" selected>vit_h（最準）</option>
              <option value="vit_l">vit_l</option>
              <option value="vit_b">vit_b（最快）</option>
            </select>
          </div>
        </div>
        <div class="row">
          <div>
            <label>裝置</label>
            <select id="device">
              <option value="CPU">CPU</option>
              <option value="GPU (CUDA)" selected>GPU (CUDA)</option>
            </select>
          </div>
          <div>
            <label>生成模式</label>
            <select id="gen_mode">
              <option value="hybrid" selected>hybrid（平衡，推薦）</option>
              <option value="fast">fast（最快）</option>
              <option value="slow">slow（最穩）</option>
            </select>
          </div>
        </div>
      </div>
    </details>
  </div>

  <!-- 右欄：結果 -->
  <div class="card">
    <label>🎯 結果</label>
    <div class="spinner" id="spinner"></div>
    <img id="resultImg" class="result-img" src="" alt="" style="display:none">
    <div class="status" id="statusBox">等待執行...</div>
  </div>
</div>

<script>
  let imageBase64 = null;

  const dropZone = document.getElementById('dropZone');
  const fileInput = document.getElementById('fileInput');

  dropZone.addEventListener('click', () => fileInput.click());
  dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag'); });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag'));
  dropZone.addEventListener('drop', e => {
    e.preventDefault(); dropZone.classList.remove('drag');
    handleFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener('change', e => handleFile(e.target.files[0]));

  function handleFile(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = e => {
      imageBase64 = e.target.result;
      dropZone.innerHTML = `<img src="${imageBase64}" alt="preview">`;
    };
    reader.readAsDataURL(file);
  }

  async function runPipeline() {
    if (!imageBase64) { alert('請先上傳圖片！'); return; }
    const prompt = document.getElementById('textPrompt').value.trim();
    if (!prompt) { alert('請輸入語意提示！'); return; }

    const btn = document.getElementById('runBtn');
    const spinner = document.getElementById('spinner');
    const resultImg = document.getElementById('resultImg');
    const statusBox = document.getElementById('statusBox');

    btn.disabled = true;
    spinner.style.display = 'block';
    resultImg.style.display = 'none';
    statusBox.textContent = '⏳ 處理中，請稍候（首次載入模型需要較久時間）...';

    try {
      const resp = await fetch('/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image: imageBase64,
          text_prompt: prompt,
          task_type: document.getElementById('taskType').value,
          la_model: document.getElementById('la_model').value,
          sam_checkpoint: document.getElementById('sam_ckpt').value,
          sam_model_type: document.getElementById('sam_type').value,
          device: document.getElementById('device').value,
          gen_mode: document.getElementById('gen_mode').value,
        })
      });
      const data = await resp.json();

      if (data.error) {
        statusBox.textContent = '❌ ' + data.error;
      } else {
        resultImg.src = 'data:image/jpeg;base64,' + data.image;
        resultImg.style.display = 'block';
        statusBox.textContent = data.status;
      }
    } catch (err) {
      statusBox.textContent = '❌ 網路錯誤: ' + err;
    } finally {
      btn.disabled = false;
      spinner.style.display = 'none';
    }
  }
</script>
</body>
</html>
"""

# ── LocateAnything Worker ────────────────────

class LocateAnythingWorker:
    """載入並執行 NVIDIA LocateAnything 模型"""

    def __init__(self, model_path: str, device: str = "cuda", dtype=torch.bfloat16):
        from transformers import AutoModel, AutoTokenizer, AutoProcessor

        self.device = device
        self.dtype = dtype

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(device).eval()

    @torch.no_grad()
    def predict(self, image, question, generation_mode="hybrid",
                max_new_tokens=2048, temperature=0.7):
        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ]}
        ]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=images, videos=videos, return_tensors="pt"
        ).to(self.device)

        pixel_values = inputs["pixel_values"].to(self.dtype)
        input_ids = inputs["input_ids"]
        image_grid_hws = inputs.get("image_grid_hws", None)

        response = self.model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=inputs["attention_mask"],
            image_grid_hws=image_grid_hws,
            tokenizer=self.tokenizer,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            generation_mode=generation_mode,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            verbose=False,
        )

        answer = response[0] if isinstance(response, tuple) else response
        return {"answer": answer}

    def ground_single(self, image, phrase, **kwargs):
        prompt = f"Locate a single instance that matches the following description: {phrase}."
        return self.predict(image, prompt, **kwargs)

    def ground_multi(self, image, phrase, **kwargs):
        prompt = f"Locate all the instances that match the following description: {phrase}."
        return self.predict(image, prompt, **kwargs)

    def detect(self, image, categories, **kwargs):
        cats = "</c>".join(categories)
        prompt = f"Locate all the instances that matches the following description: {cats}."
        return self.predict(image, prompt, **kwargs)

    @staticmethod
    def parse_boxes(answer: str, image_width: int, image_height: int):
        """模型輸出座標為 [0,1000] 正規化整數，轉換成像素座標"""
        boxes = []
        for m in re.finditer(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>", answer):
            x1, y1, x2, y2 = [int(g) for g in m.groups()]
            boxes.append([
                x1 / 1000 * image_width,
                y1 / 1000 * image_height,
                x2 / 1000 * image_width,
                y2 / 1000 * image_height,
            ])
        return boxes


def get_la_worker(model_path, device):
    global _la_worker, _loaded_config
    key = ("la", model_path, device)
    if _loaded_config.get("la_key") == key:
        return _la_worker
    _la_worker = LocateAnythingWorker(model_path, device=device)
    _loaded_config["la_key"] = key
    return _la_worker


def get_sam_predictor(sam_checkpoint, sam_model_type, device):
    global _sam_predictor, _loaded_config
    key = ("sam", sam_checkpoint, sam_model_type, device)
    if _loaded_config.get("sam_key") == key:
        return _sam_predictor

    from segment_anything import sam_model_registry, SamPredictor
    sam = sam_model_registry[sam_model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    _sam_predictor = SamPredictor(sam)
    _loaded_config["sam_key"] = key
    return _sam_predictor


# ── 結果繪製 ─────────────────────────────────

def draw_result(image_rgb, boxes, masks, label):
    result = image_rgb.copy().astype(np.float32)
    for i, (mask, box) in enumerate(zip(masks, boxes)):
        rgb = PALETTE[i % len(PALETTE)]
        color_mask = np.zeros_like(result)
        color_mask[mask] = rgb
        result = np.where(mask[:, :, np.newaxis], result * 0.55 + color_mask * 0.45, result)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, rgb, 3)
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(result, (x1, y1), (x2, y2), rgb, 2)
        text = f"{label} #{i+1}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(result, (x1, y1 - th - 8), (x1 + tw + 6, y1), rgb, -1)
        cv2.putText(result, text, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return result.clip(0, 255).astype(np.uint8)


# ── Flask 路由 ───────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/run", methods=["POST"])
def run():
    data = request.json

    image_b64 = data["image"].split(",")[-1]
    image_bytes = base64.b64decode(image_b64)
    pil_image = Image.open(BytesIO(image_bytes)).convert("RGB")
    image_rgb = np.array(pil_image)
    w, h = pil_image.size

    text_prompt    = data["text_prompt"]
    task_type      = data.get("task_type", "ground_multi")
    la_model       = data["la_model"]
    sam_checkpoint = data["sam_checkpoint"]
    sam_model_type = data["sam_model_type"]
    device_choice  = data["device"]
    gen_mode       = data.get("gen_mode", "hybrid")

    device = "cuda" if (device_choice == "GPU (CUDA)" and torch.cuda.is_available()) else "cpu"

    import os
    if not os.path.exists(sam_checkpoint):
        return jsonify({"error": f"找不到 SAM checkpoint: {sam_checkpoint}\n請確認 weights/ 目錄內有對應的檔案"})

    try:
        # ── Step 1: LocateAnything 定位 ──────────
        la_worker = get_la_worker(la_model, device)

        if task_type == "detect":
            categories = [c.strip() for c in text_prompt.split(",")]
            result = la_worker.detect(pil_image, categories, generation_mode=gen_mode)
        elif task_type == "ground_single":
            result = la_worker.ground_single(pil_image, text_prompt, generation_mode=gen_mode)
        else:
            result = la_worker.ground_multi(pil_image, text_prompt, generation_mode=gen_mode)

        answer = result["answer"]
        boxes = la_worker.parse_boxes(answer, w, h)

        if len(boxes) == 0:
            return jsonify({"error": f"未找到符合 '{text_prompt}' 的物件\n模型原始輸出: {answer}"})

        boxes_np = np.array(boxes, dtype=np.float32)

        # ── Step 2: SAM 分割（把 boxes 當作 prompt）──
        sam_predictor = get_sam_predictor(sam_checkpoint, sam_model_type, device)
        sam_predictor.set_image(image_rgb)

        input_boxes = torch.tensor(boxes_np, dtype=torch.float32).to(device)
        transformed_boxes = sam_predictor.transform.apply_boxes_torch(
            input_boxes, image_rgb.shape[:2]
        ).to(device)

        masks_tensor, _, _ = sam_predictor.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed_boxes,
            multimask_output=False,
        )
        masks = [masks_tensor[i, 0].cpu().numpy() for i in range(masks_tensor.shape[0])]

        # ── Step 3: 繪製結果 ──────────────────────
        result_img = draw_result(image_rgb, boxes_np, masks, text_prompt[:20])
        result_bgr = cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode(".jpg", result_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        result_b64 = base64.b64encode(buf).decode()

        status = f"✅ 找到 {len(boxes)} 個物件\n模型原始輸出:\n{answer}"

        return jsonify({"image": result_b64, "status": status})

    except Exception:
        import traceback
        return jsonify({"error": traceback.format_exc()})


# ── 啟動 ─────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  🔍 LocateAnything (NVIDIA) + Segment Anything")
    print("  開啟瀏覽器: http://localhost:7860")
    print("=" * 50)
    app.run(host="0.0.0.0", port=7860, debug=False)