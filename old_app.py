"""
Flask Web UI — Locate Anything + Segment Anything
執行: python app.py
開啟瀏覽器: http://localhost:7860
"""

from flask import Flask, request, jsonify, render_template_string
import numpy as np
import cv2
import torch
import tempfile
import os
import base64
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ── 全域模型快取 ──────────────────────────────
_gdino_model = None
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
<title>Locate + Segment Anything</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', sans-serif; background: #0f172a; color: #e2e8f0; min-height: 100vh; }
  header { text-align: center; padding: 2rem 1rem 1rem; }
  header h1 { font-size: 2rem; font-weight: 800;
    background: linear-gradient(135deg, #06b6d4, #818cf8);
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
  input[type=text]:focus, select:focus { outline: none; border-color: #06b6d4; }
  .row { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }
  .slider-wrap { display: flex; align-items: center; gap: 0.6rem; }
  input[type=range] { flex: 1; accent-color: #06b6d4; }
  .slider-val { min-width: 2.5rem; text-align: right; color: #06b6d4; font-weight: bold; }
  button { width: 100%; margin-top: 1.2rem; padding: 0.75rem;
    background: linear-gradient(135deg, #06b6d4, #3b82f6);
    border: none; border-radius: 8px; color: white; font-size: 1rem;
    font-weight: 700; cursor: pointer; transition: opacity 0.2s; }
  button:hover { opacity: 0.88; }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .drop-zone { border: 2px dashed #334155; border-radius: 10px; padding: 2rem;
    text-align: center; cursor: pointer; transition: border-color 0.2s;
    background: #0f172a; min-height: 180px; display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 0.5rem; }
  .drop-zone.drag { border-color: #06b6d4; background: #0c1f35; }
  .drop-zone img { max-width: 100%; max-height: 220px; border-radius: 8px; object-fit: contain; }
  .drop-zone span { color: #64748b; font-size: 0.9rem; }
  .result-img { width: 100%; border-radius: 10px; object-fit: contain;
    background: #0f172a; min-height: 200px; display: block; }
  .status { margin-top: 1rem; padding: 0.8rem 1rem; background: #0f172a;
    border-radius: 8px; font-size: 0.88rem; line-height: 1.6;
    border: 1px solid #334155; white-space: pre-wrap; min-height: 5rem; color: #94a3b8; }
  .spinner { display: none; margin: 1rem auto; width: 36px; height: 36px;
    border: 4px solid #334155; border-top-color: #06b6d4;
    border-radius: 50%; animation: spin 0.8s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  details { margin-top: 1.5rem; }
  summary { cursor: pointer; color: #64748b; font-size: 0.88rem; padding: 0.4rem 0; }
  .adv { background: #1e293b; border: 1px solid #334155; border-radius: 10px;
    padding: 1rem; margin-top: 0.5rem; }
</style>
</head>
<body>
<header>
  <h1>🔍 Locate Anything + ✂️ Segment Anything</h1>
  <p>輸入語意文字 → Grounding DINO 框出位置 → SAM 描繪精確輪廓</p>
</header>

<div class="container">
  <!-- 左欄：輸入 -->
  <div class="card">
    <label>📷 輸入圖片（點擊或拖曳）</label>
    <div class="drop-zone" id="dropZone">
      <span>📂 點擊選擇或拖曳圖片到此處</span>
      <input type="file" id="fileInput" accept="image/*" style="display:none">
    </div>

    <label>🏷️ 語意提示（多個物件用 <code style="color:#06b6d4"> . </code> 分隔）</label>
    <input type="text" id="textPrompt" placeholder="例如: red apple . person . cat . car" value="">

    <div class="row" style="margin-top:1rem">
      <div>
        <label>Box Threshold <span style="color:#06b6d4">（越低找到越多）</span></label>
        <div class="slider-wrap">
          <input type="range" id="boxThresh" min="0.1" max="0.9" step="0.05" value="0.35"
            oninput="document.getElementById('boxVal').textContent=this.value">
          <span class="slider-val" id="boxVal">0.35</span>
        </div>
      </div>
      <div>
        <label>Text Threshold</label>
        <div class="slider-wrap">
          <input type="range" id="textThresh" min="0.1" max="0.9" step="0.05" value="0.25"
            oninput="document.getElementById('textVal').textContent=this.value">
          <span class="slider-val" id="textVal">0.25</span>
        </div>
      </div>
    </div>

    <button id="runBtn" onclick="runPipeline()">🚀 執行定位與分割</button>

    <details>
      <summary>⚙️ 進階設定（模型路徑與裝置）</summary>
      <div class="adv">
        <div class="row">
          <div>
            <label>Grounding DINO Config</label>
            <input type="text" id="gdino_cfg" value="weights/GroundingDINO_SwinT_OGC.py">
          </div>
          <div>
            <label>Grounding DINO Weights</label>
            <input type="text" id="gdino_wt" value="weights/groundingdino_swint_ogc.pth">
          </div>
        </div>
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
        <div>
          <label>裝置</label>
          <select id="device">
            <option value="CPU" selected>CPU</option>
            <option value="GPU (CUDA)">GPU (CUDA)</option>
          </select>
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

  // 拖曳 & 點擊上傳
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
    statusBox.textContent = '⏳ 處理中，請稍候...';

    try {
      const resp = await fetch('/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image: imageBase64,
          text_prompt: prompt,
          gdino_config: document.getElementById('gdino_cfg').value,
          gdino_weights: document.getElementById('gdino_wt').value,
          sam_checkpoint: document.getElementById('sam_ckpt').value,
          sam_model_type: document.getElementById('sam_type').value,
          box_threshold: parseFloat(document.getElementById('boxThresh').value),
          text_threshold: parseFloat(document.getElementById('textThresh').value),
          device: document.getElementById('device').value,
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

# ── 模型載入 ─────────────────────────────────

def get_models(gdino_config, gdino_weights, sam_checkpoint, sam_model_type, device):
    global _gdino_model, _sam_predictor, _loaded_config
    key = (gdino_config, gdino_weights, sam_checkpoint, sam_model_type, device)
    if key == tuple(_loaded_config.get("key", ())):
        return _gdino_model, _sam_predictor

    from groundingdino.util.inference import load_model
    from segment_anything import sam_model_registry, SamPredictor

    _gdino_model = load_model(gdino_config, gdino_weights, device=device)

    sam = sam_model_registry[sam_model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    _sam_predictor = SamPredictor(sam)

    _loaded_config["key"] = list(key)
    return _gdino_model, _sam_predictor


# ── 結果繪製 ─────────────────────────────────

def draw_result(image_rgb, boxes, masks, phrases, logits):
    result = image_rgb.copy().astype(np.float32)
    for i, (mask, box, phrase, logit) in enumerate(zip(masks, boxes, phrases, logits)):
        rgb = PALETTE[i % len(PALETTE)]
        color_mask = np.zeros_like(result)
        color_mask[mask] = rgb
        result = np.where(mask[:, :, np.newaxis], result * 0.55 + color_mask * 0.45, result)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(result, contours, -1, rgb, 3)
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(result, (x1, y1), (x2, y2), rgb, 2)
        label = f"{phrase} {logit:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(result, (x1, y1 - th - 8), (x1 + tw + 6, y1), rgb, -1)
        cv2.putText(result, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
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
    nparr = np.frombuffer(image_bytes, np.uint8)
    image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    text_prompt    = data["text_prompt"]
    gdino_config   = data["gdino_config"]
    gdino_weights  = data["gdino_weights"]
    sam_checkpoint = data["sam_checkpoint"]
    sam_model_type = data["sam_model_type"]
    box_threshold  = float(data["box_threshold"])
    text_threshold = float(data["text_threshold"])
    device_choice  = data["device"]

    device = "cuda" if (device_choice == "GPU (CUDA)" and torch.cuda.is_available()) else "cpu"

    for path, name in [(gdino_config, "DINO config"), (gdino_weights, "DINO weights"), (sam_checkpoint, "SAM checkpoint")]:
        if not os.path.exists(path):
            return jsonify({"error": f"找不到 {name}: {path}\n請確認 weights/ 目錄內有對應的檔案"})

    try:
        from groundingdino.util.inference import load_image, predict
        from groundingdino.util import box_ops

        gdino_model, sam_predictor = get_models(
            gdino_config, gdino_weights, sam_checkpoint, sam_model_type, device
        )

        # 儲存臨時圖片給 Grounding DINO 讀取
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as f:
            tmp_path = f.name
        cv2.imwrite(tmp_path, image_bgr)

        image_source, img_tensor = load_image(tmp_path)
        h, w, _ = image_source.shape

        boxes, logits, phrases = predict(
            model=gdino_model,
            image=img_tensor,
            caption=text_prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=device,
        )
        os.unlink(tmp_path)

        if len(boxes) == 0:
            return jsonify({"error": f"未找到符合 '{text_prompt}' 的物件，建議降低 Box Threshold 或修改提示詞"})

        boxes_xyxy = box_ops.box_cxcywh_to_xyxy(boxes) * torch.tensor([w, h, w, h])
        boxes_np   = boxes_xyxy.cpu().numpy()
        logits_np  = logits.cpu().numpy()

        # SAM 分割
        sam_predictor.set_image(image_source)
        input_boxes = torch.tensor(boxes_np, dtype=torch.float32)
        transformed_boxes = sam_predictor.transform.apply_boxes_torch(input_boxes, image_source.shape[:2]).to(device)
        masks_tensor, _, _ = sam_predictor.predict_torch(
            point_coords=None, point_labels=None,
            boxes=transformed_boxes, multimask_output=False,
        )
        masks = [masks_tensor[i, 0].cpu().numpy() for i in range(masks_tensor.shape[0])]

        # 繪製結果
        result_img = draw_result(image_source, boxes_np, masks, phrases, logits_np)
        result_bgr = cv2.cvtColor(result_img, cv2.COLOR_RGB2BGR)
        _, buf = cv2.imencode(".jpg", result_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        result_b64 = base64.b64encode(buf).decode()

        status = f"✅ 找到 {len(boxes)} 個物件：\n"
        for phrase, logit in zip(phrases, logits_np):
            status += f"  • {phrase}  (信心值: {logit:.3f})\n"

        return jsonify({"image": result_b64, "status": status})

    except Exception:
        import traceback
        return jsonify({"error": traceback.format_exc()})


# ── 啟動 ─────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("  🔍 Locate + Segment Anything (Flask UI)")
    print("  開啟瀏覽器: http://localhost:7860")
    print("=" * 50)
    app.run(host="0.0.0.0", port=7860, debug=False)