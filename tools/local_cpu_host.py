"""Host Qwen3-VL trên CPU (máy không có GPU) với ĐÚNG API của notebook Colab
(src/Colab_Host_Qwen3_VL_4B_T4.ipynb, Bước 5): /v1/chat/completions + lab25_metrics.

Dùng khi không có Colab T4. Khác biệt so với notebook (ghi rõ trong report):
  * chạy CPU, dtype bfloat16, không quantize 4-bit (bitsandbytes cần CUDA);
  * mặc định model Qwen/Qwen3-VL-2B-Instruct vì máy chỉ có ~8 GB RAM (4B bf16 cần ~9 GB);
  * peak_memory_mb = RSS đỉnh của tiến trình (RAM CPU), KHÔNG phải VRAM GPU.

    set HF_HOME=.hf_cache
    python tools/local_cpu_host.py --model Qwen/Qwen3-VL-2B-Instruct --port 8000
    # terminal khác:
    set VLM_BASE_URL=http://127.0.0.1:8000/v1 & set VLM_API_KEY=local & set LAB25_MODEL=Qwen/Qwen3-VL-2B-Instruct
    python src/run_lab.py ping
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import psutil
import torch
import uvicorn
from fastapi import FastAPI, Header, HTTPException
from PIL import Image
from pydantic import BaseModel
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor

DEFAULT_MIN_PIXELS = 200704  # giống notebook
DEFAULT_MAX_PIXELS = 401408

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=os.environ.get("LAB25_MODEL", "Qwen/Qwen3-VL-2B-Instruct"))
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--api-key", default=os.environ.get("VLM_API_KEY", "local"))
ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4)))
args = ap.parse_args()

torch.set_num_threads(args.threads)
# oneDNN bf16 báo 'could not execute a primitive' trên trọng số mmap -> dùng kernel ATen thuần
torch.backends.mkldnn.enabled = False
MODEL_ID = args.model
print("Loading", MODEL_ID, "on CPU (bfloat16)...", flush=True)
processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS)


def load_shared_mmap(model_id):
    """Nạp trọng số bằng mmap CHIA SẺ (file-backed) thay vì copy vào RAM riêng.

    Máy 8 GB RAM đang chạy nhiều việc khác không đủ commit cho 4.3 GB trọng số (Windows os error 1455).
    Vùng dữ liệu của file .safetensors đã là byte thô nên có thể map thẳng thành tensor bf16 (chỉ đọc).
    """
    import json as _json
    import struct

    from huggingface_hub import snapshot_download
    from transformers import AutoConfig

    snap = Path(snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"]))
    config = AutoConfig.from_pretrained(snap)
    with torch.device("meta"):
        m = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
    sd = {}
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    for f in sorted(snap.glob("*.safetensors")):
        real = f.resolve()
        size = real.stat().st_size
        with open(real, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = _json.loads(fh.read(n))
        base = 8 + n
        storage = torch.UntypedStorage.from_file(str(real), shared=True, nbytes=size)
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dt = dtypes[meta["dtype"]]
            s0, s1 = meta["data_offsets"]
            t = torch.empty(0, dtype=dt)
            t.set_(storage, (base + s0) // t.element_size(), torch.Size(meta["shape"]))
            sd[name] = t
    m.load_state_dict(sd, strict=False, assign=True)
    m.tie_weights()  # lm_head.weight dùng chung embed_tokens (tie_word_embeddings=True)
    still = [n for n, p_ in m.named_parameters() if p_.is_meta]
    if still:
        raise RuntimeError(f"còn {len(still)} tham số chưa nạp, ví dụ {still[:5]}")
    # buffer không lưu trong checkpoint (rotary inv_freq) đang ở meta -> dựng lại 2 module rotary trên CPU
    for mod_name, mod in list(m.named_modules()):
        if any(b.is_meta for b in mod.buffers(recurse=False)):
            sub = config.vision_config if "visual" in mod_name else config.text_config
            parent_name, attr = mod_name.rsplit(".", 1)
            setattr(m.get_submodule(parent_name), attr, type(mod)(sub))
    left = [n for n, b in m.named_buffers() if b.is_meta]
    if left:
        raise RuntimeError(f"buffer còn ở meta: {left[:5]}")
    return m


if os.environ.get("LAB25_SHARED_MMAP", "1") == "1":
    model = load_shared_mmap(MODEL_ID)
else:
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True)
model.eval()
PROC = psutil.Process()
print("Loaded. RSS =", round(PROC.memory_info().rss / 2**20), "MB", flush=True)

app = FastAPI(title="Lab 25 local CPU Qwen3-VL server")
lock = threading.Lock()


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = MODEL_ID
    messages: List[Dict[str, Any]]
    temperature: Optional[float] = 0.0
    max_tokens: Optional[int] = 512
    max_pixels: Optional[int] = None
    min_pixels: Optional[int] = None


def decode_image(url: str) -> Image.Image:
    if not url.startswith("data:image"):
        raise HTTPException(400, "local server chỉ nhận ảnh base64 data URL")
    _, b64 = url.split(",", 1)
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def to_qwen(messages, min_px, max_px):
    out = []
    for m in messages:
        c = m.get("content", "")
        if isinstance(c, str):
            out.append({"role": m.get("role", "user"), "content": [{"type": "text", "text": c}]})
            continue
        parts = []
        for p in c:
            if p.get("type") == "text":
                parts.append({"type": "text", "text": p.get("text", "")})
            elif p.get("type") == "image_url":
                url = p["image_url"]["url"] if isinstance(p["image_url"], dict) else p["image_url"]
                parts.append({"type": "image", "image": decode_image(url), "min_pixels": min_px, "max_pixels": max_px})
        out.append({"role": m.get("role", "user"), "content": parts})
    return out


class PeakRSS:
    """Lấy mẫu RSS mỗi 50 ms trong lúc generate (Windows không có ru_maxrss)."""

    def __init__(self):
        self.peak = PROC.memory_info().rss
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, PROC.memory_info().rss)
            time.sleep(0.05)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID, "device": "cpu"}


@app.post("/v1/chat/completions")
def chat(req: ChatCompletionRequest, authorization: Optional[str] = Header(None)):
    if authorization != f"Bearer {args.api_key}":
        raise HTTPException(401, "Invalid API key")
    min_px = req.min_pixels or DEFAULT_MIN_PIXELS
    max_px = req.max_pixels or DEFAULT_MAX_PIXELS
    min_px = min(min_px, max_px)
    msgs = to_qwen(req.messages, min_px, max_px)
    with lock, PeakRSS() as mon:
        t0 = time.perf_counter()
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(msgs, image_patch_size=16)
        inputs = processor(text=[text], images=images, videos=videos, padding=True, return_tensors="pt",
                           do_resize=False)
        visual_tokens, wh = 0, None
        if inputs.get("image_grid_thw") is not None:
            for t, h, w in inputs["image_grid_thw"].tolist():
                visual_tokens += int(t * (h // 2) * (w // 2))
                wh = [int(w * 16), int(h * 16)]
        do_sample = bool(req.temperature and req.temperature > 0)
        kw = {"max_new_tokens": req.max_tokens or 512, "do_sample": do_sample}
        if do_sample:
            kw["temperature"] = req.temperature
        with torch.inference_mode():
            gen = model.generate(**inputs, **kw)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, gen)]
        out = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        latency = round((time.perf_counter() - t0) * 1000, 1)
        pt, ct = int(inputs.input_ids.shape[1]), int(len(trimmed[0]))
    print(f"  {latency/1000:.1f}s vtok={visual_tokens} -> {out[:120]!r}", flush=True)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
        "model": MODEL_ID,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": out}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        "lab25_metrics": {"max_pixels": max_px, "processed_image_wh": wh, "visual_tokens": visual_tokens,
                          "latency_ms": latency, "peak_memory_mb": round(mon.peak / 2**20, 1),
                          "device": "cpu", "peak_memory_kind": "process_rss"},
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
