"""Seedream 生图网页：静态页 + 后端代理，API Key 只在服务端。"""
import os
import base64
import re
import time
import threading
import requests
from flask import Flask, request, jsonify, send_from_directory

BASE_URL = os.getenv("KEDANG_BASE_URL", "https://ai.kedang.net").rstrip("/")
API_KEY = os.getenv("KEDANG_API_KEY")
DEFAULT_MODEL = os.getenv("KEDANG_MODEL", "Doubao-Seedream-5.5")
TIMEOUT = int(os.getenv("KEDANG_TIMEOUT", "180"))
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "8"))
DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "60"))
# 访问口令：在 Render 环境变量设置 ACCESS_CODE 后，网页和接口都必须带对口令
ACCESS_CODE = os.getenv("ACCESS_CODE", "")

SIZE_RE = re.compile(r"^\d{3,4}x\d{3,4}$")
ALLOWED_CT = ("image/png", "image/jpeg", "image/webp")

app = Flask(__name__, static_folder="static")

_lock = threading.Lock()
_window: list[float] = []


def _rate_ok() -> bool:
    now = time.time()
    with _lock:
        while _window and now - _window[0] > 60:
            _window.pop(0)
        if len(_window) >= RATE_LIMIT_PER_MIN:
            return False
        _window.append(now)
    return True


def _explain_error(resp: requests.Response) -> str:
    code, msg = "", resp.text[:500]
    try:
        err = resp.json().get("error") or {}
        code = err.get("code") or ""
        msg = err.get("message") or msg
    except Exception:
        pass
    text = msg.lower()
    if resp.status_code == 401:
        return "服务端 API Key 无效或未配置（401）。"
    if resp.status_code == 403:
        return "Key 没有该模型/分组的权限（403）。"
    if resp.status_code == 429:
        return "上游限流（429），请稍等再试。"
    if resp.status_code >= 500:
        return f"上游服务异常（{resp.status_code}）：{msg}"
    if any(w in text for w in ("insufficient", "余额", "quota", "balance")):
        return f"余额不足：{msg}"
    return f"API 错误 {resp.status_code}（{code or '无码'}）：{msg}"


def _fetch_images(data: list) -> list[str]:
    """下载图片转 base64 data URL，返回给前端预览。失败则保留原 url。"""
    out = []
    for item in data[:4]:
        if item.get("b64_json"):
            out.append("data:image/png;base64," + item["b64_json"])
            continue
        url = item.get("url")
        if not url:
            continue
        if not url.startswith("https://"):
            out.append(url)
            continue
        try:
            r = requests.get(url, timeout=TIMEOUT)
            r.raise_for_status()
            ct = r.headers.get("Content-Type", "").split(";")[0].lower()
            if ct not in ALLOWED_CT:
                ct = "image/png"
            out.append(f"data:{ct};base64," + base64.b64encode(r.content).decode())
        except requests.RequestException:
            out.append(url)  # 下载失败时退回临时链接，前端会提示可能打不开
    return out


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.post("/api/images")
def api_images():
    # 只收同源 JSON 请求，降低跨站滥用面
    if not (request.content_type or "").startswith("application/json"):
        return jsonify({"error": "请求格式不对。"}), 415
    if not _auth_ok(request):
        return jsonify({"error": "访问口令不对或未填写。"}), 401
    if not API_KEY:
        return jsonify({"error": "服务端未配置 KEDANG_API_KEY，请在部署平台 Secrets 里设置。"}), 500
    body = request.get_json(silent=True) or {}
    prompt = (body.get("prompt") or "").strip()
    size = body.get("size") or "1024x1024"
    model = body.get("model") or DEFAULT_MODEL
    n = max(1, min(int(body.get("n") or 1), 4))
    mode = body.get("mode") or "generate"

    if not prompt:
        return jsonify({"error": "提示词不能为空。"}), 400
    if len(prompt) > 12000:
        return jsonify({"error": "提示词过长（上限 12000 字）。"}), 400
    if not SIZE_RE.match(size):
        return jsonify({"error": f"尺寸格式不对：{size}"}), 400
    if not _rate_ok():
        return jsonify({"error": f"太快啦，本站限每分钟 {RATE_LIMIT_PER_MIN} 次，请稍等。"}), 429
    if not _daily_ok():
        return jsonify({"error": f"今天的 {DAILY_LIMIT} 次额度用完了，明天再来吧。"}), 429

    if mode == "edit":
        img_b64 = body.get("image_b64") or ""
        # 允许前端传 data URL，剥掉前缀
        if img_b64.startswith("data:"):
            img_b64 = img_b64.split(",", 1)[-1]
        if not img_b64:
            return jsonify({"error": "改图需要先上传参考图。"}), 400
        try:
            ref = base64.b64decode(img_b64, validate=True)
        except Exception:
            return jsonify({"error": "参考图数据无效。"}), 400
        if len(ref) > 10 * 1024 * 1024:
            return jsonify({"error": "参考图超过 10MB，请换小一点的图。"}), 400
        real_ct = _sniff_image(ref)
        if not real_ct:
            return jsonify({"error": "参考图只支持 PNG/JPG/WebP 格式。"}), 400
        try:
            resp = requests.post(
                f"{BASE_URL}/v1/images/edits",
                headers={"Authorization": f"Bearer {API_KEY}"},
                files={"image": ("reference.png", ref, real_ct)},
                data={"model": model, "prompt": prompt, "n": "1",
                      "size": size, "response_format": "url"},
                timeout=TIMEOUT,
            )
        except requests.Timeout:
            return jsonify({"error": f"请求超时（>{TIMEOUT}秒），请重试。"}), 504
    else:
        try:
            resp = requests.post(
                f"{BASE_URL}/v1/images/generations",
                headers={"Authorization": f"Bearer {API_KEY}",
                         "Content-Type": "application/json"},
                json={"model": model, "prompt": prompt, "n": n, "size": size,
                      "response_format": "url", "stream": False},
                timeout=TIMEOUT,
            )
        except requests.Timeout:
            return jsonify({"error": f"请求超时（>{TIMEOUT}秒），生图可能已计费，请重试或换小尺寸。"}), 504
        except requests.RequestException as exc:
            return jsonify({"error": f"请求失败：{type(exc).__name__}"}), 502

    if not resp.ok:
        return jsonify({"error": _explain_error(resp)}), 502
    try:
        data = resp.json().get("data") or []
    except Exception:
        return jsonify({"error": f"响应不是 JSON：{resp.text[:300]}"}), 502
    if not data:
        return jsonify({"error": "API 没有返回图片数据。"}), 502
    return jsonify({"images": _fetch_images(data)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
