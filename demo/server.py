"""
Demo 網頁介面的 server（只用 Python 標準函式庫，樹莓派上不用另外裝套件）。

  python3 -m demo.server --fake                    # 假資料模式：Mac 上開發、測試介面（在專案根目錄；
                                                   #   或 python3 demo/server.py --fake，從哪裡執行都可以）
  python3 -m demo.server --fake --speed 4          # 假資料快轉 4 倍
  python3 -m demo.server --status output/demo/status.json --cgroup /sys/fs/cgroup/<學習程式的 cgroup>
                                                   # 真的 demo：讀學習程式寫的狀態，記憶體直接讀 cgroup
然後用瀏覽器開 http://localhost:8050（樹莓派接螢幕時用 Chromium 全螢幕：chromium-browser --kiosk ...）。
要從筆電連到樹莓派：加 --host 0.0.0.0，筆電開 http://<pi 的 IP>:8050（只在信任的網路這樣做）。

路由：
  /                 網頁（demo/static/）
  /api/status       目前狀態（JSON；格式見 demo/status.py），再加上 cgroup 記憶體和樹莓派的溫度、頻率
  /api/objects      50 個物件的名稱、類別和縮圖路徑
  /frame/<路徑>     CORe50 影像（相對 core50_128x128/）；沒有資料時 404，網頁改畫色塊

記憶體來源（畫面會標示）：--cgroup 指定時讀 memory.current / memory.peak / memory.max（和報告的 1 GiB
限制是同一個數字）；否則用學習程式自己回報的值；假資料模式是模擬值。
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

if __package__ in (None, ""):  # 也可以直接 python3 demo/server.py 執行
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from demo.status import CATEGORIES_EN, CATEGORIES_ZH, StatusWriter, object_name, read_status

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
MIB = 1024 * 1024


def read_int(path):
    try:
        with open(path) as f:
            v = f.read().strip()
        return None if v == "max" else int(v)
    except (OSError, ValueError):
        return None


class SystemProbe:
    """樹莓派的溫度、CPU 頻率、降頻狀態；讀不到的欄位就不放（Mac 上全部讀不到）"""

    def __init__(self):
        self._throttled, self._t = None, 0.0

    def read(self) -> dict:
        out = {}
        t = read_int("/sys/class/thermal/thermal_zone0/temp")
        if t is not None:
            out["temp_c"] = round(t / 1000, 1)
        f = read_int("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
        if f is not None:
            out["freq_mhz"] = round(f / 1000)
        if time.time() - self._t > 5:  # vcgencmd 比較慢，5 秒問一次
            self._t = time.time()
            try:
                r = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2)
                self._throttled = r.stdout.strip().split("=")[-1] or None
            except (OSError, subprocess.SubprocessError):
                self._throttled = None
        if self._throttled:
            out["throttled"] = self._throttled
        return out


def cgroup_memory(d: str) -> dict:
    cur, peak, lim = (read_int(os.path.join(d, n)) for n in ("memory.current", "memory.peak", "memory.max"))
    if cur is None:
        return {}
    out = {"current_mib": round(cur / MIB, 1), "source": "cgroup"}
    if peak is not None:
        out["peak_mib"] = round(peak / MIB, 1)
    if lim is not None:
        out["limit_mib"] = round(lim / MIB, 1)
    return out


def objects_info(img_root: str) -> list:
    out = []
    for lab in range(50):
        d = os.path.join(img_root, "s1", f"o{lab + 1}")
        frames = sorted(f for f in os.listdir(d) if f.endswith(".png")) if os.path.isdir(d) else []
        thumb = f"s1/o{lab + 1}/{frames[min(100, len(frames) - 1)]}" if frames else None  # 第 100 張：物件通常已經完整入鏡
        out.append({"label": lab, "name": object_name(lab), "object": f"o{lab + 1}", "category": lab // 5,
                    "category_zh": CATEGORIES_ZH[lab // 5], "category_en": CATEGORIES_EN[lab // 5], "thumb": thumb})
    return out


def make_handler(cfg):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # 不要每 250 ms 印一行
            if cfg.verbose:
                super().log_message(fmt, *args)

        def send(self, code, body: bytes, ctype: str, cache=False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, obj):
            self.send(200, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def send_file(self, base, rel, cache=False):
            full = os.path.realpath(os.path.join(base, rel))
            if not full.startswith(os.path.realpath(base) + os.sep) or not os.path.isfile(full):
                return self.send(404, b"not found", "text/plain")
            ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            with open(full, "rb") as f:
                self.send(200, f.read(), ctype, cache)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == "/":
                return self.send_file(STATIC, "index.html")
            if path.startswith("/static/"):
                return self.send_file(STATIC, path[len("/static/"):])
            if path.startswith("/frame/"):
                return self.send_file(cfg.img_root, path[len("/frame/"):], cache=True)
            if path == "/api/objects":
                return self.send_json({"objects": cfg.objects, "images": cfg.has_images})
            if path == "/api/status":
                st = cfg.writer.snapshot() if cfg.writer else read_status(cfg.status)
                st["fake"] = cfg.writer is not None
                st["server_t"] = time.time()
                if cfg.cgroup:
                    mem = cgroup_memory(cfg.cgroup)
                    if mem:
                        st["memory"] = {**st.get("memory", {}), **mem}
                    else:
                        st.setdefault("memory", {})["error"] = f"讀不到 {cfg.cgroup}/memory.current"
                if not cfg.writer:
                    sysinfo = cfg.probe.read()
                    if sysinfo:
                        st["system"] = {**st.get("system", {}), **sysinfo}
                return self.send_json(st)
            self.send(404, b"not found", "text/plain")

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Demo 網頁介面")
    ap.add_argument("--fake", action="store_true", help="假資料模式（不需要模型和樹莓派）")
    ap.add_argument("--speed", type=float, default=1.0, help="假資料的播放速度（1 = 照 nas-p12 的估計時間）")
    ap.add_argument("--status", default=os.path.join(ROOT, "output", "demo", "status.json"),
                    help="學習程式寫的狀態檔（真的 demo）")
    ap.add_argument("--cgroup", help="學習程式的 cgroup 目錄（例如 /sys/fs/cgroup/user.slice/.../demo.scope）")
    ap.add_argument("--img-root", default=os.path.join(ROOT, "data", "core50", "core50_128x128"))
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = 讓同一個網路的其他電腦連進來")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--verbose", action="store_true")
    cfg = ap.parse_args()

    cfg.has_images = os.path.isdir(os.path.join(cfg.img_root, "s1"))
    cfg.objects = objects_info(cfg.img_root)
    cfg.probe = SystemProbe()
    cfg.writer = None
    if cfg.fake:
        from demo import fake

        cfg.writer = StatusWriter(None)
        fake.start(cfg.writer, cfg.speed)
    srv = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(cfg))
    src = f"假資料（×{cfg.speed:g}）" if cfg.fake else f"狀態檔 {cfg.status}"
    print(f"demo 介面：http://{'localhost' if cfg.host in ('127.0.0.1', '0.0.0.0') else cfg.host}:{cfg.port}"
          f"　資料：{src}　影像：{'有' if cfg.has_images else '沒有（顯示色塊）'}"
          + (f"　記憶體：cgroup {cfg.cgroup}" if cfg.cgroup else ""), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
