"""
Demo 的狀態格式：學習程式（真的或假的）寫狀態，網頁 server 讀取後給瀏覽器。

學習程式只要：
    from demo.status import StatusWriter
    st = StatusWriter("output/demo/status.json")
    st.update(mode="learning", learn={"object": 22, "elapsed_s": 12.3, ...})

每次 update 會合併欄位、原子寫入（先寫暫存檔再 rename），網頁不會讀到寫一半的檔案。
path=None 時只存在記憶體（假資料模式用，server 直接讀 snapshot()）。

欄位（都可以省略，網頁會顯示「—」）：
  mode      "recognize" | "new_object" | "learning" | "evaluating" | "idle"
  stage     demo 的步驟 1–4（1 辨識、2 新物件、3 在 Pi 上學、4 再辨識）
  frame     目前影格 {"path": "s3/o23/C_03_23_001.png"（相對 core50_128x128/）, "label": 22,
                      "pred": 22, "conf": 0.92}；pred / conf 在新物件階段可以是 null
  known     已經學會的物件標籤 [0, 5, ...]（0–49 = o1–o50）
  new       正在學的新物件標籤，或 null
  learn     本次學習 {"object": 22, "phase": "frozen" | "train" | "done", "elapsed_s": 31.2,
                      "limit_s": 60, "frozen_done": 60, "frozen_total": 60, "step": 7, "steps": 12}
  acc       準確率（0–1）{"old_before", "old_after", "new_before", "new_after"}；每次學完更新
  history   學過的物件 [{"object": 22, "learn_s": 43.0, "peak_mib": 781}, ...]
  memory    {"current_mib", "peak_mib", "limit_mib", "source"}；server 有 --cgroup 時會用 cgroup 的值覆蓋
  system    {"temp_c", "freq_mhz", "throttled"}；server 在樹莓派上會自己讀
  message   一行說明文字（例如「新物件：罐子 3」）
"""

from __future__ import annotations

import copy
import json
import os
import threading
import time
from typing import Optional

CATEGORIES_ZH = ("插頭轉接器", "手機", "剪刀", "燈泡", "罐子", "眼鏡", "球", "麥克筆", "杯子", "遙控器")
CATEGORIES_EN = ("plug adapter", "mobile phone", "scissors", "light bulb", "can",
                 "glasses", "ball", "marker", "cup", "remote control")


def object_name(label: int) -> str:
    """0–49 → 「罐子 3」（類別 + 類別裡第幾個）"""
    return f"{CATEGORIES_ZH[label // 5]} {label % 5 + 1}"


class StatusWriter:
    def __init__(self, path: Optional[str] = None):
        self.path = path
        self._lock = threading.Lock()
        self._state = {"t": time.time(), "mode": "idle"}
        if path:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def update(self, **fields):
        with self._lock:
            for k, v in fields.items():
                if isinstance(v, dict) and isinstance(self._state.get(k), dict):
                    self._state[k] = {**self._state[k], **v}
                else:
                    self._state[k] = v
            self._state["t"] = time.time()
            snap = json.dumps(self._state, ensure_ascii=False)
        if self.path:
            tmp = f"{self.path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(snap)
            os.replace(tmp, self.path)

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._state)


def read_status(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}
