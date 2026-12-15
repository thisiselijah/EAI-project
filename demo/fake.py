"""
假資料模式：模擬 demo 的完整流程，寫出和真的學習程式一樣格式的狀態（demo/status.py），
用來在 Mac 上開發、測試網頁，不需要樹莓派和模型。

流程（一直循環，學滿 50 個物件後重來）：
  1 辨識：輪流顯示已學會物件的測試影格（session 3 / 7 / 10），大多數預測正確
  2 新物件：依 NICv2-391 run 0 的順序，下一個沒看過的物件的一段連拍（20 fps，保留 60 張）
  3 在 Pi 上學：凍結段推論 60 張 → 12 個訓練步；計時和記憶體照 nas-p12 的估計（約 43 s、峰值約 780 MiB）
  4 評估、再辨識：新舊物件的準確率更新，之後的辨識也會出現新物件

影格路徑來自 splits/core50/（在 repo 裡）；有 CORe50 影像（data/core50/core50_128x128）時網頁會顯示真的影像，
沒有時顯示色塊。數字都是假的，只用來看介面。
"""

from __future__ import annotations

import os
import random
import threading
import time
from collections import defaultdict

from demo.status import StatusWriter, object_name

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = os.path.join(ROOT, "splits", "core50")

# nas-p12 的估計（REPORT-nas.md §11）：T_learn 43 s = 60 張凍結段推論 + 12 個訓練步
FROZEN_S_PER_IMAGE = 0.32
TRAIN_S_PER_STEP = 1.83
BASE_MIB, PEAK_MIB, LIMIT_MIB = 640.0, 781.0, 1024.0


def load_stream():
    """(第 0 批的物件, 新物件依出現順序 [(label, [60 張影格路徑])], 每個物件的測試影格)"""
    batches = defaultdict(list)
    with open(os.path.join(SPLITS, "train_batches.tsv")) as f:
        next(f)
        for line in f:
            b, path, label, _ = line.rstrip("\n").split("\t")
            batches[int(b)].append((path, int(label)))
    init = sorted({lab for _, lab in batches[0]})
    seen, new = set(init), []
    for b in sorted(k for k in batches if k > 0):
        lab = batches[b][0][1]
        if lab not in seen:
            seen.add(lab)
            frames = [p for p, _ in batches[b]][::5][:60]  # 保留 20%
            new.append((lab, frames))
    test = defaultdict(list)
    with open(os.path.join(SPLITS, "test_filelist_reduced.txt")) as f:
        for line in f:
            if line.strip():
                p, lab = line.split()
                test[int(lab)].append(p)
    return init, new, test


class FakeLearner:
    def __init__(self, writer: StatusWriter, speed: float = 1.0, seed: int = 0):
        self.st, self.speed, self.rng = writer, max(speed, 0.05), random.Random(seed)
        self.init, self.new, self.test = load_stream()
        self.stop = threading.Event()

    def sleep(self, s):
        self.stop.wait(s / self.speed)

    def mem(self, target, noise=6.0):
        cur = target + self.rng.uniform(-noise, noise)
        self.peak = max(self.peak, cur)
        self.st.update(memory={"current_mib": round(cur, 1), "peak_mib": round(self.peak, 1),
                               "limit_mib": LIMIT_MIB, "source": "fake"})

    def system(self, load):
        self.st.update(system={"temp_c": round(48 + 14 * load + self.rng.uniform(-0.6, 0.6), 1),
                               "freq_mhz": 1500 if load < 0.9 or self.rng.random() > 0.05 else 1000,
                               "throttled": "0x0"})

    def recognize(self, known, seconds, acc_of, stage):
        """輪流顯示已學會物件的測試影格；acc_of(label) = 預測正確的機率"""
        self.st.update(mode="recognize", stage=stage, new=None)
        t_end = time.time() + seconds / self.speed
        while time.time() < t_end and not self.stop.is_set():
            lab = self.rng.choice(known)
            path = self.rng.choice(self.test[lab])
            ok = self.rng.random() < acc_of(lab)
            pred = lab if ok else self.rng.choice([k for k in known if k != lab] or [lab])
            conf = self.rng.uniform(0.75, 0.99) if ok else self.rng.uniform(0.3, 0.65)
            self.st.update(frame={"path": path, "label": lab, "pred": pred, "conf": round(conf, 3)},
                           message="辨識中：從測試 session（3、7、10）輪流取影格")
            self.mem(BASE_MIB - 40, 3)
            self.system(0.25)
            self.sleep(0.9)

    def run(self):
        while not self.stop.is_set():
            self.episode()

    def episode(self):
        known = list(self.init)
        self.peak = 0.0
        acc = {lab: 0.80 for lab in known}
        history = []
        self.st.update(known=known, history=history, acc={}, learn={}, new=None)
        self.recognize(known, 8, acc.get, 1)
        for lab, frames in self.new:
            if self.stop.is_set():
                return
            name = object_name(lab)
            # 2 新物件：連拍以 20 fps 進來（顯示保留的 60 張，每張約 0.05 s）
            self.st.update(mode="new_object", stage=2, new=lab,
                           message=f"新物件：{name}（o{lab + 1}），一段連拍進來，保留 20%（60 張）")
            for p in frames:
                self.st.update(frame={"path": p, "label": lab, "pred": None, "conf": None})
                self.sleep(0.05)
            # 3 學：凍結段推論 → 訓練步
            t0 = time.time()
            self.peak = 0.0
            el = lambda: round((time.time() - t0) * self.speed, 1)  # noqa: E731
            self.st.update(mode="learning", stage=3, message=f"在樹莓派上學 {name}：latent replay（1 GiB 內）",
                           learn={"object": lab, "phase": "frozen", "elapsed_s": 0.0, "limit_s": 60.0,
                                  "frozen_done": 0, "frozen_total": len(frames), "step": 0, "steps": 12})
            for i, p in enumerate(frames, 1):
                self.st.update(frame={"path": p, "label": lab, "pred": None, "conf": None},
                               learn={"frozen_done": i, "elapsed_s": el()})
                self.mem(BASE_MIB + 25 * i / len(frames), 4)
                self.system(0.95)
                self.sleep(FROZEN_S_PER_IMAGE)
            self.st.update(learn={"phase": "train"})
            for k in range(1, 13):
                for j in range(4):  # 每步內記憶體先升後降
                    self.mem(BASE_MIB + 30 + (PEAK_MIB - BASE_MIB - 30) * (0.5 + 0.5 * (j in (1, 2))), 5)
                    self.st.update(learn={"step": k - 1 + j / 4, "elapsed_s": el()})
                    self.system(1.0)
                    self.sleep(TRAIN_S_PER_STEP / 4)
                self.st.update(learn={"step": k, "elapsed_s": el()})
            learn_s = el()
            self.st.update(learn={"phase": "done", "elapsed_s": learn_s})
            # 4 評估：舊物件略降、新物件從 0 到 70–80%
            self.st.update(mode="evaluating", stage=4, message="評估：每個已學物件取 10 張測試影格")
            old_before = sum(acc.values()) / len(acc)
            for k in acc:
                acc[k] = min(0.97, max(0.55, acc[k] + self.rng.uniform(-0.03, 0.02)))
            acc[lab] = self.rng.uniform(0.68, 0.82)
            known.append(lab)
            old_after = sum(acc[k] for k in known[:-1]) / (len(known) - 1)
            history.append({"object": lab, "learn_s": learn_s, "peak_mib": round(self.peak, 1)})
            self.st.update(known=list(known), history=list(history),
                           acc={"old_before": round(old_before, 3), "old_after": round(old_after, 3),
                                "new_before": 0.0, "new_after": round(acc[lab], 3)})
            self.mem(BASE_MIB - 40, 3)
            self.sleep(2.5)
            # 再辨識（新物件出現的機會比較高）
            boost = lambda k: acc.get(k, 0.8)  # noqa: E731
            self.st.update(new=None)
            self.recognize_with_new(known, lab, 8, boost)

    def recognize_with_new(self, known, lab, seconds, acc_of):
        self.st.update(mode="recognize", stage=4)
        t_end = time.time() + seconds / self.speed
        while time.time() < t_end and not self.stop.is_set():
            pick = lab if self.rng.random() < 0.4 else self.rng.choice(known)
            path = self.rng.choice(self.test[pick])
            ok = self.rng.random() < acc_of(pick)
            pred = pick if ok else self.rng.choice([k for k in known if k != pick])
            conf = self.rng.uniform(0.7, 0.98) if ok else self.rng.uniform(0.3, 0.6)
            self.st.update(frame={"path": path, "label": pick, "pred": pred, "conf": round(conf, 3)},
                           message=f"再辨識：新物件 {object_name(lab)} 和舊物件混在一起")
            self.mem(BASE_MIB - 40, 3)
            self.system(0.25)
            self.sleep(0.9)


def start(writer: StatusWriter, speed: float = 1.0) -> FakeLearner:
    fl = FakeLearner(writer, speed)
    threading.Thread(target=fl.run, daemon=True, name="fake-learner").start()
    return fl
