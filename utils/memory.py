"""
memory.py：Learn mode 的記憶體公式（TODO 近期工作第 9 項），取代 src.nas.AnalyticCost 的記憶體部分。

整個 process 的峰值 RSS（要 ≤ 1 GB 的 cgroup 上限）拆成：

  runtime          Python + torch 本身（樹莓派實測 211 MiB；更早量過 245 MiB）
  frozen_weights   第 1..ℓ 層 + patch embedding 的權重（FP32）
  plastic_resident 第 ℓ+1..L 層 + norm + head 的參數、梯度、momentum（3 × FP32）
  buffer           replay buffer：buffer_size 筆 (N, D) FP32 latent
  learn_data       一次 Learn mode 的資料：新影格、新 latent、抽出的舊 latent、兩者合併的訓練集
  step_peak        一次訓練步（batch 128）的 activation + backward 暫存峰值（見下）
  fragmentation    glibc 釋放後沒還給系統的部分 = frag_a + frag_b × step_peak（用樹莓派 `--calibrate` 的 28 個點擬合）

訓練步峰值（k = 可訓練段前 k 個 block 做 checkpoint）：
  每個 block 存給 backward 的 activation  a(D, mlp, h) = B·N·4 bytes × (c·[D, I, H, h·N])
  backward 的暫存（梯度、中間結果）      t(D, mlp, h) = 同樣的線性式，另一組係數
  （I = 64·h 是 attention 內部維度，H = D·mlp 是 MLP 隱藏維度；係數在 Mac 上量 63 種 block 擬合，
   saved 用 autograd hook 精確計算，暫存用 malloc 取樣）
  不做 checkpoint：  Σ a_j + head + t_last
  checkpoint 前 k 個 block：
    forward 結束 / 反向剛開始： Σ_{j≥k} a_j + k·boundary + head + t_last
    重算第 j 個 checkpoint block 時，後面的 activation 都已經釋放：
                                j·boundary + a_j + t_j + boundary（上游傳下來的梯度）
    峰值取兩者的最大值（舊公式把兩者相加，ℓ=9、k=1 時算出 916 MiB，Pi 實測 743 MiB）。

驗證：
  - Mac 的 malloc 量測和 Pi 的 mallinfo2 差 +1.5–2.2%（AutoFormer-S，ℓ = 11 / 9 / 6，k = 0 / 1），
    所以訓練步峰值可以在 Mac 上驗證：`--validate` 隨機抽 genome 比較公式和實測。
  - 整個 process 的 RSS 只能在 Pi 上量：REPORT.md §7–8 的 5 個點擬合 fragmentation；
    `--calibrate` 在 Pi 上量更多子網路（每個在獨立的 process 裡，讀 VmHWM），之後用 `--fit-pi` 重新擬合。

用法（在 EAI-project 根目錄）：
  uv run python -m utils.memory --pi-check          # 公式 vs REPORT.md 的 Pi 實測
  uv run python -m utils.memory --validate          # Mac / Pi：隨機 genome 的訓練步峰值，公式 vs 實測
  uv run python -m utils.memory --fit-blocks        # 重新量 63 種 block、擬合係數（約 2 分鐘）
  # Pi：量整個 process 的峰值 RSS（在 1 GB cgroup 外量，才看得到超過的量）
  uv run python -m utils.memory --calibrate --out output/memory/pi_rss.json
  uv run python -m utils.memory --fit-pi output/memory/pi_rss.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

MiB = 2**20
HEAD_DIM = 64
N_TOKENS = 65  # 128×128、patch 16 → 64 + CLS

# ---------------------------------------------------------------------
# 係數（`--fit-blocks` 在 Mac 上量出來的；單位：每個 token、每筆樣本的 FP32 個數）
# 對應 [D, I, H, h·N]；I 和 h·N 幾乎共線（I = 64h、h·N = 65h），個別係數沒有物理意義，合起來才有。
# ---------------------------------------------------------------------
SAVED_COEF = (4.118, 2.984, 2.0, 3.03)
TRANSIENT_COEF = (0.0, 0.0, 1.408, 0.0)
HEAD_COEF = 2.0  # norm + pooling + head 存的 activation，約 2 份 (B, N, D)

# REPORT.md §7–8（Pi 4，AutoFormer-S，batch 128，buffer 1500）：(ℓ, k, runtime, 訓練步峰值, 整個 process 最高 RSS)，MiB
PI_POINTS = [
    (11, 0, 212.0, 496.7, 1163.8),
    (9, 0, 212.0, 964.8, 1731.7),
    (6, 0, 212.0, 1618.1, 2483.3),
    (9, 0, 245.5, 964.8, 1754.3),
    (9, 1, 245.5, 743.0, 1502.5),
]


def _terms(embed: int, mlp: float, heads: int, batch: int, n: int = N_TOKENS):
    inner, hidden = heads * HEAD_DIM, int(embed * mlp)
    unit = 4 * batch * n
    return [unit * embed, unit * inner, unit * hidden, unit * heads * n]


def block_saved_bytes(embed, mlp, heads, batch=128, n=N_TOKENS) -> float:
    return sum(c * t for c, t in zip(SAVED_COEF, _terms(embed, mlp, heads, batch, n)))


def block_transient_bytes(embed, mlp, heads, batch=128, n=N_TOKENS) -> float:
    return sum(c * t for c, t in zip(TRANSIENT_COEF, _terms(embed, mlp, heads, batch, n)))


def step_peak_bytes(embed: int, blocks: Sequence, k: int = 0, batch: int = 128, n: int = N_TOKENS) -> float:
    """可訓練段（blocks = [(mlp, heads), …]，第 ℓ+1..L 層）一次訓練步的峰值；前 k 個 block 做 checkpoint"""
    assert 0 <= k <= len(blocks)
    a = [block_saved_bytes(embed, m, h, batch, n) for m, h in blocks]
    t = [block_transient_bytes(embed, m, h, batch, n) for m, h in blocks]
    boundary = 4 * batch * n * embed
    head = HEAD_COEF * boundary
    fwd = sum(a[k:]) + k * boundary + head + t[-1]
    recompute = max((j * boundary + a[j] + t[j] + boundary for j in range(k)), default=0.0)
    return max(fwd, recompute)


# =====================================================================
# 整個 process 的記憶體
# =====================================================================


@dataclass
class MemoryModel:
    batch: int = 64  # 第 12 項（2026-12-10）：Learn mode 改成 batch 64、FP16 buffer、不合併
    buffer_size: int = 1500
    new_images: int = 60  # Learn mode：300 張 × 20%
    replay: int = 300
    img_size: int = 128
    runtime_bytes: int = 211 * MiB  # 樹莓派 `--calibrate`（2026-12-12）28 個點都是 211 MiB
    # `--fit-pi` 用樹莓派 `--calibrate` 的 28 個點擬合（2026-12-12，batch 64、FP16 buffer、不合併）：
    # 整個 process 峰值 RSS 平均誤差 2.9%，最大低估 7.9%（REPORT.md §11）。舊值 130.3 MiB + 0.123 × 峰值
    # 是 batch 128 時代的 5 個點。
    frag_a: float = 108.7 * MiB
    frag_b: float = 0.357
    buffer_fp16: bool = True  # buffer 存 FP16
    concat: bool = False  # False = 新舊 latent 不另外合併成一個大張量

    def breakdown(self, g, k: int = 0) -> Dict[str, float]:
        """g：src.nas.Genome；k：checkpoint 幾個 block"""
        from src.nas import frozen_params, plastic_params

        n, d = N_TOKENS, g.embed
        blocks = list(zip(g.mlp[g.cut:], g.heads[g.cut:]))
        peak = step_peak_bytes(d, blocks, k, self.batch, n)
        latent = 4 * n * d
        return {
            "runtime": self.runtime_bytes,
            "frozen_weights": 4 * frozen_params(g),
            "plastic_resident": 3 * 4 * plastic_params(g),
            "buffer": self.buffer_size * latent // (2 if self.buffer_fp16 else 1),
            # 新影格（uint8 + FP32）、新 latent、抽出的舊 latent（不論 buffer 精度都算 FP32 的上限）、合併後的訓練集
            "learn_data": self.new_images * 3 * self.img_size**2 * 5
                          + latent * (self.new_images + self.replay) * (2 if self.concat else 1),
            "step_peak": peak,
            "fragmentation": self.frag_a + self.frag_b * peak,
        }

    def total(self, g, k: int = 0) -> float:
        return sum(self.breakdown(g, k).values())

    def min_checkpoint(self, g, budget_bytes: int) -> Optional[int]:
        """最少要 checkpoint 幾個 block 才放得進預算；全部都 checkpoint 也不行就回傳 None"""
        for k in range(g.depth - g.cut + 1):
            if self.total(g, k) <= budget_bytes:
                return k
        return None


def legacy_model(**kw) -> "MemoryModel":
    """第 12 項之前的 Learn mode（batch 128、FP32 buffer、合併）：REPORT.md 的 Pi 實測（PI_POINTS）是這個設定"""
    return MemoryModel(**{"batch": 128, "buffer_fp16": False, "concat": True, **kw})


def fit_fragmentation(points=PI_POINTS, model: Optional[MemoryModel] = None):
    """用 Pi 的 (runtime, 訓練步峰值, RSS) 擬合 frag_a + frag_b × peak（最小平方法）"""
    from src.nas import OFFICIAL, Genome, frozen_params, plastic_params

    m = model or legacy_model()
    xs, ys = [], []
    for cut, k, runtime, peak, rss in points:
        g = Genome(cut=cut, **OFFICIAL["AutoFormer-S"])
        known = runtime + (4 * frozen_params(g) + 12 * plastic_params(g) + m.buffer_size * 4 * N_TOKENS * g.embed) / MiB
        xs.append(peak)
        ys.append(rss - known - peak)
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    return a, b, list(zip(xs, ys))


# =====================================================================
# 量測（Mac / Linux）
# =====================================================================


def _measure_block(embed, mlp, heads, batch=128, n=N_TOKENS):
    """(saved bytes, backward 暫存 bytes)：saved 用 autograd hook 精確算，暫存 = fwd+bwd 峰值 − saved"""
    import torch

    from utils.perf import peak_memory

    sys.path.insert(0, os.path.join(ROOT, "autoformer_cl"))
    from vit_subnet import Block

    blk = Block(embed, heads, mlp)
    x = torch.randn(batch, n, embed)  # Learn mode 的第 ℓ+1 層輸入不需要梯度
    seen = {}
    params = {p.untyped_storage().data_ptr() for p in blk.parameters()}

    def pack(t):  # 只算 activation：Linear 也會存權重給 backward 用，但權重已算在 plastic_resident
        s = t.untyped_storage()
        if s.data_ptr() not in params:
            seen[s.data_ptr()] = s.nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = blk(x)
    saved = sum(seen.values())
    g = torch.randn_like(out)
    del out
    blk(x).backward(g)  # warm-up：梯度常駐
    peaks = sorted(peak_memory(lambda: blk(x).backward(g))[2] for _ in range(3))
    return saved, peaks[1] - saved


def fit_blocks(batch=128, log=print):
    """量 63 種 block（三個 supernet 的搜尋空間 + 官方 T 的 mlp 3.0），擬合 SAVED_COEF、TRANSIENT_COEF"""
    import numpy as np
    import torch

    from src.nas import SEARCH_SPACE

    torch.set_num_threads(4)
    combos = set()
    for s in SEARCH_SPACE.values():
        combos |= set(itertools.product(s["embed"], s["mlp"], s["heads"]))
    combos |= {(e, 3.0, h) for e in SEARCH_SPACE["tiny"]["embed"] for h in SEARCH_SPACE["tiny"]["heads"]}
    rows = []
    for e, m, h in sorted(combos):
        saved, trans = _measure_block(e, m, h, batch)
        rows.append((e, m, h, saved, trans))
    X = np.array([_terms(e, m, h, batch) for e, m, h, _, _ in rows], dtype=float)
    unit = 4 * batch * N_TOKENS
    out = {}
    for name, col in (("saved", 3), ("transient", 4)):
        y = np.array([r[col] for r in rows], dtype=float)
        if name == "saved":  # saved 是精確值，四項一起擬合
            c = np.linalg.lstsq(X / unit, y / unit, rcond=None)[0]
        else:  # 暫存的量測有雜訊；只用 H（MLP 隱藏層，最大的中間張量）一項，避免過擬合
            H = X[:, 2] / unit
            c = np.array([0.0, 0.0, float((H @ (y / unit)) / (H @ H)), 0.0])
        pred = (X / unit) @ c * unit
        err = (pred - y) / MiB
        out[name] = {"coef": [round(float(v), 3) for v in c], "max_abs_err_mib": round(float(abs(err).max()), 2),
                     "mean_abs_err_mib": round(float(abs(err).mean()), 2)}
        log(f"{name:9s} 係數 {out[name]['coef']}  最大誤差 {out[name]['max_abs_err_mib']} MiB、"
            f"平均 {out[name]['mean_abs_err_mib']} MiB（{len(rows)} 種 block）")
    out["rows"] = [dict(embed=e, mlp=m, heads=h, saved_mib=s / MiB, transient_mib=t / MiB) for e, m, h, s, t in rows]
    return out


def measure_step_peak(g, k: int = 0, batch: int = 128, repeat: int = 3) -> float:
    """實際的可訓練段訓練步峰值（bytes）：SubnetViT（隨機權重）、凍結前 ℓ 層、checkpoint k 個 block"""
    import torch
    import torch.nn.functional as F

    from utils.perf import peak_memory

    sys.path.insert(0, os.path.join(ROOT, "autoformer_cl"))
    from vit_subnet import SubnetViT

    net = SubnetViT(g.embed, g.mlp, g.heads)
    net.freeze_until(g.cut)
    net.set_checkpoint(k)
    z = torch.randn(batch, N_TOKENS, g.embed)
    y = torch.randint(0, 50, (batch,))

    def step():
        F.cross_entropy(net.forward_plastic(z, g.cut), y).backward()

    step()
    step()
    peaks = sorted(peak_memory(step)[2] for _ in range(repeat))
    return peaks[len(peaks) // 2]


def validate(n_random=12, seed=0, batch=128, log=print):
    """官方 T / S / B + 隨機 genome，各取 k = 0、1、全部的一半：公式 vs 實測的訓練步峰值"""
    import torch

    from src.nas import CUTS, OFFICIAL, Genome, Search, SearchConfig

    torch.set_num_threads(4)
    rng = random.Random(seed)
    gs = [Genome(cut=rng.choice(CUTS), **cfg) for cfg in OFFICIAL.values()]
    search = Search(None, SearchConfig(seed=seed))
    gs += [search.random_genome() for _ in range(n_random)]
    rows = []
    for g in gs:
        L = g.depth - g.cut
        for k in sorted({0, 1, L // 2}):
            blocks = list(zip(g.mlp[g.cut:], g.heads[g.cut:]))
            pred = step_peak_bytes(g.embed, blocks, k, batch)
            meas = measure_step_peak(g, k, batch)
            err = 100 * (pred - meas) / meas
            rows.append(dict(key=g.key(), supernet=g.supernet, embed=g.embed, depth=g.depth, cut=g.cut, k=k,
                             pred_mib=pred / MiB, meas_mib=meas / MiB, err_pct=err))
            log(f"  {g.supernet:5s} e{g.embed} d{g.depth} ℓ={g.cut:<2d} k={k}  公式 {pred / MiB:7.1f}  "
                f"實測 {meas / MiB:7.1f} MiB  {err:+5.1f}%")
    errs = [abs(r["err_pct"]) for r in rows]
    log(f"{len(rows)} 組：平均絕對誤差 {sum(errs) / len(errs):.1f}%、最大 {max(errs):.1f}%"
        f"（Mac 量測約比 Pi 高 2%）")
    return rows


def pi_check(model: Optional[MemoryModel] = None, log=print):
    """公式 vs REPORT.md §7–8 的 Pi 實測（訓練步峰值和整個 process 的 RSS；當時是 batch 128、FP32 buffer）"""
    from src.nas import OFFICIAL, Genome

    m = model or legacy_model()
    for cut, k, runtime, peak, rss in PI_POINTS:
        g = Genome(cut=cut, **OFFICIAL["AutoFormer-S"])
        b = m.breakdown(g, k)
        b["runtime"] = runtime * MiB
        b["learn_data"] = 0  # 當時的量測腳本只有 batch 128 的輸入，沒有 Learn mode 的資料
        tot = sum(b.values()) / MiB
        log(f"  S ℓ={cut:<2d} k={k}  訓練步：公式 {b['step_peak'] / MiB:7.1f} / Pi {peak:7.1f} MiB "
            f"({100 * (b['step_peak'] / MiB - peak) / peak:+.1f}%)   RSS：公式 {tot:7.1f} / Pi {rss:7.1f} MiB "
            f"({100 * (tot - rss) / rss:+.1f}%)")


# =====================================================================
# Pi 上的校正量測：每個設定一個獨立的 process，讀 VmHWM
# =====================================================================


def _vm_kib(field_name):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field_name):
                return int(line.split()[1])
    return 0


def _child(genome_json: str, k: int, steps: int, model: MemoryModel):
    """在子 process 裡照 Learn mode 配置：凍結段權重、可訓練段 + SGD、buffer、一次 Learn mode 的資料，跑幾步"""
    import torch
    import torch.nn.functional as F

    from src.nas import Genome

    runtime = _vm_kib("VmRSS:") * 1024
    d = json.loads(genome_json)
    g = Genome(d["supernet"], d["embed"], tuple(d["mlp"]), tuple(d["heads"]), d["cut"])
    sys.path.insert(0, os.path.join(ROOT, "autoformer_cl"))
    from vit_subnet import split_net, SubnetViT

    torch.set_num_threads(4)
    frozen, plastic = split_net(SubnetViT(g.embed, g.mlp, g.heads), g.cut)
    frozen.eval().requires_grad_(False)
    plastic.set_checkpoint(k)
    opt = torch.optim.SGD(plastic.parameters(), lr=0.01, momentum=0.9)
    n = N_TOKENS
    buffer = torch.randn(model.buffer_size, n, g.embed, dtype=torch.float16 if model.buffer_fp16 else torch.float32)
    imgs = torch.randint(0, 255, (model.new_images, 3, model.img_size, model.img_size), dtype=torch.uint8)
    t0 = time.time()
    with torch.no_grad():
        z_new = frozen(imgs.float() / 255)
    idx = torch.randperm(model.buffer_size)[: model.replay]
    z_old = buffer[idx]
    if model.concat:  # 舊做法：合併成一個大張量
        z_all = torch.cat([z_new, z_old.float()])
    n_all = len(z_new) + len(z_old)
    y = torch.randint(0, 50, (n_all,))
    for s in range(steps):
        i = torch.randperm(n_all)[: model.batch]
        if model.concat:
            zb = z_all[i]
        else:  # 和 src.cl.LatentReplay._train 一樣，每個 mini-batch 才從兩段取
            new, old = i[i < len(z_new)], i[i >= len(z_new)] - len(z_new)
            zb = torch.cat([z_new[new], z_old[old].float()])
            y_i = torch.cat([y[i[i < len(z_new)]], y[i[i >= len(z_new)]]])
        loss = F.cross_entropy(plastic(zb), y[i] if model.concat else y_i)
        opt.zero_grad(set_to_none=False)
        loss.backward()
        opt.step()
    print(json.dumps({"runtime_bytes": runtime, "vmhwm_bytes": _vm_kib("VmHWM:") * 1024,
                      "seconds": time.time() - t0}))


def calibrate(out: str, n_random: int = 6, seed: int = 0, steps: int = 3, log=print):
    """Pi：官方 T / S / B（ℓ 6 / 9 / 11）與隨機 genome，各 k = 0 和一半，量整個 process 的峰值 RSS"""
    from src.nas import CUTS, OFFICIAL, Genome, Search, SearchConfig

    if not os.path.exists("/proc/self/status"):
        raise RuntimeError("--calibrate 只能在 Linux（Pi）上跑：要讀 /proc/self/status 的 VmHWM")
    m = MemoryModel()
    gs = [Genome(cut=c, **cfg) for cfg in OFFICIAL.values() for c in CUTS]
    search = Search(None, SearchConfig(seed=seed))
    gs += [search.random_genome() for _ in range(n_random)]
    rows = []
    for g in gs:
        for k in sorted({0, (g.depth - g.cut) // 2}):
            pred = m.breakdown(g, k)
            cmd = [sys.executable, "-m", "utils.memory", "--_child", json.dumps(g.to_dict() | {"mlp": list(g.mlp),
                   "heads": list(g.heads), "embed": g.embed}), "--k", str(k), "--steps", str(steps)]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if r.returncode != 0:
                log(f"  失敗 {g.key()} k={k}：{r.stderr.strip().splitlines()[-1:]}")
                continue
            meas = json.loads(r.stdout.strip().splitlines()[-1])
            row = dict(genome=g.to_dict(), key=g.key(), k=k, **meas,
                       pred_bytes=sum(pred.values()), step_peak_pred=pred["step_peak"])
            rows.append(row)
            log(f"  {g.supernet:5s} e{g.embed} ℓ={g.cut:<2d} k={k}  RSS 實測 {meas['vmhwm_bytes'] / MiB:7.1f} / "
                f"公式 {row['pred_bytes'] / MiB:7.1f} MiB  runtime {meas['runtime_bytes'] / MiB:.0f}")
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            with open(out, "w") as f:
                json.dump({"model": asdict(m), "rows": rows}, f, indent=1)
    return rows


def fit_pi(path: str, log=print):
    """用 --calibrate 的結果重新擬合 runtime 和 fragmentation（frag_a + frag_b × 公式的訓練步峰值）"""
    with open(path) as f:
        data = json.load(f)
    rows = data["rows"]
    xs, ys = [], []
    m = MemoryModel(**data["model"])  # 用量測時的設定
    for r in rows:
        known = r["pred_bytes"] - m.runtime_bytes - m.frag_a - m.frag_b * r["step_peak_pred"]
        xs.append(r["step_peak_pred"] / MiB)
        ys.append((r["vmhwm_bytes"] - r["runtime_bytes"] - known) / MiB)
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    runtime = max(r["runtime_bytes"] for r in rows) / MiB
    log(f"{n} 個點：frag_a = {a:.1f} MiB、frag_b = {b:.3f}；runtime 最高 {runtime:.0f} MiB → 更新 MemoryModel 的預設值")
    return a, b, runtime


# =====================================================================
# 命令列
# =====================================================================


def main():
    ap = argparse.ArgumentParser(description="Learn mode 的記憶體公式：驗證、擬合、Pi 校正")
    ap.add_argument("--pi-check", action="store_true", help="公式 vs REPORT.md 的 Pi 實測")
    ap.add_argument("--validate", action="store_true", help="隨機 genome：訓練步峰值的公式 vs 實測（Mac / Linux）")
    ap.add_argument("--fit-blocks", action="store_true", help="量 63 種 block，擬合 activation 係數")
    ap.add_argument("--calibrate", action="store_true", help="Pi：量整個 process 的峰值 RSS")
    ap.add_argument("--fit-pi", metavar="JSON", help="用 --calibrate 的結果重新擬合 fragmentation")
    ap.add_argument("--random", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "memory", "pi_rss.json"))
    ap.add_argument("--_child", help=argparse.SUPPRESS)
    ap.add_argument("--k", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--steps", type=int, default=3, help=argparse.SUPPRESS)
    a = ap.parse_args()
    sys.path.insert(0, ROOT)

    if a._child:
        _child(a._child, a.k, a.steps, MemoryModel())
        return
    if a.fit_blocks:
        out = fit_blocks()
        os.makedirs(os.path.join(ROOT, "output", "memory"), exist_ok=True)
        path = os.path.join(ROOT, "output", "memory", time.strftime("block_fit_%Y%m%d-%H%M%S.json"))
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        print(f"結果：{path}（把係數抄進 SAVED_COEF / TRANSIENT_COEF）")
    if a.pi_check:
        aa, bb, _ = fit_fragmentation()
        print(f"fragmentation 擬合（REPORT.md 5 個點）：frag_a = {aa:.1f} MiB、frag_b = {bb:.3f}")
        pi_check()
    if a.validate:
        rows = validate(a.random, a.seed)
        os.makedirs(os.path.join(ROOT, "output", "memory"), exist_ok=True)
        path = os.path.join(ROOT, "output", "memory", time.strftime("validate_%Y%m%d-%H%M%S.json"))
        with open(path, "w") as f:
            json.dump(rows, f, indent=1)
        print(f"結果：{path}")
    if a.calibrate:
        calibrate(a.out, seed=a.seed)
    if a.fit_pi:
        fit_pi(a.fit_pi)


if __name__ == "__main__":
    main()
