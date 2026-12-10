"""
cl.py：持續學習核心（TODO 近期工作第 6 項）。

  ReservoirBuffer  存 latent 的 replay buffer（reservoir sampling，預設 1500 筆）
  LatentReplay     Learn mode：新 latent + buffer 抽的舊 latent，訓練第 ℓ+1..L 層（SGD + momentum）
                   replay=0 就是 naive fine-tune（baseline）
  SLDA             Streaming LDA（Hayes & Kanan 2020）：整個網路凍結，只更新類別平均和共用共變異數
                   （baseline，也是「省電模式」）
  Stream           跑一個 NICv2 情境：第 0 批初始訓練 → 逐批 Learn mode → 定期在測試集上評估
  指標             final acc、average acc（各評估點的平均）、forgetting（各物件「之前最好 − 最後」的平均）

設計（照 TODO 的決定）：
  - 第 1..ℓ 層從頭到尾凍結（ImageNet 權重），所以 latent 固定：測試集的 latent 只算一次，
    之後每次評估只跑後段。代理準確率（第 7 項）可以直接把 latent 快取起來重用。
  - Learn mode（LearnMode，和 utils.nas 同一組數字）：一批約 300 張只留 20%（60 張），
    加上 buffer 抽 300 筆，batch 128、2 epochs，共 6 步。
  - 第 0 批（2999 張）也只訓練後段：全部影像、init_epochs 個 epoch，之後全部放進 buffer（reservoir）。
  - remat：--ckpt k 讓可訓練段前 k 個 block 做 checkpoint（SubnetViT.set_checkpoint）。

用法（在 EAI-project 根目錄）：
  uv run python -m src.cl --selftest                                   # 合成資料，不需要 CORe50
  uv run python -m src.cl --official S --cut 11 --batches 50           # Mac：直接從 supernet 匯出 AutoFormer-S
  uv run python -m src.cl --subnet output/subnets/AutoFormer-S_l6_128.pth --cut 9   # Pi：讀匯出的子網路
  uv run python -m src.cl --official S --method slda                   # SLDA baseline
  uv run python -m src.cl --official S --method naive                  # naive fine-tune baseline

輸出：每個評估點印一行，完整結果存到 output/cl/<時間>.json。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "autoformer_cl"))
from vit_subnet import SubnetViT, load_subnet  # noqa: E402

NUM_CLASSES = 50
# 訓練程式版本：1 = 修正 MPS LayerNorm 梯度 bug 之後（見 LatentReplay._train）。
# 舊版本在 MPS 上的 replay 結果都不可信；結果檔記錄這個值，快取只重用同版本的結果
TRAIN_FIX = 1


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# =====================================================================
# 設定
# =====================================================================


@dataclass
class LearnConfig:
    """Learn mode 的設定；前六個和 utils.nas.LearnMode 相同"""

    keep: float = 0.2  # 每批影格只留 20%
    replay: int = 300  # 每次從 buffer 抽的舊 latent；0 = naive fine-tune
    batch: int = 64  # 第 12 項（2026-12-10）：128 → 64，S 才放得進 1 GB；準確率不變（REPORT-nas.md §7）
    epochs: int = 2
    buffer: int = 1500
    lr: float = 0.01
    momentum: float = 0.9
    weight_decay: float = 0.0
    init_epochs: int = 4  # 第 0 批訓練幾個 epoch
    init_keep: float = 1.0  # 第 0 批留多少影格
    # 第 12 項（2026-12-10 改成預設）：省記憶體的選項
    buffer_fp16: bool = True  # buffer 存 FP16（記憶體減半），訓練時每個 mini-batch 才轉回 FP32
    concat: bool = False  # False：新 latent 和抽出的舊 latent 不合併成一個大張量，每個 mini-batch 才組

    def key_dict(self) -> dict:
        """給結果快取用的設定；第 12 項的選項等於舊做法（LEGACY_LEARN）時不放進去，舊的快取鍵不變"""
        d = asdict(self)
        for k in ("buffer_fp16", "concat"):
            if d[k] == LEGACY_LEARN[k]:
                del d[k]
        return d

    def tag(self) -> str:
        """和舊做法（batch 128、FP32 buffer、合併）不同的地方，例如 "-b64-fp16-nc"；舊做法回傳空字串"""
        parts = ([f"b{self.batch}"] if self.batch != LEGACY_LEARN["batch"] else []) \
            + (["fp16"] if self.buffer_fp16 else []) + ([] if self.concat else ["nc"])
        return "".join("-" + p for p in parts)


# 第 12 項之前的 Learn mode（第 6–9 項的結果、REPORT.md 的樹莓派實測都是這個設定）
LEGACY_LEARN = dict(batch=128, buffer_fp16=False, concat=True)


# =====================================================================
# Replay buffer
# =====================================================================


class ReservoirBuffer:
    """
    固定容量的 latent buffer。reservoir sampling：看過 n 筆後，每筆被留下的機率都是 capacity / n，
    所以 buffer 是目前為止所有資料的均勻樣本，不需要知道類別或批次。
    """

    def __init__(self, capacity: int, shape: Sequence[int], device="cpu", dtype=torch.float32, seed: int = 0):
        self.capacity = capacity
        self.z = torch.empty((capacity, *shape), dtype=dtype, device=device)
        self.y = torch.empty(capacity, dtype=torch.long, device=device)
        self.size = 0
        self.seen = 0
        self.rng = random.Random(seed)

    def __len__(self):
        return self.size

    @property
    def nbytes(self) -> int:
        return self.z.numel() * self.z.element_size() + self.y.numel() * 8

    def add(self, z: torch.Tensor, y: torch.Tensor):
        for i in range(len(y)):
            if self.size < self.capacity:
                slot = self.size
                self.size += 1
            else:
                slot = self.rng.randrange(self.seen + 1)
                if slot >= self.capacity:
                    slot = -1
            self.seen += 1
            if slot >= 0:
                self.z[slot] = z[i]
                self.y[slot] = y[i]

    def sample(self, n: int):
        n = min(n, self.size)
        idx = torch.tensor(self.rng.sample(range(self.size), n), dtype=torch.long, device=self.z.device)
        return self.z[idx], self.y[idx]

    def class_counts(self) -> Dict[int, int]:
        ys, counts = torch.unique(self.y[: self.size].cpu(), return_counts=True)
        return dict(zip(ys.tolist(), counts.tolist()))


# =====================================================================
# 學習方法
# =====================================================================


class LatentReplay:
    """訓練 SubnetViT 的第 ℓ+1..L 層 + head；輸入是第 ℓ 層的 latent"""

    name = "replay"

    def __init__(self, net: SubnetViT, cut: int, cfg: LearnConfig, device, seed: int = 0):
        self.net, self.cut, self.cfg, self.device = net.to(device), cut, cfg, device
        self.params = net.freeze_until(cut)
        self.opt = torch.optim.SGD(self.params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
        shape = (net.pos_embed.shape[1], net.config["embed_dim"])
        dtype = torch.float16 if cfg.buffer_fp16 else torch.float32
        self.buffer = ReservoirBuffer(cfg.buffer, shape, device=device, dtype=dtype, seed=seed) if cfg.replay > 0 else None
        self.gen = torch.Generator().manual_seed(seed)
        self.steps = 0

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """normalize 後的影像 → 第 ℓ 層 latent"""
        self.net.eval()
        with torch.no_grad():
            return self.net.forward_frozen(x.to(self.device), self.cut)

    def _train(self, z, y, epochs: int):
        """z, y 可以是張量，或 [(z1, y1), (z2, y2)…]（不合併：每個 mini-batch 才從各段取，見 LearnConfig.concat）。
        兩種寫法用同一個 perm，取到的樣本和順序完全相同"""
        parts = z if isinstance(z, list) else [(z, y)]
        sizes = [len(p[1]) for p in parts]
        starts = torch.tensor([0] + sizes[:-1]).cumsum(0).tolist()
        n, dev = sum(sizes), parts[0][0].device
        for m in self.net.plastic_modules(self.cut):
            m.train()
        total = 0.0
        for _ in range(epochs):
            perm = torch.randperm(n, generator=self.gen).to(dev)
            for i in range(0, n, self.cfg.batch):
                idx = perm[i : i + self.cfg.batch]
                if len(parts) == 1:
                    zb, yb = parts[0][0][idx].float(), parts[0][1][idx]
                else:  # 依 idx 原本的順序從各段取
                    zb = torch.empty((len(idx), *parts[0][0].shape[1:]), dtype=torch.float32, device=dev)
                    yb = torch.empty(len(idx), dtype=torch.long, device=dev)
                    for (zp, yp), s0, sz in zip(parts, starts, sizes):
                        sel = (idx >= s0) & (idx < s0 + sz)
                        zb[sel], yb[sel] = zp[idx[sel] - s0].float(), yp[idx[sel] - s0]
                if zb.device.type == "mps":
                    # PyTorch 2.7 MPS bug：LayerNorm 的輸入不需要梯度時，weight / bias 的梯度是錯的
                    # （相對誤差約 1；CPU、CUDA 沒有這個問題）。讓 latent 需要梯度就會走正確的 kernel
                    zb = zb.detach().requires_grad_()
                loss = F.cross_entropy(self.net.forward_plastic(zb, self.cut), yb)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.opt.step()
                self.steps += 1
                total += loss.item()
        return total

    def fit_initial(self, z: torch.Tensor, y: torch.Tensor):
        self._train(z, y, self.cfg.init_epochs)
        if self.buffer is not None:
            self.buffer.add(z, y)

    def learn(self, z: torch.Tensor, y: torch.Tensor):
        """Learn mode：新 latent + buffer 抽的舊 latent 一起訓練，再把新 latent 放進 buffer"""
        zz, yy = z, y
        if self.buffer is not None and len(self.buffer):
            zr, yr = self.buffer.sample(self.cfg.replay)
            if self.cfg.concat:
                zz, yy = torch.cat([z, zr.to(z.dtype)]), torch.cat([y, yr])
            else:
                zz, yy = [(z, y), (zr, yr)], None
        self._train(zz, yy, self.cfg.epochs)
        if self.buffer is not None:
            self.buffer.add(z, y)

    @torch.no_grad()
    def predict(self, z: torch.Tensor, batch: int = 256) -> torch.Tensor:
        self.net.eval()
        return torch.cat([self.net.forward_plastic(z[i : i + batch], self.cut).argmax(1)
                          for i in range(0, len(z), batch)])


class SLDA:
    """
    Streaming LDA（Hayes & Kanan, CVPR-W 2020）：整個網路凍結，特徵是最後一層 patch token 平均（過 LayerNorm）。
    每來一筆更新該類別平均和共用（類內）共變異數；預測時 W = (Σ + εI)^-1 μ_c，b_c = -½ μ_c·W_c。
    共變異數用逐類別的 Welford 更新（類內散佈 S += n_c/(n_c+1)·ΔΔᵀ，Σ = S / n），
    結果和一次算出來的完全相同；原論文的更新式用總數 n 加權，是近似。
    """

    name = "slda"

    def __init__(self, net: SubnetViT, device, shrinkage: float = 1e-4, **_):
        self.net, self.device, self.eps = net.to(device).eval(), device, shrinkage
        d = net.config["embed_dim"]
        self.mu = torch.zeros(NUM_CLASSES, d, dtype=torch.float64)
        self.count = torch.zeros(NUM_CLASSES, dtype=torch.float64)
        self.scatter = torch.zeros(d, d, dtype=torch.float64)  # 類內散佈矩陣
        self.n = 0
        self.cut = net.depth  # latent = 最後一層特徵
        self._W = None

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            z = self.net.forward_frozen(x.to(self.device), self.net.depth)
            return self.net.norm(z)[:, 1:].mean(dim=1)

    def fit_initial(self, z: torch.Tensor, y: torch.Tensor):
        """第 0 批：直接用批次的平均和共變異數初始化（和逐筆更新的結果相同，只是比較快）"""
        z, y = z.cpu().double(), y.cpu()
        for c in y.unique().tolist():
            m = y == c
            self.mu[c], self.count[c] = z[m].mean(0), m.sum()
        centered = z - self.mu[y]
        self.scatter = centered.T @ centered
        self.n = len(y)
        self._W = None

    def learn(self, z: torch.Tensor, y: torch.Tensor):
        z, y = z.cpu().double(), y.cpu()
        for x, c in zip(z, y.tolist()):
            diff = x - self.mu[c]
            self.scatter += (self.count[c] / (self.count[c] + 1)) * torch.outer(diff, diff)
            self.mu[c] += diff / (self.count[c] + 1)
            self.count[c] += 1
            self.n += 1
        self._W = None

    @property
    def sigma(self) -> torch.Tensor:
        return self.scatter / max(self.n, 1)

    @torch.no_grad()
    def predict(self, z: torch.Tensor, batch: int = 0) -> torch.Tensor:
        if self._W is None:
            d = self.sigma.shape[0]
            prec = torch.linalg.inv((1 - self.eps) * self.sigma + self.eps * torch.eye(d, dtype=torch.float64))
            W = self.mu @ prec
            b = -0.5 * (W * self.mu).sum(1)
            b[self.count == 0] = -math.inf  # 沒看過的物件不會被預測
            self._W = (W, b)
        W, b = self._W
        return (z.cpu().double() @ W.T + b).argmax(1)


# =====================================================================
# 評估指標
# =====================================================================


@dataclass
class EvalPoint:
    batch: int  # 學完第幾批之後評估（0 = 只學了第 0 批）
    acc: float  # 全部 50 個物件的測試集（NICv2 的標準做法：沒看過的物件一定錯）
    seen_acc: float  # 只算已經看過的物件
    per_class: List[float]  # 每個物件的測試準確率（測試集裡沒有的物件是 nan）
    learn_s: float  # 這段時間內平均每批 Learn mode 的時間（含讀圖、凍結段、訓練）
    seen: int  # 目前看過幾個物件


def per_class_acc(pred: torch.Tensor, y: torch.Tensor) -> List[float]:
    out = []
    for c in range(NUM_CLASSES):
        m = y == c
        out.append((pred[m] == c).float().mean().item() if m.any() else float("nan"))
    return out


def summarize(points: List[EvalPoint], seen_order: List[int]) -> dict:
    """
    final / average acc 和 forgetting。
    forgetting：對每個看過的物件，取「看過它之後、最後一次評估之前」的最佳準確率減掉最後的準確率，再平均。
    seen_order 是物件第一次出現的順序；第 p 個評估點時看過的物件是 seen_order[:p.seen]。
    """
    accs = [p.acc for p in points]
    last = points[-1].per_class
    forget = []
    for i, c in enumerate(seen_order):
        hist = [p.per_class[c] for p in points[:-1] if i < p.seen and not math.isnan(p.per_class[c])]
        if hist and not math.isnan(last[c]):
            forget.append(max(hist) - last[c])
    return {
        "final_acc": accs[-1],
        "final_seen_acc": points[-1].seen_acc,
        "avg_acc": sum(accs) / len(accs),
        "forgetting": sum(forget) / len(forget) if forget else 0.0,
        "objects_seen": len(seen_order),
    }


# =====================================================================
# 跑一個 NICv2 情境
# =====================================================================


@dataclass
class StreamResult:
    method: str
    cut: int
    config: dict
    points: List[EvalPoint] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    init_s: float = 0.0
    total_s: float = 0.0
    train_steps: int = 0

    def to_dict(self):
        return asdict(self)


def encode_items(learner, items, batch: int = 128) -> torch.Tensor:
    from src.core50 import load_images, normalize

    out = []
    for i in range(0, len(items), batch):
        x, _ = load_images(items[i : i + batch])
        out.append(learner.encode(normalize(x)))
    return torch.cat(out)


def run_stream(learner, scenario, test_items, cfg: LearnConfig, n_batches: Optional[int] = None,
               eval_every: int = 10, log=print) -> StreamResult:
    """第 0 批 → 第 1..n_batches 批，每 eval_every 批（和最後一批）評估一次"""
    from src.core50 import subsample

    res = StreamResult(learner.name, learner.cut, asdict(cfg))
    t_start = time.time()
    y_test = torch.tensor([it.label for it in test_items])
    z_test = encode_items(learner, test_items)  # 凍結段不變，測試集 latent 只算一次
    seen: List[int] = []

    def evaluate(b, learn_s):
        pred = learner.predict(z_test).cpu()
        correct = pred == y_test
        m = torch.isin(y_test, torch.tensor(seen))
        p = EvalPoint(b, correct.float().mean().item(), correct[m].float().mean().item(),
                      per_class_acc(pred, y_test), learn_s, len(seen))
        res.points.append(p)
        log(f"  批 {b:3d}  物件 {len(seen):2d}  acc {p.acc * 100:5.1f}%（看過的 {p.seen_acc * 100:5.1f}%）"
            f"  每批 Learn {learn_s:5.2f} s")

    t0 = time.time()
    b0 = subsample(scenario.train[0], cfg.init_keep)
    z0 = encode_items(learner, b0)
    y0 = torch.tensor([it.label for it in b0], device=z0.device)
    learner.fit_initial(z0, y0)
    seen += sorted({it.label for it in b0})
    res.init_s = time.time() - t0
    evaluate(0, 0.0)

    last = len(scenario.train) - 1 if n_batches is None else min(n_batches, len(scenario.train) - 1)
    times = []
    for b in range(1, last + 1):
        t0 = time.time()
        items = subsample(scenario.train[b], cfg.keep)
        z = encode_items(learner, items)
        y = torch.tensor([it.label for it in items], device=z.device)
        learner.learn(z, y)
        if z.device.type == "mps":
            torch.mps.synchronize()
        times.append(time.time() - t0)
        for c in sorted({it.label for it in items}):
            if c not in seen:
                seen.append(c)
        if b % eval_every == 0 or b == last:
            evaluate(b, sum(times) / len(times))
            times = []

    res.summary = summarize(res.points, seen)
    res.total_s = time.time() - t_start
    res.train_steps = getattr(learner, "steps", 0)
    return res


# =====================================================================
# 建模型
# =====================================================================


OFFICIAL = {"T": "AutoFormer-T", "S": "AutoFormer-S", "B": "AutoFormer-B"}


def build_net(subnet: Optional[str] = None, official: Optional[str] = None, seed: int = 0) -> SubnetViT:
    """讀匯出的子網路（Pi），或直接從 supernet 匯出官方子網路（Mac，需要 supernet 權重）；head 用 seed 重新初始化"""
    if subnet:
        net = load_subnet(subnet)
    else:
        from export_subnet import export_genome
        from utils.nas import OFFICIAL as CFG, Genome

        name = OFFICIAL.get(official, official)
        net = export_genome(Genome(cut=9, **CFG[name]), check=False)["net"]
    torch.manual_seed(seed)
    net.head.reset_parameters()
    return net


def make_learner(method: str, net: SubnetViT, cut: int, cfg: LearnConfig, device, seed: int = 0):
    if method == "slda":
        return SLDA(net, device)
    if method == "naive":
        cfg = LearnConfig(**{**asdict(cfg), "replay": 0})
    return LatentReplay(net, cut, cfg, device, seed)


# =====================================================================
# 自我測試（不需要資料）
# =====================================================================


def selftest():
    torch.manual_seed(0)
    # reservoir：容量內全收；超過後是均勻樣本
    buf = ReservoirBuffer(100, (2,), seed=0)
    buf.add(torch.zeros(50, 2), torch.zeros(50, dtype=torch.long))
    assert len(buf) == 50
    for k in range(1, 20):
        buf.add(torch.zeros(50, 2), torch.full((50,), k, dtype=torch.long))
    counts = buf.class_counts()
    assert len(buf) == 100 and buf.seen == 1000 and max(counts.values()) <= 15, counts
    z, y = buf.sample(30)
    assert z.shape == (30, 2) and len(set(y.tolist())) > 5
    print(f"✓ reservoir buffer：容量 100、看過 1000 筆後 20 類各約 5 筆（最多 {max(counts.values())}）")

    # SLDA：逐筆更新 = 一次算出的平均和共變異數
    d, k = 8, 5
    centers = torch.randn(k, d) * 3
    def make(n):
        c = torch.randint(0, k, (n,))
        return centers[c] + torch.randn(n, d), c * 10  # 標籤不連續（0, 10, …）
    net = SubnetViT(d, [2.0], [1], num_classes=NUM_CLASSES)
    s1 = SLDA(net, "cpu"); s2 = SLDA(net, "cpu")
    x, y = make(300)
    s1.fit_initial(x[:100], y[:100]); s1.learn(x[100:], y[100:])
    s2.fit_initial(x, y)
    assert torch.allclose(s1.mu, s2.mu, atol=1e-6) and torch.allclose(s1.sigma, s2.sigma, atol=1e-6)
    xt, yt = make(300)
    acc = (s1.predict(xt) == yt).float().mean().item()
    assert acc > 0.95, acc
    print(f"✓ SLDA：逐筆更新和一次計算一致，合成資料準確率 {acc * 100:.0f}%")

    # Latent replay：在合成 latent 上學得起來，且 replay 讓舊類別不會全忘
    def task_data(classes, n, dim=32, tokens=5):
        c = torch.tensor(classes)[torch.randint(0, len(classes), (n,))]
        base = torch.zeros(NUM_CLASSES, dim)
        base[:, :] = torch.randn(NUM_CLASSES, dim, generator=torch.Generator().manual_seed(1)) * 2
        return base[c][:, None, :].expand(n, tokens, dim) + 0.5 * torch.randn(n, tokens, dim), c

    results = {}
    for replay in (300, 0):
        torch.manual_seed(0)
        net = SubnetViT(32, [2.0] * 3, [1] * 3, img_size=32, patch_size=16, num_classes=NUM_CLASSES)
        cfg = LearnConfig(replay=replay, buffer=500, lr=0.05, init_epochs=10)
        lr = LatentReplay(net, 1, cfg, "cpu")
        z0, y0 = task_data([0, 1, 2, 3, 4], 500)
        lr.fit_initial(z0, y0)
        for t in range(5):
            z, y = task_data([5 + t], 60)
            lr.learn(z, y)
        zt, yt = task_data([0, 1, 2, 3, 4], 500)
        results[replay] = (lr.predict(zt) == yt).float().mean().item()
    assert results[300] > results[0] + 0.2, results
    print(f"✓ latent replay：學完 5 個新類別後舊類別準確率 replay {results[300] * 100:.0f}% 對 naive {results[0] * 100:.0f}%")

    # 指標
    pts = [EvalPoint(0, 0.5, 1.0, [1.0, 0.0] + [float("nan")] * 48, 0, 1),
           EvalPoint(1, 0.6, 0.7, [0.6, 0.8] + [float("nan")] * 48, 0, 2)]
    s = summarize(pts, [0, 1])
    # 物件 0：1.0 → 0.6，忘了 0.4；物件 1 在第一個評估點還沒看過（0.0 不算），沒有歷史
    assert abs(s["forgetting"] - 0.4) < 1e-9 and abs(s["avg_acc"] - 0.55) < 1e-9, s
    print("✓ 指標：average acc、forgetting 計算正確")


def main():
    ap = argparse.ArgumentParser(description="持續學習核心：latent replay / naive / SLDA 在 CORe50 NICv2 上")
    ap.add_argument("--method", choices=["replay", "naive", "slda"], default="replay")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--subnet", help="export_subnet.py 匯出的 .pth")
    src.add_argument("--official", choices=list(OFFICIAL), help="直接從 supernet 匯出官方子網路（預設 S）")
    ap.add_argument("--cut", type=int, default=11, help="ℓ：第 1..ℓ 層凍結")
    ap.add_argument("--scenario", default="NIC_v2_391")
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--batches", type=int, help="只跑到第幾批（預設全部）")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--full-test", action="store_true", help="用完整測試集（44972 張）；預設精簡版 2249 張")
    ap.add_argument("--lr", type=float, default=LearnConfig.lr)
    ap.add_argument("--replay", type=int, default=LearnConfig.replay)
    ap.add_argument("--buffer", type=int, default=LearnConfig.buffer)
    ap.add_argument("--init-epochs", type=int, default=LearnConfig.init_epochs)
    ap.add_argument("--batch", type=int, default=LearnConfig.batch, help="Learn mode 的 mini-batch（舊做法 128）")
    ap.add_argument("--buffer-fp16", action=argparse.BooleanOptionalAction, default=LearnConfig.buffer_fp16,
                    help="buffer 存 FP16（第 12 項；舊做法 --no-buffer-fp16）")
    ap.add_argument("--concat", action=argparse.BooleanOptionalAction, default=LearnConfig.concat,
                    help="新舊 latent 合併成一個大張量（舊做法；預設 --no-concat）")
    ap.add_argument("--ckpt", type=int, default=0, help="可訓練段前 k 個 block 做 checkpoint")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "output", "cl"))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    from src.core50 import NICv2

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    net = build_net(args.subnet, args.official or "S", args.seed)
    assert 0 < args.cut < net.depth, f"ℓ 要介於 1 和 {net.depth - 1}"
    net.set_checkpoint(args.ckpt)
    cfg = LearnConfig(lr=args.lr, replay=args.replay, buffer=args.buffer, init_epochs=args.init_epochs,
                      batch=args.batch, buffer_fp16=args.buffer_fp16, concat=args.concat)
    learner = make_learner(args.method, net, args.cut, cfg, device, args.seed)
    sc = NICv2(scenario=args.scenario, run=args.run)
    test = sc.test(reduced=not args.full_test)
    buf = getattr(learner, "buffer", None)
    print(f"{args.method}：{net.depth} 層、embed {net.config['embed_dim']}、ℓ={learner.cut}，裝置 {device}；"
          f"測試 {len(test)} 張" + (f"；buffer {buf.capacity} 筆（{buf.nbytes / 2**20:.0f} MiB）" if buf else ""))

    res = run_stream(learner, sc, test, cfg, args.batches, args.eval_every)
    s = res.summary
    print(f"final acc {s['final_acc'] * 100:.1f}%  avg acc {s['avg_acc'] * 100:.1f}%  "
          f"forgetting {s['forgetting'] * 100:.1f}  看過 {s['objects_seen']} 個物件；"
          f"第 0 批 {res.init_s:.0f} s，總共 {res.total_s:.0f} s")

    os.makedirs(args.out_dir, exist_ok=True)
    # 檔名帶 ℓ、lr、seed 和 pid：同一秒平行結束的實驗（例如 Nano5 lr 掃描）才不會互相覆蓋
    path = os.path.join(args.out_dir, time.strftime("%Y%m%d-%H%M%S") +
                        f"_{args.method}-l{learner.cut}-lr{args.lr:g}-s{args.seed}-{os.getpid()}.json")
    with open(path, "w") as f:
        json.dump({"args": vars(args), "device": str(device), "train_fix": TRAIN_FIX, **res.to_dict()}, f, ensure_ascii=False, indent=1)
    print(f"結果：{path}")


if __name__ == "__main__":
    main()
