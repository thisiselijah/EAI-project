"""
nas.py：整合 remat 的演化搜尋（base paper 式 3 + Algorithm 1）。

從 AutoFormer 的 tiny / small / base 三個 supernet 合併成的候選池裡，
搜尋子網路和切層 ℓ，目標是 max Acc / T_train，限制 M ≤ 預算（預設 1 GiB）。

每個候選的評估（Algorithm 1，用成本模型估計，不上 Pi）：
  1. 估 M（Learn mode：第 1..ℓ 層凍結，第 ℓ+1..L 層 + 分類頭可訓練，batch 64、buffer FP16、不合併；第 12 項）
  2. M > 預算就套用 remat，重新估 M 和 T_train；remat 也壓不進去就淘汰
  3. Learn mode 學一個新物件的時間 T_learn > 上限（預設 60 s）就淘汰
  4. 剩下的才算代理準確率（最貴的一步），fitness = Acc / T_train（--fitness acc_per_time，預設，同 base paper）
     或 Acc（--fitness acc：在記憶體和時間限制內準確率最高，不再偏好快的）

時間限制：不用 base paper 的 T_limit（同一個 ℓ 下 DeiT-S 加 remat 的每批時間）。
候選有 12–16 層，同一個 ℓ 的可訓練層數不同，用 12 層的 DeiT-S 當上限對較深的候選不公平；
改用專案本身的需求「每個新物件約 1 分鐘內學會」，對所有候選一致，也不用另外量 DeiT-S。
  T_learn = 凍結段前向（新影格）+ 訓練步數 × T_train
  新影格 = 300 張 × 20%（時間降採樣）= 60 張；每次訓練 60 張新 latent + 300 筆舊 latent，
  mini-batch 64、2 epochs → 2 × ceil(360 / 64) = 12 步（第 12 項之前是 batch 128、6 步）

演化流程照 Cream/AutoFormer/evolution.py：
  初始族群 = 官方 AutoFormer-T / -S / -B（各搭配每個 ℓ）+ 隨機子網路，
  每代取 top-k，產生突變和交配的子代，不足的用隨機補滿；交配和突變只在同一個 supernet 內做。

---------------------------------------------------------------------
目前是骨架：成本模型和代理準確率都可以替換，暫時用佔位版本。
  AnalyticCost   記憶體用 utils.memory.MemoryModel（第 9 項：activation 係數在 Mac 上擬合、
                 fragmentation 用 Pi 實測擬合，RSS 誤差約 +1–3%）；時間讀樹莓派的 block 查找表（第 10 項，batch 64，teenSpirit 2026-12-12 量；
                 查不到的 block 或 batch 不是 64 才退回 FLOPs 估計）。remat 用 block 層級的 checkpoint（2026-12-08 決定，
                 Rockmate 暫緩），可訓練段前 k 個 block，和 SubnetViT.set_checkpoint(k) 同一個定義。
  準確率         預設用 src/proxy.py 的 CORe50Proxy（縮小版 NICv2：第 0 批 + 平均分布的 20 批、
                 精簡測試集、1 個 seed，latent 依前綴快取）；--accuracy fake 改用 FakeAccuracy
                 （**假的**，只測流程，--selftest 也用它）。
之後要換成：Pi 上實測的 remat 倍率（Rockmate：S ℓ 9 ×1.23、ℓ 6 ×1.31；checkpoint 每個 k）；記憶體公式要用 `utils.memory --calibrate` 在 Pi 上多量幾個子網路；代理準確率的排名要用第 8 項（Kendall τ）驗證。

用法（在 EAI-project 根目錄）：
  uv run python -m src.nas --selftest            # 檢查參數量公式、官方設定、搜尋流程
  uv run python -m src.nas                       # 完整搜尋（20 代），準確率用 CORe50 代理
  uv run python -m src.nas --accuracy fake --generations 3 --population 20   # 只測流程（幾秒）
  uv run python -m src.nas --generations 3 --population 10 --proxy-batches 10   # 小規模真的搜尋

輸出：output/nas/<時間>.json（設定、每代統計、所有評估過的候選、top-k、Pareto 前緣）。
genome 的 "config" 欄位和 autoformer_cl/export_subnet.py --config 的 JSON 格式相同。
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import random
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Tuple

MiB = 1024**2
GiB = 1024**3

# =====================================================================
# 搜尋空間
# =====================================================================

HEAD_DIM = 64  # AutoFormer change_qkv：每個 head 固定 64 維
MAX_REL = 14  # 相對位置編碼的最大距離
PATCH = 16
IMG_SIZE = 128
N_TOKENS = (IMG_SIZE // PATCH) ** 2 + 1  # 65（含 cls token）
NUM_CLASSES = 50  # CORe50

# Cream/AutoFormer/experiments/supernet/supernet-{T,S,B}.yaml 的 SEARCH_SPACE
SEARCH_SPACE = {
    "tiny": dict(embed=(192, 216, 240), mlp=(3.5, 4.0), heads=(3, 4), depth=(12, 13, 14)),
    "small": dict(embed=(320, 384, 448), mlp=(3.0, 3.5, 4.0), heads=(5, 6, 7), depth=(12, 13, 14)),
    "base": dict(embed=(528, 576, 624), mlp=(3.0, 3.5, 4.0), heads=(9, 10), depth=(14, 15, 16)),
}
CUTS = (6, 9, 11)  # 切層 ℓ 的候選


@dataclass(frozen=True)
class Genome:
    """一個候選：哪個 supernet、子網路結構、切層 ℓ（第 1..ℓ 層凍結）"""

    supernet: str
    embed: int  # AutoFormer 子網路每層 embed 相同
    mlp: Tuple[float, ...]  # 每層的 mlp ratio，長度 = depth
    heads: Tuple[int, ...]  # 每層的 head 數，長度 = depth
    cut: int

    @property
    def depth(self) -> int:
        return len(self.mlp)

    def key(self) -> str:
        mlp = ",".join(f"{r:g}" for r in self.mlp)
        heads = ",".join(map(str, self.heads))
        return f"{self.supernet}|e{self.embed}|l{self.cut}|m{mlp}|h{heads}"

    def config(self) -> dict:
        """autoformer_cl/export_subnet.py --config 的格式"""
        return {
            "embed_dim": [self.embed] * self.depth,
            "mlp_ratio": list(self.mlp),
            "num_heads": list(self.heads),
            "layer_num": self.depth,
        }

    def to_dict(self) -> dict:
        return {"supernet": self.supernet, "cut": self.cut, "config": self.config()}


def is_valid(g: Genome, cuts: Sequence[int] = CUTS) -> bool:
    s = SEARCH_SPACE.get(g.supernet)
    return (
        s is not None
        and g.embed in s["embed"]
        and g.depth in s["depth"]
        and len(g.heads) == g.depth
        and all(r in s["mlp"] for r in g.mlp)
        and all(h in s["heads"] for h in g.heads)
        and g.cut in cuts
        and g.cut < g.depth  # 至少留一層可訓練
    )


# 官方子網路：Cream/AutoFormer/experiments/subnet/AutoFormer-{T,S,B}.yaml 的 RETRAIN
# 注意：AutoFormer-T 有幾層 mlp ratio 是 3.0，不在 tiny 的 SEARCH_SPACE（3.5、4.0）裡，
# 但仍在 supernet 的範圍內（super mlp 4.0），所以官方子網路只檢查 within_supernet()，
# 由它們產生的子代則要完全符合 SEARCH_SPACE。
SUPER = {"tiny": dict(embed=256, mlp=4.0, heads=4, depth=14), "small": dict(embed=448, mlp=4.0, heads=7, depth=14),
         "base": dict(embed=640, mlp=4.0, heads=10, depth=16)}


def within_supernet(g: Genome, cuts: Sequence[int] = CUTS) -> bool:
    """權重切得出來（不超過 supernet 的最大尺寸），且 ℓ 合法"""
    s = SUPER.get(g.supernet)
    return (
        s is not None
        and g.embed <= s["embed"]
        and g.depth <= s["depth"]
        and len(g.heads) == g.depth
        and all(0 < r <= s["mlp"] for r in g.mlp)
        and all(0 < h <= s["heads"] for h in g.heads)
        and g.cut in cuts
        and g.cut < g.depth
    )


OFFICIAL = {
    "AutoFormer-T": dict(
        supernet="tiny", embed=192,
        mlp=(3.5, 3.5, 3.0, 3.5, 3.0, 3.0, 4.0, 4.0, 3.5, 4.0, 3.5, 4.0, 3.5),
        heads=(3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 3, 3)),
    "AutoFormer-S": dict(
        supernet="small", embed=384,
        mlp=(3.0, 3.5, 3.0, 3.5, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 3.5, 4.0),
        heads=(6, 6, 5, 7, 5, 5, 5, 6, 6, 7, 7, 6, 7)),
    "AutoFormer-B": dict(
        supernet="base", embed=576,
        mlp=(3.5, 3.5, 4.0, 3.5, 4.0, 3.5, 3.5, 3.0, 4.0, 4.0, 3.0, 4.0, 3.0, 3.5),
        heads=(9, 9, 9, 9, 9, 10, 9, 9, 10, 9, 10, 9, 9, 10)),
}


def official_genomes(cuts: Sequence[int] = CUTS) -> List[Genome]:
    return [Genome(cut=c, **cfg) for cfg in OFFICIAL.values() for c in cuts]



@dataclass(frozen=True)
class LearnMode:
    """Learn mode 學一個新物件的設定（TODO.md 的「Learn mode」）"""

    frames: int = 300  # 一個新物件的影格數（NICv2 每批約 300 張）
    keep: float = 0.2  # 時間降採樣只留 20%
    replay: int = 300  # 每次從 buffer 抽的舊 latent
    batch: int = 64  # 第 12 項（2026-12-10）：128 → 64
    epochs: int = 2
    limit_s: float = 60.0  # 每個新物件要在這個時間內學會

    @property
    def new_images(self) -> int:
        return round(self.frames * self.keep)

    @property
    def steps(self) -> int:
        return self.epochs * math.ceil((self.new_images + self.replay) / self.batch)

    def learn_s(self, train_s: float, frozen_s_per_image: float) -> float:
        return self.new_images * frozen_s_per_image + self.steps * train_s


# =====================================================================
# 參數量（和 perf.Block / PatchEmbed / Head 的結構一致，--selftest 會檢查）
# =====================================================================


def block_params(embed: int, mlp: float, heads: int) -> int:
    inner = heads * HEAD_DIM
    hidden = int(embed * mlp)
    return (
        2 * embed  # norm1
        + embed * 3 * inner + 3 * inner  # qkv
        + inner * embed + embed  # proj
        + 4 * (2 * MAX_REL + 2) * HEAD_DIM  # K / V 相對位置編碼（各有垂直、水平兩張表）
        + 2 * embed  # norm2
        + embed * hidden + hidden  # fc1
        + hidden * embed + embed  # fc2
    )


def patch_embed_params(embed: int) -> int:
    return 3 * PATCH * PATCH * embed + embed + embed + N_TOKENS * embed  # conv + cls + pos


def head_params(embed: int, num_classes: int = NUM_CLASSES) -> int:
    return 2 * embed + embed * num_classes + num_classes


def frozen_params(g: Genome) -> int:
    return patch_embed_params(g.embed) + sum(
        block_params(g.embed, r, h) for r, h in zip(g.mlp[: g.cut], g.heads[: g.cut])
    )


def plastic_params(g: Genome) -> int:
    return head_params(g.embed) + sum(
        block_params(g.embed, r, h) for r, h in zip(g.mlp[g.cut:], g.heads[g.cut:])
    )


# =====================================================================
# 成本模型和代理準確率的介面
# =====================================================================


@dataclass
class Cost:
    """一個候選在 Learn mode 下的成本"""

    memory_bytes: int  # 整個 process 的峰值（要 ≤ 預算）
    train_s: float  # 訓練一步（一個 mini-batch，預設 64）的時間 T_train
    frozen_s_per_image: float = 0.0  # 凍結段（patch embedding + 第 1..ℓ 層）每張影像的前向時間
    remat: Optional[dict] = None  # 有套用 remat 時的排程摘要
    breakdown: Dict[str, int] = field(default_factory=dict)


class CostModel(Protocol):
    def cost(self, g: Genome) -> Cost:
        """不做 remat 的記憶體和時間"""

    def remat(self, g: Genome, budget_bytes: int) -> Optional[Cost]:
        """套用 remat 壓進預算後的記憶體和時間；壓不進去回傳 None"""


AccuracyProxy = Callable[[Genome], float]


# =====================================================================
# 佔位版本（之後換成 Pi 實測的查找表和 CORe50 代理準確率）
# =====================================================================


DEFAULT_LUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "output", "block_lut", "caatlab_20261212-172306.csv")


class BlockLUT:
    """
    樹莓派 4 上量的 block 時間查找表（`utils/perf.py`，REPORT.md §10）。
      block       (embed, mlp, heads) → 訓練一步（前向 + 反向）、SGD、凍結段前向（batch fwd_batch）
      patch_embed embed → 前向（batch fwd_batch）
      head        embed → 訓練一步、SGD
    時間是中位數，單位秒；表裡的 batch（64）和 fwd_batch（60）記在 batch / fwd_batch。
    """

    def __init__(self, path: str = DEFAULT_LUT):
        import csv

        self.path = path
        self.block: Dict[Tuple[int, float, int], dict] = {}
        self.patch: Dict[int, float] = {}
        self.head: Dict[int, dict] = {}
        self.batch = self.fwd_batch = None
        with open(path) as f:
            for r in csv.DictReader(f):
                e = int(r["embed"])
                ms = lambda k: float(r[k]) / 1000 if r[k] else None  # noqa: E731
                if r["kind"] == "block":
                    self.block[(e, float(r["mlp_ratio"]), int(r["heads"]))] = {
                        "train": ms("train_ms"), "sgd": ms("sgd_ms"), "fwd": ms("fwd_nograd_ms")}
                    self.batch = int(r["batch"])
                elif r["kind"] == "patch_embed":
                    self.patch[e] = ms("fwd_nograd_ms")
                    self.fwd_batch = int(r["batch"])
                elif r["kind"] == "head":
                    self.head[e] = {"train": ms("train_ms"), "sgd": ms("sgd_ms")}

    def covers(self, g: "Genome") -> bool:
        return (g.embed in self.patch and g.embed in self.head
                and all((g.embed, float(r), h) in self.block for r, h in zip(g.mlp, g.heads)))


@dataclass
class AnalyticCost:
    """
    成本模型：記憶體用 utils.memory.MemoryModel（第 9 項），時間讀樹莓派的 block 查找表（第 10 項）。

    記憶體 = runtime + 凍結段權重 + 可訓練段（參數、梯度、momentum）+ replay buffer + Learn mode 資料
             + 訓練步峰值（activation + backward 暫存）+ glibc fragmentation（a + b × 訓練步峰值）
      activation 係數在 Mac 上量 63 種 block 擬合；fragmentation 用 REPORT.md §7–8 的 Pi 實測擬合。
      和 Pi 實測比：整個 process 的 RSS 誤差 +1.3–3.1%（AutoFormer-S，ℓ = 11 / 9 / 6，k = 0 / 1）。
    時間   = 查找表（lut，預設 DEFAULT_LUT）：
               T_train = Σ 可訓練 block（訓練一步 + SGD）+ 分類頭（訓練一步 + SGD）
               凍結段每張 = （patch embedding + Σ 第 1..ℓ 個 block 的前向）÷ 表裡的前向 batch（60）
             和樹莓派直接量的比（AutoFormer-S，REPORT.md §10）：每步 +2–3%、凍結段 −5–7%。
             查不到（block 不在表裡、batch 和表不同、lut=None）就退回 FLOPs ÷ 有效 GFLOPS（約 20，
             用 S ℓ=11 一個點推的；對 S 準，對 tiny 低估約 2 倍）。
    remat  = 可訓練段前 k 個 block 做 checkpoint，取最小的 k 讓記憶體壓進預算；
             時間 × (1 + recompute_overhead × 這 k 個 block 占可訓練段時間的比例)
             （checkpoint 全部 block 約 1.15 倍，REPORT.md §6）。
             remat_time="rockmate"：能不能壓進預算仍用上面的 checkpoint 記憶體估計（和 Pi 上 Rockmate 實測的
             VmHWM 差 < 5 MiB），時間改成「不 remat 的 T_train × Pi 上 Rockmate 實測倍率」
             （output/learn_rockmate/ratio_l{6,9}.json：ℓ 6 ×1.315、ℓ 9 ×1.229，其他 ℓ 線性內插／外插，最小 1）。
             checkpoint 估計比 Rockmate 實測低 10–15%（S-l9 124 對 137 s、S-l6 214 對 251 s）。
    """

    batch: int = 64  # 第 12 項（2026-12-10）：128 → 64
    buffer_size: int = 1500  # replay buffer 的 latent 筆數
    gflops: float = 20.0
    recompute_overhead: float = 0.15  # checkpoint 全部可訓練 block 時多出的時間比例
    memory: "object" = None  # utils.memory.MemoryModel；None = 用 batch / buffer_size 建預設的
    buffer_fp16: bool = True  # 第 12 項的省記憶體選項，和 src.cl.LearnConfig 同名
    concat: bool = False
    lut: Optional[str] = DEFAULT_LUT  # block 時間查找表；None = 用 FLOPs 估計
    remat_time: str = "checkpoint"  # remat 的時間：checkpoint 估計，或 rockmate（Pi 實測倍率）
    rockmate_ratio: Tuple[Tuple[int, float], ...] = ((6, 1.315), (9, 1.229))  # (ℓ, 每步時間倍率)，AutoFormer-S

    def __post_init__(self):
        self._lut = None
        if self.lut and os.path.exists(self.lut):
            t = BlockLUT(self.lut)
            if t.batch == self.batch:
                self._lut = t
        self.fallback = 0  # 查不到、退回 FLOPs 估計的候選數
        if self.memory is None:
            from utils.memory import MemoryModel

            self.memory = MemoryModel(batch=self.batch, buffer_size=self.buffer_size,
                                      buffer_fp16=self.buffer_fp16, concat=self.concat)

    def block_fwd_flops(self, embed: int, mlp: float, heads: int, batch: Optional[int] = None) -> float:
        inner, hidden, n = heads * HEAD_DIM, int(embed * mlp), N_TOKENS
        linear = 2 * n * (embed * 3 * inner + inner * embed + 2 * embed * hidden)
        attn = 2 * n * n * inner * 2 * 2  # qk、av，加上 K / V 的相對位置項
        return (self.batch if batch is None else batch) * (linear + attn)

    @property
    def time_source(self) -> str:
        return f"樹莓派 block 查找表（{os.path.basename(self._lut.path)}，batch {self._lut.batch}）" if self._lut \
            else f"FLOPs ÷ {self.gflops:g} GFLOPS（未校正）"

    def _use_lut(self, g: Genome) -> bool:
        if self._lut is not None and self._lut.covers(g):
            return True
        self.fallback += 1
        return False

    def _block_times(self, g: Genome) -> List[float]:
        """可訓練段每個 block 訓練一步的時間（秒），最後一個是分類頭"""
        if self._use_lut(g):
            t = self._lut
            rows = [t.block[(g.embed, float(r), h)] for r, h in self._blocks(g)]
            head = t.head[g.embed]
            return [b["train"] + b["sgd"] for b in rows] + [head["train"] + head["sgd"]]
        return [3 * self.block_fwd_flops(g.embed, r, h) / (self.gflops * 1e9) for r, h in self._blocks(g)] + [0.0]

    def frozen_s_per_image(self, g: Genome) -> float:
        if self._lut is not None and self._lut.covers(g):
            t = self._lut
            fwd = t.patch[g.embed] + sum(t.block[(g.embed, float(r), h)]["fwd"] for r, h in zip(g.mlp[: g.cut], g.heads[: g.cut]))
            return fwd / t.fwd_batch
        patch = 2 * (N_TOKENS - 1) * 3 * PATCH * PATCH * g.embed
        blocks = sum(self.block_fwd_flops(g.embed, r, h, batch=1) for r, h in zip(g.mlp[: g.cut], g.heads[: g.cut]))
        return (patch + blocks) / (self.gflops * 1e9)

    def _blocks(self, g: Genome):
        return list(zip(g.mlp[g.cut:], g.heads[g.cut:]))

    # ---- CostModel ----
    def _cost(self, g: Genome, n_ckpt: int) -> Cost:
        breakdown = {k: int(v) for k, v in self.memory.breakdown(g, n_ckpt).items()}
        times = self._block_times(g)
        train = sum(times)
        if n_ckpt:
            share = sum(times[:n_ckpt]) / train
            train *= 1 + self.recompute_overhead * share
        return Cost(sum(breakdown.values()), train, self.frozen_s_per_image(g), breakdown=breakdown)

    def cost(self, g: Genome) -> Cost:
        return self._cost(g, 0)

    def rockmate_factor(self, cut: int) -> float:
        (l0, r0), (l1, r1) = self.rockmate_ratio
        return max(1.0, r0 + (r1 - r0) * (cut - l0) / (l1 - l0))

    def remat(self, g: Genome, budget_bytes: int) -> Optional[Cost]:
        for k in range(1, len(self._blocks(g)) + 1):
            c = self._cost(g, k)
            if c.memory_bytes <= budget_bytes:
                if self.remat_time == "rockmate":
                    r = self.rockmate_factor(g.cut)
                    c.train_s = self._cost(g, 0).train_s * r
                    c.remat = {"method": "rockmate", "blocks": k, "ratio": round(r, 3)}
                else:
                    c.remat = {"method": "checkpoint", "blocks": k}
                return c
        return None


class FakeAccuracy:
    """
    **假的**代理準確率，只為了讓搜尋流程跑通，數字沒有意義。
    參數量越多、可訓練層越多越高，加上由 genome 決定的固定雜訊（同一個 genome 每次結果相同）。
    """

    def __call__(self, g: Genome) -> float:
        total = frozen_params(g) + plastic_params(g)
        seed = int(hashlib.sha256(g.key().encode()).hexdigest()[:8], 16)
        noise = random.Random(seed).gauss(0, 0.01)
        acc = 0.55 + 0.06 * math.log2(total / 5e6) + 0.015 * (g.depth - g.cut) + noise
        return min(max(acc, 0.0), 1.0)


# =====================================================================
# Algorithm 1：評估一個候選
# =====================================================================


@dataclass
class Evaluation:
    genome: Genome
    feasible: bool
    reason: str  # ok / memory / time
    memory_bytes: int
    train_s: float
    learn_s: float  # 學一個新物件的時間 T_learn
    remat: Optional[dict] = None
    acc: Optional[float] = None
    fitness: Optional[float] = None
    breakdown: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["genome"] = self.genome.to_dict()
        d["key"] = self.genome.key()
        d["memory_mib"] = round(self.memory_bytes / MiB, 1)
        d["breakdown"] = {k: round(v / MiB, 1) for k, v in self.breakdown.items()}
        del d["memory_bytes"]
        return d


FITNESS = {"acc_per_time": "Acc/T", "acc": "Acc"}  # --fitness 的選項 → 顯示名稱


class Evaluator:
    """Algorithm 1；結果依 genome 快取，代理準確率只對通過限制的候選算"""

    def __init__(self, cost: CostModel, accuracy: AccuracyProxy, budget_bytes: int,
                 learn: LearnMode = LearnMode(), fitness: str = "acc_per_time"):
        if fitness not in FITNESS:
            raise ValueError(f"fitness 要是 {list(FITNESS)} 之一")
        self.cost_model, self.accuracy, self.budget, self.learn = cost, accuracy, budget_bytes, learn
        self.fitness = fitness
        self.cache: Dict[Genome, Evaluation] = {}

    def __call__(self, g: Genome) -> Evaluation:
        if g not in self.cache:
            self.cache[g] = self._evaluate(g)
        return self.cache[g]

    def _evaluate(self, g: Genome) -> Evaluation:
        learn_s = lambda c: self.learn.learn_s(c.train_s, c.frozen_s_per_image)  # noqa: E731
        c = self.cost_model.cost(g)  # 1. 估 M
        if c.memory_bytes > self.budget:  # 2. 超過預算就 remat
            r = self.cost_model.remat(g, self.budget)
            if r is None:
                return Evaluation(g, False, "memory", c.memory_bytes, c.train_s, learn_s(c), breakdown=c.breakdown)
            c = r
        if learn_s(c) > self.learn.limit_s:  # 3. 學一個新物件超過時間上限就淘汰
            return Evaluation(g, False, "time", c.memory_bytes, c.train_s, learn_s(c), c.remat, breakdown=c.breakdown)
        acc = self.accuracy(g)  # 4. 代理準確率
        return Evaluation(g, True, "ok", c.memory_bytes, c.train_s, learn_s(c), c.remat,
                          acc=acc, fitness=acc / c.train_s if self.fitness == "acc_per_time" else acc,
                          breakdown=c.breakdown)


# =====================================================================
# 演化搜尋
# =====================================================================


@dataclass
class SearchConfig:
    generations: int = 20
    population: int = 50
    select: int = 10  # 每代保留的 top-k，子代從這裡產生
    mutation: int = 25
    crossover: int = 25
    m_prob: float = 0.2  # 每層 mlp / heads 突變的機率
    s_prob: float = 0.4  # depth、embed、ℓ 突變的機率
    max_tries: int = 1000  # 產生合法且可行候選的嘗試上限（每批）
    cuts: Tuple[int, ...] = CUTS
    seed: int = 0


class Search:
    def __init__(self, evaluator: Evaluator, cfg: SearchConfig, log: Callable[[str], None] = print):
        self.ev, self.cfg, self.log = evaluator, cfg, log
        self.rng = random.Random(cfg.seed)
        self.top: List[Genome] = []
        self.history: List[dict] = []

    # ---- 產生候選 ----
    def random_genome(self) -> Genome:
        rng = self.rng
        sn = rng.choice(sorted(SEARCH_SPACE))
        s = SEARCH_SPACE[sn]
        depth = rng.choice(s["depth"])
        return Genome(
            supernet=sn,
            embed=rng.choice(s["embed"]),
            mlp=tuple(rng.choice(s["mlp"]) for _ in range(depth)),
            heads=tuple(rng.choice(s["heads"]) for _ in range(depth)),
            cut=rng.choice([c for c in self.cfg.cuts if c < depth]),
        )

    def mutate(self, g: Genome) -> Genome:
        rng, c = self.rng, self.cfg
        s = SEARCH_SPACE[g.supernet]
        mlp, heads = list(g.mlp), list(g.heads)
        if rng.random() < c.s_prob:  # depth：截短或補上隨機的層
            d = rng.choice(s["depth"])
            mlp = (mlp + [rng.choice(s["mlp"]) for _ in range(d)])[:d]
            heads = (heads + [rng.choice(s["heads"]) for _ in range(d)])[:d]
        mlp = [rng.choice(s["mlp"]) if rng.random() < c.m_prob else r for r in mlp]
        heads = [rng.choice(s["heads"]) if rng.random() < c.m_prob else h for h in heads]
        embed = rng.choice(s["embed"]) if rng.random() < c.s_prob else g.embed
        cut = rng.choice(c.cuts) if rng.random() < c.s_prob else g.cut
        return Genome(g.supernet, embed, tuple(mlp), tuple(heads), cut)

    def crossover(self, a: Genome, b: Genome) -> Genome:
        """逐個基因從兩個親代隨機取；兩者要同一個 supernet、同樣的 depth"""
        pick = lambda x, y: self.rng.choice((x, y))  # noqa: E731
        return Genome(
            a.supernet,
            pick(a.embed, b.embed),
            tuple(map(pick, a.mlp, b.mlp)),
            tuple(map(pick, a.heads, b.heads)),
            pick(a.cut, b.cut),
        )

    def _collect(self, make: Callable[[], Optional[Genome]], n: int, seen: set) -> List[Genome]:
        """產生 n 個合法、可行、還沒出現過的候選（不可行的也會記進快取）"""
        out: List[Genome] = []
        for _ in range(self.cfg.max_tries):
            if len(out) >= n:
                break
            g = make()
            if g is None or g in seen or not is_valid(g, self.cfg.cuts):
                continue
            seen.add(g)
            if self.ev(g).feasible:
                out.append(g)
        return out

    def _mutation_child(self) -> Optional[Genome]:
        return self.mutate(self.rng.choice(self.top)) if self.top else None

    def _crossover_child(self) -> Optional[Genome]:
        if len(self.top) < 2:
            return None
        a = self.rng.choice(self.top)
        mates = [b for b in self.top if b is not a and b.supernet == a.supernet and b.depth == a.depth]
        return self.crossover(a, self.rng.choice(mates)) if mates else None

    # ---- 主迴圈 ----
    def run(self) -> List[Evaluation]:
        c = self.cfg
        seen: set = set()
        refs = [g for g in official_genomes(c.cuts) if within_supernet(g, c.cuts)]
        for g in refs:
            seen.add(g)
        population = [g for g in refs if self.ev(g).feasible]
        population += self._collect(self.random_genome, c.population - len(population), seen)

        for gen in range(c.generations):
            ranked = sorted(
                {*self.top, *population}, key=lambda g: self.ev(g).fitness, reverse=True
            )
            self.top = ranked[: c.select]
            self._log_generation(gen)

            children = self._collect(self._mutation_child, c.mutation, seen)
            children += self._collect(self._crossover_child, c.crossover, seen)
            children += self._collect(self.random_genome, c.population - len(children), seen)
            population = children

        ranked = sorted({*self.top, *population}, key=lambda g: self.ev(g).fitness, reverse=True)
        self.top = ranked[: c.select]
        self._log_generation(c.generations)
        return [self.ev(g) for g in self.top]

    def _log_generation(self, gen: int):
        evals = list(self.ev.cache.values())
        reasons = {r: sum(e.reason == r for e in evals) for r in ("ok", "memory", "time")}
        best = self.ev(self.top[0]) if self.top else None
        stats = {"generation": gen, "evaluated": len(evals), **reasons}
        if best:
            stats.update(best_fitness=best.fitness, best_acc=best.acc, best_train_s=best.train_s,
                         best_key=best.genome.key())
        self.history.append(stats)
        msg = f"[gen {gen:>2}] 評估 {len(evals):>4}（可行 {reasons['ok']}，記憶體淘汰 {reasons['memory']}，時間淘汰 {reasons['time']}）"
        if best:
            msg += f"  最佳 {FITNESS[self.ev.fitness]} = {best.fitness:.4f}（acc {best.acc:.3f}，T {best.train_s:.2f} s，{best.genome.supernet} ℓ={best.genome.cut}）"
        self.log(msg)


def pareto_front(evals: Sequence[Evaluation]) -> List[Evaluation]:
    """可行候選中，準確率越高、T_train 越低的非支配解（依 T_train 排序）"""
    ok = sorted((e for e in evals if e.feasible), key=lambda e: (e.train_s, -e.acc))
    front, best_acc = [], -1.0
    for e in ok:
        if e.acc > best_acc:
            front.append(e)
            best_acc = e.acc
    return front


# =====================================================================
# 自我檢查
# =====================================================================


def selftest():
    import torch

    from utils import perf

    # 1. 參數量公式和 perf.py 的獨立 block 一致
    for sn, s in SEARCH_SPACE.items():
        for e in s["embed"]:
            for r in s["mlp"]:
                for h in s["heads"]:
                    n = sum(p.numel() for p in perf.Block(e, r, h, N_TOKENS).parameters())
                    assert n == block_params(e, r, h), (sn, e, r, h, n, block_params(e, r, h))
        e = s["embed"][0]
        assert sum(p.numel() for p in perf.PatchEmbed(e, IMG_SIZE, PATCH).parameters()) == patch_embed_params(e)
        assert sum(p.numel() for p in perf.Head(e, NUM_CLASSES).parameters()) == head_params(e)
    print("✓ 參數量公式和 perf.Block / PatchEmbed / Head 一致（57 種 block）")

    # 2. 官方子網路和 yaml 一致、都在搜尋空間裡
    try:
        import yaml
    except ImportError:
        yaml = None
    root = os.path.join(os.path.dirname(__file__), "..", "Cream", "AutoFormer", "experiments", "subnet")
    for name, cfg in OFFICIAL.items():
        g = Genome(cut=CUTS[0], **cfg)
        assert within_supernet(g), name
        path = os.path.join(root, f"{name}.yaml")
        if yaml and os.path.exists(path):
            with open(path) as f:
                r = yaml.safe_load(f)["RETRAIN"]
            assert r["EMBED_DIM"] == g.embed and r["DEPTH"] == g.depth, name
            assert tuple(map(float, r["MLP_RATIO"])) == g.mlp and tuple(r["NUM_HEADS"]) == g.heads, name
    print("✓ 官方 AutoFormer-T / -S / -B 設定和 yaml 一致" if yaml else "✓ 官方設定合法（沒有 pyyaml，略過和 yaml 的比對）")

    # 3. 突變和交配只產生合法候選，且不跨 supernet
    s = Search(Evaluator(AnalyticCost(), FakeAccuracy(), GiB), SearchConfig(seed=0), log=lambda _: None)
    for _ in range(2000):
        a = s.random_genome()
        m = s.mutate(a)
        assert is_valid(a) and is_valid(m) and m.supernet == a.supernet
        b = Genome(a.supernet, a.embed, tuple(reversed(a.mlp)), tuple(reversed(a.heads)), a.cut)
        x = s.crossover(a, b)
        assert is_valid(x) and x.supernet == a.supernet
    print("✓ 隨機、突變、交配都只產生合法候選，且不跨 supernet")

    # 4. 小規模搜尋能跑完，Pareto 前緣是非支配的
    ev = Evaluator(AnalyticCost(), FakeAccuracy(), GiB)
    top = Search(ev, SearchConfig(generations=3, population=20, mutation=10, crossover=10, seed=0),
                 log=lambda _: None).run()
    assert top and all(e.feasible for e in top)
    front = pareto_front(list(ev.cache.values()))
    for e in front:
        assert not any(o.feasible and o.acc > e.acc and o.train_s < e.train_s for o in ev.cache.values())
    print(f"✓ 搜尋跑完：評估 {len(ev.cache)} 個，top-1 Acc/T = {top[0].fitness:.4f}，Pareto 前緣 {len(front)} 個")


# =====================================================================
# 命令列
# =====================================================================


def main():
    p = argparse.ArgumentParser(description="整合 remat 的演化 NAS（成本模型目前是佔位版本）")
    p.add_argument("--selftest", action="store_true", help="檢查參數量公式、官方設定和搜尋流程")
    p.add_argument("--generations", type=int, default=20)
    p.add_argument("--population", type=int, default=50)
    p.add_argument("--select", type=int, default=10, help="每代保留的 top-k")
    p.add_argument("--mutation", type=int, default=25)
    p.add_argument("--crossover", type=int, default=25)
    p.add_argument("--m-prob", type=float, default=0.2)
    p.add_argument("--s-prob", type=float, default=0.4)
    p.add_argument("--cuts", type=int, nargs="+", default=list(CUTS))
    p.add_argument("--budget-mib", type=float, default=1024, help="記憶體預算（整個 process）")
    p.add_argument("--batch", type=int, default=LearnMode.batch, help="Learn mode 的 mini-batch（第 12 項之前是 128）")
    p.add_argument("--buffer-fp16", action=argparse.BooleanOptionalAction, default=AnalyticCost.buffer_fp16,
                   help="buffer 存 FP16（第 12 項；舊做法 --no-buffer-fp16）")
    p.add_argument("--concat", action=argparse.BooleanOptionalAction, default=AnalyticCost.concat,
                   help="新舊 latent 合併成一個大張量（舊做法；預設 --no-concat）")
    p.add_argument("--learn-limit", type=float, default=60.0, help="學一個新物件的時間上限（秒）")
    p.add_argument("--fitness", choices=list(FITNESS), default="acc_per_time",
                   help="acc_per_time = Acc / T_train（base paper）；acc = 限制內準確率最高")
    p.add_argument("--remat-time", choices=["checkpoint", "rockmate"], default="checkpoint",
                   help="超過預算時 remat 的時間：checkpoint 估計，或 Pi 上 Rockmate 實測倍率（記憶體都用 checkpoint 估計）")
    p.add_argument("--lut", default=DEFAULT_LUT, help="樹莓派 block 時間查找表（CSV）；空字串 = 用 FLOPs 估計")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="output/nas")
    p.add_argument("--accuracy", choices=["core50", "fake"], default="core50",
                   help="core50 = src.proxy 的縮小版 NICv2 代理準確率（每個候選約 1–2 分鐘）；fake = 假的，只測流程")
    p.add_argument("--proxy-batches", type=int, default=20, help="代理準確率跑幾批（平均分布在整個串流）")
    p.add_argument("--device", default="auto", help="代理準確率的裝置")
    p.add_argument("--proxy-results", default="output/proxy/results.jsonl", help="代理結果快取，跨次重用")
    a = p.parse_args()

    if a.selftest:
        selftest()
        return

    budget = int(a.budget_mib * MiB)
    learn = LearnMode(batch=a.batch, limit_s=a.learn_limit)
    if a.accuracy == "core50":
        from src.cl import LearnConfig
        from src.proxy import CORe50Proxy, ProxyConfig

        pc = ProxyConfig(batches=a.proxy_batches, seed=a.seed)
        lc = LearnConfig(batch=a.batch, init_epochs=pc.init_epochs, init_keep=pc.init_keep,
                         buffer_fp16=a.buffer_fp16, concat=a.concat)
        accuracy = CORe50Proxy(pc, lc, a.device, results_file=a.proxy_results or None)
        print("準確率是 CORe50 縮小版代理（第 8 項驗證：Nano5 上 11 個候選 τ = 0.75、ρ = 0.90）")
    else:
        accuracy = FakeAccuracy()
        print("⚠ 準確率是假的：結果只用來檢查流程，不能當實驗結果")
    cost = AnalyticCost(batch=a.batch, buffer_fp16=a.buffer_fp16, concat=a.concat, lut=a.lut or None,
                        remat_time=a.remat_time)
    print(f"成本模型：記憶體 utils.memory（樹莓派校正）；時間 {cost.time_source}")
    ev = Evaluator(cost, accuracy, budget, learn, fitness=a.fitness)
    print(f"fitness：{FITNESS[a.fitness]}；記憶體預算 {a.budget_mib:g} MiB")
    cfg = SearchConfig(a.generations, a.population, a.select, a.mutation, a.crossover,
                       a.m_prob, a.s_prob, cuts=tuple(a.cuts), seed=a.seed)
    print(f"時間限制：學一個新物件 ≤ {learn.limit_s:.0f} s（{learn.new_images} 張新影格、每次 {learn.steps} 個訓練步）")

    search = Search(ev, cfg)
    top = search.run()
    evals = list(ev.cache.values())
    front = pareto_front(evals)

    print("\nTop-k：")
    for i, e in enumerate(top, 1):
        rm = f"，remat {e.remat['blocks']} 個 block" if e.remat else ""
        print(f"  {i:>2}. {FITNESS[a.fitness]} {e.fitness:.4f}  acc {e.acc:.3f}  T {e.train_s:.2f} s  T_learn {e.learn_s:.1f} s  "
              f"M {e.memory_bytes / MiB:.0f} MiB{rm}  {e.genome.key()}")
    print(f"Pareto 前緣：{len(front)} 個")
    if hasattr(accuracy, "summary"):
        print(accuracy.summary())

    os.makedirs(a.out_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = os.path.join(a.out_dir, f"{stamp}.json")
    with open(path, "w") as f:
        json.dump({
            "placeholder": {"cost": f"AnalyticCost（記憶體：utils.memory；時間：{cost.time_source}；"
                                    f"{cost.fallback} 個候選退回 FLOPs 估計）",
                            "accuracy": "FakeAccuracy（假的）" if a.accuracy == "fake" else None},
            "accuracy": a.accuracy,
            "proxy": asdict(accuracy.cfg) if a.accuracy == "core50" else None,
            "args": vars(a),
            "budget_mib": a.budget_mib,
            "learn_mode": asdict(learn),
            "history": search.history,
            "top": [e.to_dict() for e in top],
            "pareto": [e.to_dict() for e in front],
            "evaluated": [e.to_dict() for e in evals],
        }, f, ensure_ascii=False, indent=1)
    print(f"結果寫到 {path}")


if __name__ == "__main__":
    main()
