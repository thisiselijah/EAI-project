"""
proxy.py：NAS 用的 CORe50 代理準確率（TODO 近期工作第 7 項），取代 utils.nas 的 FakeAccuracy。

完整 NICv2-391（391 批、3 個 seed）每個候選要 1 小時以上，NAS 要評估上百個候選，所以改跑縮小版：
  - 第 0 批（降採樣 init_keep）+ 從整個串流平均取 batches 批，依原順序跑 Learn mode
    （每批留 20%、replay 300、2 epochs）。只取前 20 批的話 NICv2-391 只會出現 11 個物件，
    候選之間差距太小；平均取樣可以看到大部分物件，和完整實驗的遺忘程度比較接近
  - 精簡測試集（2249 張）、1 個 seed
  - 代理分數 = 第 eval_every, 2·eval_every, …, batches 批「已看過物件」準確率的平均
    （短版只看到約 1/3 的物件，算全部 50 類的準確率會被沒看過的物件主導，所以只算看過的）
代理只需要「排名」和完整結果一致（第 8 項用 Kendall τ 驗證），絕對值不重要。

省時間的做法：
  - 影像只讀一次（uint8 放在記憶體，約 300 MB）。
  - latent 快取：第 1..ℓ 層從頭到尾凍結，latent 只由（supernet、embed、前 ℓ 層的 mlp / heads）決定。
    key 相同的候選直接重用；只有前綴相同時（例如已有前 6 層，新候選 ℓ=9），從快取的第 6 層 latent
    接著算第 7..9 層。快取用 FP16 存在 CPU，依 LRU 控制總大小（cache_gib）。
  - 結果快取：同一個 genome（同一組代理設定）算過就不再算；可寫到 JSONL 檔跨次重用。

用法：
  from src.proxy import CORe50Proxy, ProxyConfig
  proxy = CORe50Proxy(ProxyConfig(batches=20))
  acc = proxy(genome)                   # AccuracyProxy 介面：Genome → float
  detail = proxy.evaluate(genome)       # 含每個評估點、時間、快取命中

  uv run python -m src.proxy --official S --cuts 6 9 11       # 官方子網路在各 ℓ 的代理分數
  uv run python -m src.proxy --nas output/nas/<時間>.json --rank 0 1 2
  uv run python -m src.proxy --selftest                       # 只用前 3 批快速檢查流程
  uv run python -m utils.nas --accuracy core50 ...            # NAS 直接使用
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "autoformer_cl"))
from src.cl import TRAIN_FIX, LatentReplay, LearnConfig, pick_device  # noqa: E402
from utils.nas import CUTS, OFFICIAL, Genome  # noqa: E402

GiB = 2**30


@dataclass(frozen=True)
class ProxyConfig:
    batches: int = 20  # 第 0 批之後跑幾批
    stride: int = 0  # 每隔幾批取一批；0 = 自動，讓 batches 批平均分布在整個串流（涵蓋大部分物件）
    eval_every: int = 5
    init_keep: float = 0.25  # 第 0 批留多少影格（完整實驗是 1.0；省初始訓練時間）
    init_epochs: int = 4
    scenario: str = "NIC_v2_391"
    run: int = 0
    seed: int = 0

    def key(self, learn: LearnConfig) -> str:
        """代理設定 + Learn mode 設定的雜湊；結果快取用它區分不同設定"""
        s = json.dumps({**asdict(self), **learn.key_dict(), "train_fix": TRAIN_FIX}, sort_keys=True)
        return hashlib.sha256(s.encode()).hexdigest()[:12]


def prefix_key(g: Genome, l: int) -> Tuple:
    """決定第 l 層 latent 的部分：supernet、embed、前 l 層的 mlp / heads"""
    return (g.supernet, g.embed, tuple(g.mlp[:l]), tuple(g.heads[:l]))


class LatentCache:
    """prefix_key → FP16 latent（CPU），LRU 控制總大小"""

    def __init__(self, max_bytes: int):
        self.max_bytes, self.data = max_bytes, OrderedDict()

    @property
    def nbytes(self) -> int:
        return sum(z.numel() * z.element_size() for z in self.data.values())

    def get(self, key):
        if key in self.data:
            self.data.move_to_end(key)
            return self.data[key]
        return None

    def longest_prefix(self, g: Genome) -> Tuple[int, Optional[torch.Tensor]]:
        """快取裡和 g 前綴相同、層數最多（≤ g.cut）的 latent；沒有就回傳 (0, None)"""
        best = (0, None)
        for (sn, e, mlp, heads), z in self.data.items():
            l = len(mlp)
            if sn == g.supernet and e == g.embed and best[0] < l <= g.cut \
                    and mlp == g.mlp[:l] and heads == g.heads[:l]:
                best = (l, z)
        if best[1] is not None:
            self.data.move_to_end(prefix_key(g, best[0]))
        return best

    def put(self, key, z: torch.Tensor):
        self.data[key] = z
        self.data.move_to_end(key)
        while len(self.data) > 1 and self.nbytes > self.max_bytes:
            self.data.popitem(last=False)


class CORe50Proxy:
    """AccuracyProxy：Genome → 縮小版 NICv2 的看過物件準確率"""

    def __init__(self, cfg: ProxyConfig = ProxyConfig(), learn: Optional[LearnConfig] = None,
                 device: str = "auto", img_size: int = 128, cache_gib: float = 3.0,
                 results_file: Optional[str] = None, log=print):
        from src.core50 import NICv2, load_images, subsample

        self.cfg = cfg
        self.learn = learn or LearnConfig(init_epochs=cfg.init_epochs, init_keep=cfg.init_keep)
        self.device, self.img_size, self.log = pick_device(device), img_size, log
        self.tag = cfg.key(self.learn)

        sc = NICv2(scenario=cfg.scenario, run=cfg.run)
        n_inc = len(sc.train) - 1
        stride = cfg.stride or max(1, n_inc // cfg.batches)
        self.batch_ids = [b for b in range(1, n_inc + 1, stride)][: cfg.batches]
        groups = [subsample(sc.train[0], self.learn.init_keep)]
        groups += [subsample(sc.train[b], self.learn.keep) for b in self.batch_ids]
        test = sc.test(reduced=True)
        # 所有影像排成一列：[第 0 批 | 第 1 批 | … | 測試集]，latent 也照這個順序存
        self.slices, start = [], 0
        for items in groups + [test]:
            self.slices.append(slice(start, start + len(items)))
            start += len(items)
        items = [it for grp in groups + [test] for it in grp]
        self.y = torch.tensor([it.label for it in items])

        t0 = time.time()
        self.x, _ = load_images(items)  # uint8 (N, 3, H, W)
        assert self.x.shape[-1] == img_size, f"CORe50 影像是 {self.x.shape[-1]}，不是 {img_size}"
        log(f"代理資料：第 0 批 {len(groups[0])} 張 + {len(self.batch_ids)} 批（每 {stride} 批取 1，"
            f"第 {self.batch_ids[0]}–{self.batch_ids[-1]} 批）共 {sum(map(len, groups[1:]))} 張 + "
            f"測試 {len(test)} 張；讀取 {time.time() - t0:.0f} s，{self.x.numel() / 2**20:.0f} MiB")

        self.latents = LatentCache(int(cache_gib * GiB))
        self.sups: Dict[str, torch.nn.Module] = {}
        self.results: Dict[str, dict] = {}
        self.stats = {"evaluated": 0, "latent_hit": 0, "latent_prefix": 0, "latent_miss": 0, "seconds": 0.0}
        self.results_file = results_file
        if results_file and os.path.exists(results_file):
            with open(results_file) as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("tag") == self.tag:
                        self.results[r["key"]] = r
            log(f"從 {results_file} 讀到 {len(self.results)} 筆同設定的代理結果")

    # ── AccuracyProxy 介面 ──────────────────────────
    def __call__(self, g: Genome) -> float:
        return self.evaluate(g)["proxy"]

    # ── 建模型、算 latent ───────────────────────────
    def _supernet(self, name: str):
        if name not in self.sups:
            from utils.subnet_split import build_supernet

            torch.manual_seed(self.cfg.seed)
            self.sups[name] = build_supernet(None, self.img_size, 50, supernet=name)
        return self.sups[name]

    def _net(self, g: Genome):
        from export_subnet import export_genome

        net = export_genome(g, self.img_size, 50, sup=self._supernet(g.supernet), check=False)["net"]
        torch.manual_seed(self.cfg.seed)
        net.head.reset_parameters()  # 和 src.cl.build_net 一樣：head 由 seed 決定，不受候選順序影響
        return net

    @torch.no_grad()
    def _latents(self, g: Genome, net, batch: int = 256) -> Tuple[torch.Tensor, str]:
        from src.core50 import normalize

        key = prefix_key(g, g.cut)
        z = self.latents.get(key)
        if z is not None:
            return z, "hit"
        l0, z0 = self.latents.longest_prefix(g)
        net = net.to(self.device).eval()
        out = []
        for i in range(0, len(self.y), batch):
            if z0 is None:
                h = net.embed(normalize(self.x[i:i + batch]).to(self.device))
            else:
                h = z0[i:i + batch].to(self.device, torch.float32)
            for blk in net.blocks[l0:g.cut]:
                h = blk(h)
            out.append(h.half().cpu())
        z = torch.cat(out)
        self.latents.put(key, z)
        return z, ("prefix" if z0 is not None else "miss")

    # ── 評估一個候選 ────────────────────────────────
    def evaluate(self, g: Genome) -> dict:
        k = g.key()
        if k in self.results:
            return self.results[k]
        t0 = time.time()
        torch.manual_seed(self.cfg.seed)
        net = self._net(g)
        z, how = self._latents(g, net)
        t_lat = time.time() - t0
        self.stats[f"latent_{how}"] += 1

        learner = LatentReplay(net, g.cut, self.learn, self.device, self.cfg.seed)
        test = self.slices[-1]
        z_test, y_test = z[test].to(self.device, torch.float32), self.y[test]

        def batch(i):
            s = self.slices[i]
            return z[s].to(self.device, torch.float32), self.y[s].to(self.device)

        seen, points = set(), []

        def evaluate_at(b):
            # 只預測「看過的物件」的測試影像：代理分數只用這部分，沒看過的一定錯，不必算
            m = torch.isin(y_test, torch.tensor(sorted(seen)))
            correct = (learner.predict(z_test[m.to(z_test.device)]).cpu() == y_test[m]).float()
            points.append({"batch": b, "seen": len(seen), "seen_acc": correct.mean().item(),
                           "acc": correct.sum().item() / len(y_test)})  # 全部 50 類（沒看過的算錯）

        z0, y0 = batch(0)
        learner.fit_initial(z0, y0)
        seen |= set(y0.tolist())
        evaluate_at(0)
        n = len(self.slices) - 2
        for b in range(1, n + 1):
            zb, yb = batch(b)
            learner.learn(zb, yb)
            seen |= set(yb.tolist())
            if b % self.cfg.eval_every == 0 or b == n:
                evaluate_at(self.batch_ids[b - 1])
        if self.device.type == "mps":
            torch.mps.synchronize()

        scored = [p["seen_acc"] for p in points if p["batch"] > 0] or [points[-1]["seen_acc"]]
        r = {"key": k, "tag": self.tag, "genome": g.to_dict(), "proxy": sum(scored) / len(scored),
             "final_seen_acc": points[-1]["seen_acc"], "final_acc": points[-1]["acc"],
             "objects_seen": len(seen), "points": points, "latent": how,
             "latent_s": round(t_lat, 2), "total_s": round(time.time() - t0, 2)}
        self.results[k] = r
        self.stats["evaluated"] += 1
        self.stats["seconds"] += r["total_s"]
        if self.results_file:
            os.makedirs(os.path.dirname(os.path.abspath(self.results_file)), exist_ok=True)
            with open(self.results_file, "a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        del learner, net
        return r

    def summary(self) -> str:
        s, n = self.stats, max(self.stats["evaluated"], 1)
        return (f"代理：評估 {s['evaluated']} 個，平均 {s['seconds'] / n:.1f} s／個；latent 快取 命中 {s['latent_hit']}、"
                f"前綴 {s['latent_prefix']}、重算 {s['latent_miss']}（{self.latents.nbytes / GiB:.2f} GiB）")


# =====================================================================
# 命令列
# =====================================================================


def genomes_from_args(a) -> List[Genome]:
    from export_subnet import genome_from_dict

    if a.nas:
        with open(a.nas) as f:
            top = json.load(f)["top"]
        return [genome_from_dict(top[r]) for r in a.rank]
    if a.genome:
        with open(a.genome) as f:
            d = json.load(f)
        return [genome_from_dict(x) for x in (d if isinstance(d, list) else [d])]
    return [Genome(cut=c, **OFFICIAL[f"AutoFormer-{n}"]) for n in a.official for c in a.cuts]


def main():
    ap = argparse.ArgumentParser(description="NAS 用的 CORe50 代理準確率（縮小版 NICv2）")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--official", nargs="+", choices=["T", "S", "B"], default=["S"])
    src.add_argument("--nas", help="utils.nas 的輸出 JSON；配合 --rank")
    src.add_argument("--genome", help="Genome.to_dict() 格式的 JSON（單一或清單）")
    ap.add_argument("--rank", type=int, nargs="+", default=[0])
    ap.add_argument("--cuts", type=int, nargs="+", default=list(CUTS))
    ap.add_argument("--batches", type=int, default=ProxyConfig.batches)
    ap.add_argument("--stride", type=int, default=0, help="每隔幾批取一批（0 = 平均分布在整個串流）")
    ap.add_argument("--eval-every", type=int, default=ProxyConfig.eval_every)
    ap.add_argument("--init-keep", type=float, default=ProxyConfig.init_keep)
    ap.add_argument("--init-epochs", type=int, default=ProxyConfig.init_epochs)
    ap.add_argument("--lr", type=float, default=LearnConfig.lr)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--cache-gib", type=float, default=3.0)
    ap.add_argument("--results", default=os.path.join(ROOT, "output", "proxy", "results.jsonl"),
                    help="結果快取（JSONL）；同設定的 genome 不重算。給空字串就不用")
    ap.add_argument("--selftest", action="store_true", help="只跑 3 批、不寫檔，檢查流程與快取")
    a = ap.parse_args()

    if a.selftest:
        selftest(a.device)
        return

    cfg = ProxyConfig(a.batches, a.stride, a.eval_every, a.init_keep, a.init_epochs, seed=a.seed)
    learn = LearnConfig(lr=a.lr, init_epochs=a.init_epochs, init_keep=a.init_keep)
    proxy = CORe50Proxy(cfg, learn, a.device, results_file=a.results or None)
    rows = []
    for g in genomes_from_args(a):
        r = proxy.evaluate(g)
        rows.append(r)
        pts = "  ".join(f"{p['batch']}:{p['seen_acc'] * 100:.0f}" for p in r["points"])
        print(f"{g.supernet:5s} e{g.embed} d{g.depth} ℓ={g.cut:<2d}  代理 {r['proxy'] * 100:5.1f}%  "
              f"（看過 {r['objects_seen']} 個物件；各評估點 {pts}）  latent {r['latent']} {r['latent_s']:.0f} s，"
              f"共 {r['total_s']:.0f} s")
    print(proxy.summary())


def selftest(device="auto"):
    """前 3 批：同一個 genome 結果可重現、latent 快取（命中 / 前綴 / 重算）結果一致"""
    cfg = ProxyConfig(batches=3, stride=1, eval_every=1, init_keep=0.1, init_epochs=1)
    t0 = time.time()
    p = CORe50Proxy(cfg, device=device, log=print)
    print(f"  初始化 {time.time() - t0:.0f} s")
    s9 = Genome(cut=9, **OFFICIAL["AutoFormer-S"])
    s6 = Genome(cut=6, **OFFICIAL["AutoFormer-S"])
    t0 = time.time(); p._supernet("small"); print(f"  載入 small supernet {time.time() - t0:.0f} s")
    r6 = p.evaluate(s6)
    r9 = p.evaluate(s9)  # 從 ℓ=6 的快取接著算
    for r in (r6, r9):
        print(f"  ℓ={r['genome']['cut']}：latent {r['latent']} {r['latent_s']:.1f} s，共 {r['total_s']:.1f} s")
    assert r6["latent"] == "miss" and r9["latent"] == "prefix", (r6["latent"], r9["latent"])
    z_prefix = p.latents.get(prefix_key(s9, 9)).clone()
    p.latents.data.clear()
    p.results.clear()
    r9b = p.evaluate(s9)  # 直接從影像算
    assert r9b["latent"] == "miss"
    z_direct = p.latents.get(prefix_key(s9, 9)).float()
    dz = ((z_direct - z_prefix.float()).norm() / z_direct.norm()).item()  # 相對誤差（latent 有些值很大）
    assert dz < 1e-2, f"前綴接續算的 latent 差太多：相對誤差 {dz:.2e}"
    p.results.clear()
    r9c = p.evaluate(s9)
    assert r9c["latent"] == "hit" and abs(r9c["proxy"] - r9b["proxy"]) < 1e-6, "同一個 genome 結果不可重現"
    print(f"✓ 代理自我測試通過：ℓ=6 {r6['proxy'] * 100:.1f}%、ℓ=9 {r9b['proxy'] * 100:.1f}%；"
          f"前綴接續的 latent 誤差 {dz:.1e}（FP16）；{p.summary()}")


if __name__ == "__main__":
    main()
