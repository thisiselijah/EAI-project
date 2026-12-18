"""
validate_proxy.py：驗證代理準確率（TODO 近期工作第 8 項）。

對一組候選（官方 T / S / B × ℓ 6 / 9 / 11，加上幾個隨機 genome）：
  1. 算代理分數（src.proxy.CORe50Proxy，和 NAS 用的設定相同）
  2. 跑完整 NICv2-391（latent replay、精簡測試集、1 個 seed，和 src.cl 相同設定）
  3. 比較兩者的排名：Kendall τ-b、Spearman ρ、top-k 重疊
代理只要排名對就好，所以看相關係數，不看絕對值。

完整實驗很貴（Mac MPS 每個 10–80 分鐘），所以：
  - 每個完整結果一跑完就寫到 output/proxy/full/<genome 雜湊>.json，中斷後重跑會跳過已完成的；
  - output/cl/ 裡設定相同的舊結果（例如 ℓ 掃描）會自動匯入，不重跑。

用法（在 EAI-project 根目錄）：
  uv run python -m src.validate_proxy --list                 # 列出候選和目前有哪些結果
  uv run python -m src.validate_proxy                        # 代理 → 缺的完整實驗 → 報告（可能要幾小時）
  uv run python -m src.validate_proxy --stage proxy          # 只算代理（約 15–20 分鐘）
  uv run python -m src.validate_proxy --stage report         # 只用現有結果算排名相關
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import glob
import hashlib
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "autoformer_cl"))
from src.cl import TRAIN_FIX, LatentReplay, LearnConfig, pick_device, run_stream  # noqa: E402
from src.nas import CUTS, OFFICIAL, Genome, Search, SearchConfig  # noqa: E402

FULL_DIR = os.path.join(ROOT, "output", "proxy", "full")
OUT_DIR = os.path.join(ROOT, "output", "proxy")


# =====================================================================
# 候選
# =====================================================================


def candidates(n_random: int = 2, seed: int = 0) -> List[Tuple[str, Genome]]:
    """官方 T / S / B × 每個 ℓ，加上 n_random 個隨機 genome（輪流取 tiny、small、base）"""
    out = [(f"{n[-1]}-l{c}", Genome(cut=c, **cfg)) for n, cfg in OFFICIAL.items() for c in CUTS]
    search = Search(None, SearchConfig(seed=seed))
    want = ["tiny", "small", "base"]
    i = 0
    while i < n_random:
        g = search.random_genome()
        if g.supernet == want[i % 3]:
            out.append((f"rand{i}-{g.supernet[0].upper()}-l{g.cut}", g))
            i += 1
    return out


def genome_from_dict(d: dict) -> Genome:
    c = d["config"]
    return Genome(supernet=d["supernet"], embed=c["embed_dim"][0], mlp=tuple(c["mlp_ratio"]),
                  heads=tuple(c["num_heads"]), cut=d["cut"])


def nas_candidates(path: str, top: int = 0) -> List[Tuple[str, Genome]]:
    """
    NAS 結果 → 候選：Pareto 前緣（依 T_train 排序）叫 nas-p0、nas-p1…；
    top > 0 再加上 fitness 前 top 名的可行候選（nas-t0、nas-t1…，已在 Pareto 前緣的不重複）。
    第二階段用：代理從上千個裡挑最高分會有選擇偏差，前幾名要用完整實驗重排。
    """
    with open(path) as f:
        d = json.load(f)
    out = [(f"nas-p{i}", genome_from_dict(e["genome"])) for i, e in enumerate(d["pareto"])]
    seen = {g for _, g in out}
    n_top = 0
    for e in sorted((e for e in d["evaluated"] if e.get("feasible")), key=lambda e: -e["fitness"]):
        if n_top >= top:
            break
        g = genome_from_dict(e["genome"])
        if g not in seen:
            out.append((f"nas-t{n_top}", g))
            seen.add(g)
            n_top += 1
    return out


def gkey(g: Genome) -> str:
    return hashlib.sha256(g.key().encode()).hexdigest()[:16]


def full_path(g: Genome, cfg: LearnConfig) -> str:
    """舊做法（batch 128、FP32 buffer、合併）沿用原本的檔名；其他設定加上 cfg.tag()，例如 <hash>-b64-fp16-nc.json"""
    return os.path.join(FULL_DIR, f"{gkey(g)}{cfg.tag()}.json")


def load_full(g: Genome, cfg: LearnConfig) -> Optional[dict]:
    p = full_path(g, cfg)
    if os.path.exists(p):
        with open(p) as f:
            d = json.load(f)
        if d.get("train_fix") == TRAIN_FIX:  # 舊版（MPS LayerNorm bug）的結果不算
            return d
    return None


# =====================================================================
# 完整實驗
# =====================================================================


def import_existing(cfg: LearnConfig, seed: int = 0, log=print) -> int:
    """把 output/cl/ 裡官方子網路、設定相同的 replay 完整結果，轉存成 output/proxy/full/ 的格式"""
    n = 0
    for path in sorted(glob.glob(os.path.join(ROOT, "output", "cl", "**", "*_replay*.json"), recursive=True)):
        with open(path) as f:
            d = json.load(f)
        a = d.get("args", {})
        same = (d.get("train_fix") == TRAIN_FIX and a.get("subnet") is None and a.get("batches") is None and not a.get("full_test")
                and a.get("run", 0) == 0 and a.get("seed", 0) == seed and a.get("scenario") == "NIC_v2_391"
                and math.isclose(a.get("lr", -1), cfg.lr) and a.get("replay") == cfg.replay
                and a.get("buffer") == cfg.buffer and a.get("init_epochs") == cfg.init_epochs
                and a.get("batch", 128) == cfg.batch and a.get("buffer_fp16", False) == cfg.buffer_fp16
                and a.get("concat", not a.get("no_concat", False)) == cfg.concat)
        if not same:
            continue
        name = "AutoFormer-" + (a.get("official") or "S")
        g = Genome(cut=a["cut"], **OFFICIAL[name])
        if load_full(g, cfg):
            continue
        save_full(g, cfg, d["summary"], d.get("total_s", 0.0), source=os.path.relpath(path, ROOT))
        log(f"  匯入 {os.path.relpath(path, ROOT)} → {name} ℓ={g.cut}（final {d['summary']['final_acc'] * 100:.1f}%）")
        n += 1
    return n


def save_full(g: Genome, cfg: LearnConfig, summary: dict, total_s: float, source: str = "validate_proxy"):
    os.makedirs(FULL_DIR, exist_ok=True)
    with open(full_path(g, cfg), "w") as f:
        json.dump({"key": g.key(), "genome": g.to_dict(), "learn": asdict(cfg), "summary": summary,
                   "total_s": total_s, "source": source, "train_fix": TRAIN_FIX}, f, ensure_ascii=False, indent=1)


def run_full(g: Genome, cfg: LearnConfig, device, seed: int = 0, eval_every: int = 30, log=print,
             save: bool = True, full_test: bool = False) -> dict:
    """
    和 src.cl 的 CLI 相同：head 由 seed 重新初始化、latent replay、NICv2-391 run0、精簡測試集
    （full_test=True 用完整測試集 44972 張）。
    注意：full/ 的快取檔名不含 seed、也不分測試集，只放 seed 0 + 精簡測試集；其他情況用 save=False，
    由呼叫的人自己存（src.seeds）。
    """
    assert not (save and full_test), "full/ 的快取只放精簡測試集的結果"
    from export_subnet import export_genome
    from src.core50 import NICv2

    torch.manual_seed(seed)
    net = export_genome(g, check=False)["net"]
    torch.manual_seed(seed)
    net.head.reset_parameters()
    learner = LatentReplay(net, g.cut, cfg, device, seed)
    sc = NICv2()
    res = run_stream(learner, sc, sc.test(reduced=not full_test), cfg, None, eval_every, log=lambda _: None)
    if save:
        save_full(g, cfg, res.summary, res.total_s)
    return {"summary": res.summary, "total_s": res.total_s}


# =====================================================================
# 排名相關
# =====================================================================


def kendall_tau_b(x: List[float], y: List[float]) -> float:
    n, conc, disc, tx, ty = len(x), 0, 0, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            dx, dy = x[i] - x[j], y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                tx += 1
            elif dy == 0:
                ty += 1
            elif (dx > 0) == (dy > 0):
                conc += 1
            else:
                disc += 1
    denom = math.sqrt((conc + disc + tx) * (conc + disc + ty))
    return (conc - disc) / denom if denom else float("nan")


def ranks(v: List[float]) -> List[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x: List[float], y: List[float]) -> float:
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (sx * sy) if sx and sy else float("nan")


def topk_overlap(x: List[float], y: List[float], k: int) -> int:
    top = lambda v: set(sorted(range(len(v)), key=lambda i: -v[i])[:k])  # noqa: E731
    return len(top(x) & top(y))


def report(rows: List[dict], log=print) -> dict:
    both = [r for r in rows if r.get("proxy") is not None and r.get("final_acc") is not None]
    log(f"\n{'候選':16s} {'代理':>7s} {'完整 final':>10s} {'完整 avg':>9s} {'代理排名':>8s} {'完整排名':>8s}")
    if both:
        rp = ranks([-r["proxy"] for r in both])
        rf = ranks([-r["final_acc"] for r in both])
        for r, a, b in sorted(zip(both, rp, rf), key=lambda t: t[2]):
            log(f"{r['name']:16s} {r['proxy'] * 100:6.1f}% {r['final_acc'] * 100:9.1f}% {r['avg_acc'] * 100:8.1f}% "
                f"{a:8.1f} {b:8.1f}")
    for r in rows:
        if r not in both:
            log(f"{r['name']:16s} " + ("代理還沒算" if r.get("proxy") is None else "完整實驗還沒跑"))
    out = {"n": len(both)}
    if len(both) >= 3:
        p = [r["proxy"] for r in both]
        for m in ("final_acc", "avg_acc"):
            f = [r[m] for r in both]
            out[m] = {"kendall_tau_b": kendall_tau_b(p, f), "spearman": spearman(p, f)}
        k = min(3, len(both))
        out["top3_overlap"] = topk_overlap(p, [r["final_acc"] for r in both], k)
        log(f"\n{len(both)} 個候選：Kendall τ-b = {out['final_acc']['kendall_tau_b']:.2f}"
            f"（對 final acc；對 avg acc {out['avg_acc']['kendall_tau_b']:.2f}），"
            f"Spearman ρ = {out['final_acc']['spearman']:.2f}，top-{k} 重疊 {out['top3_overlap']}/{k}")
    return out


# =====================================================================
# 命令列
# =====================================================================


def main():
    ap = argparse.ArgumentParser(description="驗證代理準確率：代理分數和完整 NICv2-391 的排名相關")
    ap.add_argument("--stage", choices=["all", "proxy", "full", "report"], default="all")
    ap.add_argument("--list", action="store_true", help="列出候選和目前有哪些結果")
    ap.add_argument("--random", type=int, default=2, help="除了官方 9 個以外再加幾個隨機 genome")
    ap.add_argument("--only", nargs="+", help="只處理這些候選名稱（例如 T-l9 rand0-T-l11）")
    ap.add_argument("--from-nas", help="src.nas 的結果 JSON：把它的 Pareto 前緣加進候選（名稱 nas-p0、nas-p1…，依 T_train 由小到大）")
    ap.add_argument("--nas-top", type=int, default=0,
                    help="和 --from-nas 一起用：再加上 fitness 前 N 名（nas-t0…），用完整實驗重排")
    ap.add_argument("--proxy-batches", type=int, default=20)
    ap.add_argument("--proxy-init-keep", type=float, default=0.25, help="代理第 0 批留多少影格（完整實驗是 1.0）")
    ap.add_argument("--proxy-seeds", type=int, nargs="+",
                    help="代理用哪些 seed，分數取平均（預設只用 --seed）；完整實驗和隨機候選仍用 --seed")
    ap.add_argument("--proxy-results", default=os.path.join(OUT_DIR, "results.jsonl"))
    ap.add_argument("--eval-every", type=int, default=30, help="完整實驗每幾批評估一次（只影響 avg acc）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    cands = candidates(a.random, a.seed)
    if a.from_nas:
        cands += nas_candidates(a.from_nas, a.nas_top)
    if a.only:
        cands = [c for c in cands if c[0] in a.only]
    learn = LearnConfig()
    import_existing(learn, a.seed)

    rows = [{"name": n, "genome": g} for n, g in cands]
    seeds = a.proxy_seeds or [a.seed]

    def pcfg(sd):
        from src.proxy import ProxyConfig

        return ProxyConfig(batches=a.proxy_batches, init_keep=a.proxy_init_keep, seed=sd)

    # 代理分數：每個 seed 先讀 JSONL 快取，需要時再算；多個 seed 取平均
    compute = a.stage in ("all", "proxy") and not a.list
    per_seed = {r["name"]: [] for r in rows}
    for sd in seeds:
        cfg = pcfg(sd)
        if compute:
            from src.proxy import CORe50Proxy

            proxy = CORe50Proxy(cfg, None, a.device, results_file=a.proxy_results or None)
        else:
            proxy, cached = None, {}
            if a.proxy_results and os.path.exists(a.proxy_results):
                tag = cfg.key(LearnConfig(init_epochs=cfg.init_epochs, init_keep=cfg.init_keep))
                with open(a.proxy_results) as f:
                    for line in f:
                        r = json.loads(line)
                        if r.get("tag") == tag:
                            cached[r["key"]] = r
        for r in rows:
            g = r["genome"]
            if proxy is not None:
                t0 = time.time()
                p = proxy.evaluate(g)
                print(f"[代理] {r['name']:16s} seed {sd}  {p['proxy'] * 100:5.1f}%  （{time.time() - t0:.0f} s）", flush=True)
            else:
                p = cached.get(g.key())
            per_seed[r["name"]].append(p)
        del proxy
    for r in rows:
        ps = per_seed[r["name"]]
        ok = all(p is not None for p in ps)
        r["proxy"] = sum(p["proxy"] for p in ps) / len(ps) if ok else None
        r["proxy_seeds"] = [p["proxy"] for p in ps] if ok else None
        r["proxy_s"] = sum(p.get("total_s", 0) for p in ps) if ok else None

    if a.seed != 0 and a.stage in ("all", "full", "report"):
        sys.exit("完整實驗的快取（output/proxy/full/）只放 seed 0，--seed 不是 0 會讀錯或蓋掉；多個 seed 請用 src.seeds")
    device = pick_device(a.device)
    for r in rows:
        g = r["genome"]
        full = load_full(g, learn)
        if full is None and a.stage in ("all", "full") and not a.list:
            print(f"[完整] {r['name']:16s} 開始 {time.strftime('%H:%M')}", flush=True)
            full = run_full(g, learn, device, a.seed, a.eval_every)
            print(f"[完整] {r['name']:16s} final {full['summary']['final_acc'] * 100:5.1f}%  "
                  f"（{full['total_s'] / 60:.0f} 分）", flush=True)
        if full:
            r["final_acc"], r["avg_acc"] = full["summary"]["final_acc"], full["summary"]["avg_acc"]

    if a.list:
        for r in rows:
            g = r["genome"]
            print(f"{r['name']:16s} {g.supernet:5s} e{g.embed} d{g.depth} ℓ={g.cut:<2d}  "
                  f"代理 {'有' if r['proxy'] is not None else '—'}  完整 {'有' if r.get('final_acc') else '—'}")
        return

    out = report(rows)
    t = [r["proxy_s"] for r in rows if r.get("proxy_s") is not None]
    if t:
        out["proxy_seconds"] = sum(t)
        print(f"代理設定：{a.proxy_batches} 批、第 0 批 {a.proxy_init_keep:g}、seed {seeds}；"
              f"代理總時間 {sum(t):.0f} s（每個候選平均 {sum(t) / len(t):.1f} s）")
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, time.strftime("validation_%Y%m%d-%H%M%S.json"))
    with open(path, "w") as f:
        json.dump({"args": vars(a), "learn": asdict(learn), "result": out,
                   "rows": [{**{k: v for k, v in r.items() if k != "genome"}, "key": r["genome"].key(),
                             "genome": r["genome"].to_dict()} for r in rows]},
                  f, ensure_ascii=False, indent=1)
    print(f"結果：{path}")


if __name__ == "__main__":
    main()
