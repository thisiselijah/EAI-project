"""
多個 seed 的完整 NICv2-391 實驗：確認 NAS 選出的子網路比官方 / 隨機的好多少（1 個 seed 的差距可能只是雜訊）。

候選從 validate_proxy 的結果 JSON 依名稱挑（genome 原樣沿用）；seed 0 直接讀 output/proxy/full/ 的快取
（validate_proxy 已經跑過），其他 seed 跑完存到 output/seeds/<hash>-s<seed><設定>.json，中斷後重跑會跳過做完的。

seed 影響：分類頭初始化、replay buffer 的抽樣和每批的順序；NICv2-391 的串流順序固定（run 0）。

--full-test：用完整測試集（session 3、7、10 全部 44972 張）評估。候選和 lr 都是用精簡測試集（2249 張）挑的，
  同一份測試集再拿來報告會偏樂觀；完整測試集有 95% 的影像沒參與挑選。所有 seed（含 seed 0）都重跑，
  存到 output/seeds/<hash>-s<seed><設定>-fulltest.json，不和精簡測試集的結果混用。
--slda S：加上 SLDA 對照組（官方 AutoFormer-S 整個凍結、最後一層特徵、閉式解）。SLDA 沒有隨機性
  （串流順序固定），只跑一次，每個 seed 都用同一個值。

  uv run python -m src.seeds --device cuda                         # 預設 5 個候選 × seed 0 1 2
  uv run python -m src.seeds --names nas-p12 T-l11 --seeds 0 1 2 3 4
  uv run python -m src.seeds --device cuda --full-test --slda S    # 完整測試集重算 + SLDA
  uv run python -m src.seeds --report [--full-test --slda S]       # 只整理現有結果，不跑
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import glob
import json
import os
import statistics
import time

from src.validate_proxy import (  # noqa: E402  (validate_proxy 會設定 sys.path)
    ROOT, TRAIN_FIX, LearnConfig, gkey, genome_from_dict, load_full, pick_device, run_full,
)

SEED_DIR = os.path.join(ROOT, "output", "seeds")
DEFAULT_NAMES = ["nas-p0", "nas-p2", "nas-p12", "T-l11", "rand1-S-l11"]


def latest_validation() -> str:
    files = sorted(glob.glob(os.path.join(ROOT, "output", "proxy", "validation_*.json")))
    if not files:
        raise SystemExit("找不到 output/proxy/validation_*.json，請用 --from-validation 指定")
    return files[-1]


def _suffix(full_test: bool) -> str:
    return "-fulltest" if full_test else ""


def seed_path(g, cfg: LearnConfig, seed: int, full_test: bool = False) -> str:
    return os.path.join(SEED_DIR, f"{gkey(g)}-s{seed}{cfg.tag()}{_suffix(full_test)}.json")


def slda_path(official: str, cfg: LearnConfig, full_test: bool) -> str:
    return os.path.join(SEED_DIR, f"slda-{official}{cfg.tag()}{_suffix(full_test)}.json")


def load_seed(g, cfg: LearnConfig, seed: int, full_test: bool = False):
    if seed == 0 and not full_test:
        d = load_full(g, cfg)
        return d["summary"] if d else None
    p = seed_path(g, cfg, seed, full_test)
    if os.path.exists(p):
        with open(p) as f:
            d = json.load(f)
        if d.get("train_fix") == TRAIN_FIX:
            return d["summary"]
    return None


def save_seed(name, g, cfg: LearnConfig, seed: int, res: dict, full_test: bool = False):
    os.makedirs(SEED_DIR, exist_ok=True)
    with open(seed_path(g, cfg, seed, full_test), "w") as f:
        json.dump({"name": name, "key": g.key(), "genome": g.to_dict(), "seed": seed, "learn": asdict(cfg),
                   "full_test": full_test, "summary": res["summary"], "total_s": res["total_s"],
                   "train_fix": TRAIN_FIX}, f, ensure_ascii=False, indent=1)


def run_slda(official: str, cfg: LearnConfig, device, eval_every: int, full_test: bool) -> dict:
    """SLDA 對照組：官方子網路整個凍結，閉式解；結果存檔，已有就直接讀"""
    p = slda_path(official, cfg, full_test)
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)["summary"]
    from src.cl import SLDA, build_net, run_stream
    from src.core50 import NICv2

    sc = NICv2()
    learner = SLDA(build_net(official=official), device)
    r = run_stream(learner, sc, sc.test(reduced=not full_test), cfg, None, eval_every, log=lambda _: None)
    os.makedirs(SEED_DIR, exist_ok=True)
    with open(p, "w") as f:
        json.dump({"name": f"SLDA-{official}", "official": official, "learn": asdict(cfg), "full_test": full_test,
                   "summary": r.summary, "total_s": r.total_s, "train_fix": TRAIN_FIX}, f, ensure_ascii=False, indent=1)
    return r.summary


def mean_sd(xs):
    m = statistics.mean(xs)
    return m, (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser(description="多個 seed 的完整 NICv2-391 實驗")
    ap.add_argument("--from-validation", help="validate_proxy 的結果 JSON（預設最新的 output/proxy/validation_*.json）")
    ap.add_argument("--names", nargs="+", default=DEFAULT_NAMES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ref", nargs="+", default=["T-l11", "rand1-S-l11"], help="成對比較的對照（同一個 seed 相減）")
    ap.add_argument("--eval-every", type=int, default=30)
    ap.add_argument("--full-test", action="store_true",
                    help="用完整測試集（44972 張）評估；所有 seed 都重跑，結果另外存（-fulltest）")
    ap.add_argument("--slda", choices=["T", "S", "B"], help="加上 SLDA 對照組（官方子網路整個凍結，只跑一次）")
    ap.add_argument("--report", action="store_true", help="只整理現有結果")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    vpath = a.from_validation or latest_validation()
    with open(vpath) as f:
        rows = {r["name"]: r for r in json.load(f)["rows"]}
    missing = [n for n in a.names if n not in rows]
    if missing:
        raise SystemExit(f"{os.path.relpath(vpath, ROOT)} 裡沒有：{missing}（有：{sorted(rows)}）")
    learn = LearnConfig()
    cands = [(n, genome_from_dict(rows[n]["genome"])) for n in a.names]
    test_name = "完整測試集（44972 張）" if a.full_test else "精簡測試集（2249 張）"
    print(f"候選來源：{os.path.relpath(vpath, ROOT)}；{len(cands)} 個 × seed {a.seeds}；{test_name}", flush=True)

    res = {n: {} for n, _ in cands}
    device = None
    if a.slda:  # SLDA 沒有隨機性：跑一次，每個 seed 用同一個值
        sname = f"SLDA-{a.slda}"
        p = slda_path(a.slda, learn, a.full_test)
        if os.path.exists(p) or not a.report:
            if not os.path.exists(p):
                device = device or pick_device(a.device)
                print(f"[SLDA] {sname} 開始 {time.strftime('%H:%M')}", flush=True)
            s = run_slda(a.slda, learn, device, a.eval_every, a.full_test)
            print(f"[SLDA] {sname:14s} final {s['final_acc'] * 100:5.1f}%  avg {s['avg_acc'] * 100:5.1f}%", flush=True)
            res[sname] = {sd: s for sd in a.seeds}
            a.ref = list(a.ref) + [sname]
    for sd in a.seeds:  # 先把每個候選的同一個 seed 跑完，中途停下也能先比較
        for n, g in cands:
            s = load_seed(g, learn, sd, a.full_test)
            if s is None and not a.report:
                device = device or pick_device(a.device)
                print(f"[seed {sd}] {n:14s} 開始 {time.strftime('%H:%M')}", flush=True)
                r = run_full(g, learn, device, sd, a.eval_every, save=False, full_test=a.full_test)
                if sd == 0 and not a.full_test:  # seed 0 沒有快取時照 validate_proxy 的格式存
                    from src.validate_proxy import save_full
                    save_full(g, learn, r["summary"], r["total_s"])
                else:
                    save_seed(n, g, learn, sd, r, a.full_test)
                s = r["summary"]
                print(f"[seed {sd}] {n:14s} final {s['final_acc'] * 100:5.1f}%  avg {s['avg_acc'] * 100:5.1f}%  "
                      f"（{r['total_s'] / 60:.1f} 分）", flush=True)
            if s is not None:
                res[n][sd] = s

    print(f"\n{'候選':14s} {'n':>2}  {'final 平均 ± SD':>18}  {'avg 平均 ± SD':>16}  各 seed 的 final")
    out = []
    rows_iter = cands + ([(f"SLDA-{a.slda}", None)] if a.slda and f"SLDA-{a.slda}" in res else [])
    for n, g in rows_iter:
        fs = [res[n][sd]["final_acc"] * 100 for sd in a.seeds if sd in res[n]]
        avs = [res[n][sd]["avg_acc"] * 100 for sd in a.seeds if sd in res[n]]
        if not fs:
            print(f"{n:14s}  0  （沒有結果）")
            continue
        fm, fsd = mean_sd(fs)
        am, asd = mean_sd(avs)
        print(f"{n:14s} {len(fs):>2}  {fm:8.1f} ± {fsd:4.1f}%    {am:7.1f} ± {asd:4.1f}%   "
              + " ".join(f"{x:.1f}" for x in fs))
        out.append({"name": n, "key": g.key() if g else n, "final": fs, "avg": avs, "final_mean": fm, "final_sd": fsd,
                    "avg_mean": am, "avg_sd": asd})

    # 成對比較：同一個 seed 相減，抵消 seed 本身的影響
    pairs = []
    for ref in a.ref:
        if ref not in res:
            continue
        print(f"\n和 {ref} 比（同 seed 相減，final 百分點）：")
        for n, _ in cands:
            if n == ref:
                continue
            common = [sd for sd in a.seeds if sd in res[n] and sd in res[ref]]
            if not common:
                continue
            d = [(res[n][sd]["final_acc"] - res[ref][sd]["final_acc"]) * 100 for sd in common]
            dm, dsd = mean_sd(d)
            win = sum(x > 0 for x in d)
            print(f"  {n:14s} {dm:+5.1f} ± {dsd:3.1f}（n = {len(d)}，{win}/{len(d)} 個 seed 比較好）  "
                  + " ".join(f"{x:+.1f}" for x in d))
            pairs.append({"name": n, "ref": ref, "diff": d, "mean": dm, "sd": dsd})

    if not a.report:
        os.makedirs(SEED_DIR, exist_ok=True)
        path = os.path.join(SEED_DIR, "summary_" + time.strftime("%Y%m%d-%H%M%S") + _suffix(a.full_test) + ".json")
        with open(path, "w") as f:
            json.dump({"validation": os.path.relpath(vpath, ROOT), "seeds": a.seeds, "learn": asdict(learn),
                       "full_test": a.full_test, "test_images": "44972" if a.full_test else "2249",
                       "rows": out, "pairs": pairs}, f, ensure_ascii=False, indent=1)
        print(f"\n結果：{os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
