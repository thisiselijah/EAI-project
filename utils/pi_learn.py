"""
pi_learn.py：在樹莓派上實測匯出子網路的 Learn mode（學一個新物件）的時間和記憶體，並和 NAS 的估計比較。

量的是 src.cl.LatentReplay 本身（和完整實驗、demo 用同一份程式），設定照 src.cl.LearnConfig 的預設
（batch 64、留 20% 影格 = 60 張、replay 300、buffer 1500 筆 FP16、不合併、2 epochs = 12 步、SGD）。
影像和標籤是隨機的（只量時間和記憶體，不需要 CORe50）；buffer 先填滿 1500 筆，代表穩定狀態的記憶體。

每個子網路在獨立的子 process 裡量（峰值不會互相污染）：
  1. 匯入 torch 後量 runtime RSS
  2. 載入子網路、建 LatentReplay、填滿 buffer
  3. 跑 warmup + repeats 次 Learn mode，每次分開計時：凍結段（60 張影像 → latent）、訓練（12 步）
  4. 讀 VmHWM（整個 process 的峰值 RSS）和 cgroup 的 memory.peak、溫度、時脈、throttled

--cgroup 1G：每個子 process 包在自己的 `systemd-run --user --scope -p MemoryMax=1G -p MemorySwapMax=0` 裡
（REPORT.md §8 的做法，不用 sudo），超過就 OOM，memory.peak 是這個子網路自己的峰值。

估計值：匯出檔記錄了 supernet、cut、sample_config，用 src.nas.AnalyticCost（樹莓派 block 查找表 + 記憶體公式）
算 NAS 用的 T_learn 和記憶體；舊的匯出檔沒有這些資訊時，從 config 推 supernet，切點用 --cut。

用法（在 EAI-project 根目錄）：
  # 樹莓派：cgroup 1 GiB、禁用 swap，量 nas-p12（約 2–5 分鐘）
  uv run python -m utils.pi_learn output/subnets/nas-p12_l10_128.pth --cgroup 1G
  # 一次量好幾個（各自一個子 process、各自一個 cgroup）
  uv run python -m utils.pi_learn output/subnets/nas-p{0,2,12}_l*_128.pth --cgroup 1G
  # 舊的匯出檔（沒記錄切點）：--cut 只套用在這種檔案，有記錄的照記錄
  uv run python -m utils.pi_learn weights/AutoFormer-T_l9_128.pth --cut 11 --cgroup 1G
  # Mac：只檢查流程（時間和記憶體不能代表樹莓派）
  uv run python -m utils.pi_learn output/subnets/nas-p12_l10_128.pth --repeats 1
輸出：output/pi_learn/<主機>_<時間>.json，終端機印出實測和估計的對照表。
"""

import argparse
import datetime
import gc
import json
import os
import platform
import resource
import shutil
import statistics
import subprocess
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MiB = 2**20
GiB = 2**30


# =====================================================================
# 系統狀態（Linux / 樹莓派；其他平台回傳 None）
# =====================================================================


def _vm_bytes(field):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(field):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _peak_rss():
    """VmHWM；沒有 /proc 時（macOS）用 ru_maxrss（macOS 單位是 byte，Linux 是 KiB）"""
    v = _vm_bytes("VmHWM:")
    if v is not None:
        return v
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


def _rss():
    v = _vm_bytes("VmRSS:")
    return v if v is not None else _peak_rss()


def _cgroup():
    """這個 process 所在 cgroup 的上限、峰值和 OOM 次數（cgroup v2）；不在 cgroup 裡回傳空 dict"""
    try:
        with open("/proc/self/cgroup") as f:
            path = f.read().strip().split("::", 1)[1]
        base = "/sys/fs/cgroup" + path
        out = {"path": path}
        for name in ("memory.max", "memory.peak", "memory.swap.max"):
            with open(f"{base}/{name}") as f:
                v = f.read().strip()
                out[name] = int(v) if v.isdigit() else v
        with open(f"{base}/memory.events") as f:
            out["events"] = {k: int(v) for k, v in (line.split() for line in f)}
        return out
    except (OSError, IndexError, ValueError):
        return {}


def _read(path, scale=1.0):
    try:
        with open(path) as f:
            return float(f.read().strip()) * scale
    except (OSError, ValueError):
        return None


def _throttled():
    """樹莓派的 vcgencmd get_throttled（0x0 = 沒有降頻、沒有電壓不足）；沒有這個指令回傳 None"""
    if not shutil.which("vcgencmd"):
        return None
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout
        return out.strip().split("=", 1)[1]
    except (OSError, IndexError, subprocess.SubprocessError):
        return None


def _sensors():
    return {
        "temp_c": _read("/sys/class/thermal/thermal_zone0/temp", 1e-3),
        "freq_mhz": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", 1e-3),
        "throttled": _throttled(),
    }


# =====================================================================
# 子網路資訊和 NAS 的估計
# =====================================================================


def _supernet_of(embed):
    from src.nas import SEARCH_SPACE

    for name, s in SEARCH_SPACE.items():
        if min(s["embed"]) <= embed <= max(s["embed"]):
            return name
    raise ValueError(f"embed {embed} 不在任何 supernet 的範圍")


def genome_of(path, cut=None, quiet=False):
    """匯出檔 → src.nas.Genome。有記錄 supernet / cut 就照記錄；否則從 config 推 supernet，切點用 cut"""
    import torch

    from src.nas import Genome

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    c = ckpt["config"]
    supernet = ckpt.get("supernet") or _supernet_of(c["embed_dim"])
    if ckpt.get("cut") is not None:  # 有記錄就照記錄（--cut 只補給舊的匯出檔，不覆蓋）
        if cut is not None and cut != ckpt["cut"] and not quiet:
            print(f"   ⚠ {os.path.basename(path)} 記錄的切點是 ℓ={ckpt['cut']}，忽略 --cut {cut}", flush=True)
        cut = ckpt["cut"]
    if cut is None:
        raise SystemExit(f"{path} 沒有記錄切點，請加 --cut")
    return Genome(supernet, c["embed_dim"], tuple(c["mlp_ratio"]), tuple(c["num_heads"]), cut), ckpt.get("name")


def estimate(g, budget_bytes):
    """NAS 用的估計（src.nas.AnalyticCost，樹莓派查找表 + 記憶體公式；不做 remat）"""
    from src.nas import AnalyticCost, LearnMode

    cost, learn = AnalyticCost(), LearnMode()
    c = cost.cost(g)
    return {
        "memory_bytes": c.memory_bytes,
        "fits_budget": c.memory_bytes <= budget_bytes,
        "step_s": c.train_s,
        "frozen_s_per_image": c.frozen_s_per_image,
        "learn_s": learn.learn_s(c.train_s, c.frozen_s_per_image),
        "time_source": cost.time_source,
    }


# =====================================================================
# 子 process：實際量測
# =====================================================================


def measure(args):
    """量一個子網路；最後一行印出 JSON"""
    import torch

    torch.set_num_threads(args.threads)
    gc.collect()
    runtime = _rss()  # Python + torch，還沒載入模型

    sys.path.insert(0, os.path.join(ROOT, "autoformer_cl"))
    from src.cl import LatentReplay, LearnConfig
    from vit_subnet import load_subnet

    g, name = genome_of(args.child, args.cut, quiet=True)
    torch.manual_seed(args.seed)
    net = load_subnet(args.child)
    cfg = LearnConfig()
    learner = LatentReplay(net, g.cut, cfg, torch.device("cpu"), seed=args.seed)

    # buffer 先填滿（穩定狀態：學過很多物件之後的記憶體）
    buf = learner.buffer
    buf.z.normal_()
    buf.y.random_(0, 50)
    buf.size = buf.seen = buf.capacity

    n_new = round(300 * cfg.keep)  # 一個新物件約 300 張影格，留 20%
    steps_per_learn = cfg.epochs * -(-(n_new + min(cfg.replay, buf.capacity)) // cfg.batch)
    gc.collect()
    rss_ready = _rss()

    runs = []
    for r in range(args.warmup + args.repeats):
        x = torch.randn(n_new, 3, net.config["img_size"], net.config["img_size"])  # 已正規化的影像
        y = torch.randint(0, 50, (n_new,))
        before = _sensors()
        t0 = time.perf_counter()
        z = learner.encode(x)
        t1 = time.perf_counter()
        learner.learn(z, y)
        t2 = time.perf_counter()
        runs.append({"warmup": r < args.warmup, "frozen_s": t1 - t0, "train_s": t2 - t1,
                     "learn_s": t2 - t0, "before": before, "after": _sensors()})
        del x, y, z

    timed = [r for r in runs if not r["warmup"]]
    med = lambda k: statistics.median(r[k] for r in timed)  # noqa: E731
    out = {
        "path": args.child, "name": name, "genome": g.key(), "supernet": g.supernet, "cut": g.cut,
        "params": sum(p.numel() for p in net.parameters()),
        "trainable_params": sum(p.numel() for p in learner.params),
        "threads": args.threads, "steps_per_learn": steps_per_learn, "new_images": n_new,
        "runtime_rss": runtime, "rss_ready": rss_ready, "peak_rss": _peak_rss(), "cgroup": _cgroup(),
        "learn_s": med("learn_s"), "frozen_s": med("frozen_s"), "train_s": med("train_s"),
        "frozen_s_per_image": med("frozen_s") / n_new, "step_s": med("train_s") / steps_per_learn,
        "runs": runs,
    }
    print(json.dumps(out))


# =====================================================================
# 主程式：每個子網路開一個子 process（--cgroup 時包在 systemd-run 裡）
# =====================================================================


def _child_cmd(path, args):
    cmd = [sys.executable, "-m", "utils.pi_learn", "--child", path, "--repeats", str(args.repeats),
           "--warmup", str(args.warmup), "--threads", str(args.threads), "--seed", str(args.seed)]
    if args.cut is not None:
        cmd += ["--cut", str(args.cut)]
    if args.cgroup:
        if not shutil.which("systemd-run"):
            raise SystemExit("--cgroup 需要 systemd-run（樹莓派 / Linux）")
        cmd = ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={args.cgroup}",
               "-p", "MemorySwapMax=0", *cmd]
    return cmd


def _parse_size(s):
    units = {"K": 2**10, "M": MiB, "G": GiB}
    return int(float(s[:-1]) * units[s[-1].upper()]) if s and s[-1].upper() in units else int(s)


def _pct(measured, est):
    return f"{(est - measured) / measured * 100:+.0f}%" if measured and est is not None else "—"


def _mib(b):
    return f"{b / MiB:.0f}" if b else "—"


def run_one(path, args, budget):
    g, name = genome_of(path, args.cut)
    est = estimate(g, budget)
    t0 = time.time()
    p = subprocess.run(_child_cmd(path, args), cwd=ROOT, capture_output=True, text=True)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    res = {"path": path, "name": name, "genome": g.key(), "estimate": est, "wall_s": time.time() - t0}
    if p.returncode != 0 or not lines:
        tail = "\n".join((p.stderr or p.stdout).splitlines()[-15:])
        oom = p.returncode in (-9, 137) or "Killed" in (p.stderr or "")
        res["error"] = ("被 OOM killer 結束（超過記憶體上限）" if oom else f"exit {p.returncode}") + "\n" + tail
        return res
    res["measured"] = json.loads(lines[-1])
    return res


def report(results, budget, cgroup):
    print()
    print(f"{'子網路':<16}{'T_learn 實測':>12}{'估計':>8}{'差':>7}{'每步':>8}{'凍結/張':>9}"
          f"{'峰值 MiB':>10}{'估計':>7}{'差':>7}{'溫度':>7}  throttled")
    for r in results:
        label = (r["name"] or os.path.basename(r["path"]))[:15]
        e = r["estimate"]
        if "error" in r:
            print(f"{label:<16}失敗：{r['error'].splitlines()[0]}")
            continue
        m = r["measured"]
        peak = (m["cgroup"].get("memory.peak") if cgroup else None) or m["peak_rss"]
        temps = [x["after"]["temp_c"] for x in m["runs"] if x["after"]["temp_c"] is not None]
        thr = {x["after"]["throttled"] for x in m["runs"]} - {None}
        print(f"{label:<16}{m['learn_s']:>10.1f} s{e['learn_s']:>6.1f} s{_pct(m['learn_s'], e['learn_s']):>7}"
              f"{m['step_s']:>7.2f}s{m['frozen_s_per_image'] * 1000:>7.0f}ms"
              f"{_mib(peak):>10}{_mib(e['memory_bytes']):>7}{_pct(peak, e['memory_bytes']):>7}"
              f"{(f'{max(temps):.0f}°C' if temps else '—'):>7}  {','.join(sorted(thr)) or '—'}")
    print()
    print("差 = (估計 − 實測) / 實測；峰值：有 --cgroup 用 cgroup 的 memory.peak，否則用 VmHWM（含共用函式庫的頁面）")
    print(f"記憶體預算 {budget / MiB:.0f} MiB；估計來自 src.nas.AnalyticCost（不做 remat）。"
          "throttled 不是 0x0 的話時間不可信（降頻或電壓不足）")


def main():
    ap = argparse.ArgumentParser(description="樹莓派上實測匯出子網路的 Learn mode（時間、記憶體），和 NAS 的估計比較")
    ap.add_argument("subnets", nargs="*", help="export_subnet.py 匯出的 .pth")
    ap.add_argument("--cut", type=int, help="切點 ℓ，只用在沒記錄切點的舊匯出檔（有記錄的照記錄）")
    ap.add_argument("--repeats", type=int, default=3, help="計時幾次 Learn mode（取中位數）")
    ap.add_argument("--warmup", type=int, default=1, help="先跑幾次不計時")
    ap.add_argument("--threads", type=int, default=4, help="torch 執行緒（樹莓派 4 核；查找表也是 4）")
    ap.add_argument("--cgroup", default=None, help="例如 1G：每個子網路包在 systemd-run 的 cgroup 裡（禁用 swap）")
    ap.add_argument("--budget", default="1G", help="和估計比較用的記憶體預算（預設 1G）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="結果 JSON；預設 output/pi_learn/<主機>_<時間>.json")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        return measure(args)
    if not args.subnets:
        ap.error("請給至少一個匯出的子網路（.pth）")

    budget = _parse_size(args.budget)
    host = platform.node().split(".")[0] or "host"
    print(f"== {host}（{platform.machine()}，{platform.system()}），torch 執行緒 {args.threads}，"
          f"cgroup {args.cgroup or '不限制'}，warmup {args.warmup} + 計時 {args.repeats} 次 ==")
    if platform.machine() not in ("aarch64", "armv7l"):
        print("⚠ 不是樹莓派：時間和記憶體只用來檢查流程，不能當實測結果")
    print("開始前：", _sensors())

    results = []
    for path in args.subnets:
        print(f"-- {path} …", flush=True)
        r = run_one(path, args, budget)
        if "measured" in r:
            m = r["measured"]
            print(f"   T_learn {m['learn_s']:.1f} s（估計 {r['estimate']['learn_s']:.1f} s），"
                  f"峰值 RSS {_mib(m['peak_rss'])} MiB，耗時 {r['wall_s']:.0f} s", flush=True)
        else:
            print("   " + r["error"].replace("\n", "\n   "), flush=True)
        results.append(r)

    report(results, budget, args.cgroup)
    out = args.out or os.path.join(ROOT, "output", "pi_learn",
                                   f"{host}_{datetime.datetime.now():%Y%m%d-%H%M%S}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"host": host, "machine": platform.machine(), "system": platform.system(),
                   "args": {k: v for k, v in vars(args).items() if k != "child"},
                   "budget_bytes": budget, "results": results}, f, indent=1, ensure_ascii=False)
    out = os.path.abspath(out)
    print(f"結果：{os.path.relpath(out, ROOT) if out.startswith(ROOT + os.sep) else out}")


if __name__ == "__main__":
    main()
