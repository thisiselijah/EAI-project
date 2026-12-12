"""
learn_rockmate.py：Learn mode 的可訓練段用 Rockmate 壓進 1 GB（在樹莓派上執行）。

設定和 NAS 的 Learn mode 相同（src.nas.LearnMode、utils.memory.MemoryModel）：
batch 64、replay buffer 1500 筆 FP16、新舊 latent 不合併、SGD momentum。
權重和資料都是隨機的，只量記憶體和時間。

每個 ℓ 分兩個子 process：
  build  用 src.measured_cost.step_budget 把整個 process 的預算（預設 1 GiB）扣掉 reserve
         （Rockmate 自己的常駐記憶體）之後換算成每步預算，
         建 Rockmate 排程（存進快取）；量 PyTorch 原生和 Rockmate 的訓練步峰值與時間；
         靜態檢查排程、比對梯度、逐 op 比對實測和模擬的記憶體。
  run    新的 process 從快取載入排程，照 Learn mode 配置凍結段、可訓練段 + SGD、buffer、
         一次 Learn mode 的資料，跑幾步訓練，讀 VmHWM（整個 process 的峰值 RSS）。
         分開跑是因為 build 量 PyTorch 原生的訓練步時，峰值會遠超過 1 GB，會污染 VmHWM。
         run 也量載入 Rockmate 增加的 RSS（計算圖和排程的 Python 物件）。

reserve 要排程建好、載入後才量得到，所以迭代：第一輪用 --reserve-mib（預設 0），
之後把 reserve 設成上一輪量到的 Rockmate RSS，重建排程再跑，直到兩者差 ≤ 8 MiB（最多 --rounds 輪）。

用法（在 EAI-project 根目錄，要 uv sync --extra remat）：
  uv run --extra remat python -m utils.learn_rockmate                       # AutoFormer-S，ℓ = 9、6
  uv run --extra remat python -m utils.learn_rockmate --cuts 9 --steps 2
輸出：output/learn_rockmate/<時間>.json
"""

import argparse
import copy
import datetime
import gc
import json
import os
import subprocess
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MiB = 2**20
GiB = 2**30
N_TOKENS = 65


def _vm_bytes(field):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field):
                return int(line.split()[1]) * 1024
    return 0


def _cgroup():
    """這個 process 所在 cgroup 的上限、峰值和 OOM 次數（cgroup v2）；不在受限的 cgroup 裡就回傳空 dict"""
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
            out["events"] = dict(line.split() for line in f)
        return out
    except (OSError, IndexError, ValueError):
        return {}


def _setup(args):
    import torch

    from src.nas import OFFICIAL, Genome

    sys.path.insert(0, os.path.join(ROOT, "autoformer_cl"))
    from vit_subnet import SubnetViT, split_net

    torch.manual_seed(0)
    torch.set_num_threads(4)
    g = Genome(cut=args.cut, **OFFICIAL[args.model])
    net = SubnetViT(g.embed, g.mlp, g.heads)
    frozen, plastic = split_net(net, g.cut)
    del net
    gc.collect()
    frozen.eval().requires_grad_(False)
    return g, frozen, plastic


def _budget(g, args):
    from src.measured_cost import step_budget
    from utils.memory import MemoryModel

    return step_budget(g, int(args.total_gib * GiB), MemoryModel(batch=args.batch),
                       reserve_bytes=int(args.reserve_mib * MiB))


def build(args):
    """建排程並驗證；印出一行 JSON"""
    import torch
    import torch.nn.functional as F

    from utils.perf import _as_tensor_output
    from utils.remat import apply_remat
    from utils.sched_check import check_schedule, trace_memory

    g, frozen, plastic = _setup(args)
    del frozen
    budget = _budget(g, args)
    z = torch.randn(args.batch, N_TOKENS, g.embed)
    y = torch.randint(0, 50, (args.batch,))

    def loss_fn(out):
        return F.cross_entropy(_as_tensor_output(out), y)

    ref = copy.deepcopy(plastic)
    t0 = time.time()
    res = apply_remat(plastic, [z], budget, method="rockmate", solver=args.solver,
                      loss_fn=loss_fn, iters=args.steps, cache_dir=args.cache_dir)
    build_s = time.time() - t0
    rk = res.model.rk
    rep = check_schedule(rk.op_sched, budget // MiB * MiB)

    # 梯度和 PyTorch 一致（兩步）
    grads_ok = True
    for _ in range(2):
        res.model.zero_grad(set_to_none=True)
        ref.zero_grad(set_to_none=True)
        loss_fn(res.model(z)).backward()
        loss_fn(ref(z)).backward()
        grads_ok &= all(p.grad is not None and torch.allclose(p.grad, q.grad, rtol=1e-4, atol=1e-6)
                        for p, q in zip(plastic.parameters(), ref.parameters()))
    del ref

    def step():
        loss_fn(res.model(z)).backward()

    tr = trace_memory(rk, step)
    print(json.dumps({
        "step_budget": budget,
        "baseline_peak": res.baseline.peak_bytes, "baseline_step_s": res.baseline.step_ms / 1000,
        "rockmate_peak": res.stats.peak_bytes, "rockmate_step_s": res.stats.step_ms / 1000,
        "simulated_peak": res.simulated_peak, "time_ratio": res.time_ratio, "fits_step_budget": res.fits,
        "n_ops": rep.n_ops, "n_recomputed": rep.n_recomputed,
        "check_ok": rep.ok, "check": str(rep), "grads_ok": grads_ok,
        "trace_ok": tr.ok, "trace": str(tr), "trace_max_gap": tr.max_gap,
        "build_s": build_s,
    }))


def run(args):
    """從快取載入排程，照 Learn mode 跑；印出一行 JSON"""
    import torch
    import torch.nn.functional as F

    runtime = _vm_bytes("VmRSS:")  # Python + torch，還沒建模型

    from src.nas import LearnMode
    from utils.memory import MemoryModel
    from utils.remat import _rockmate, _Untuple

    g, frozen, plastic = _setup(args)
    mm, learn = MemoryModel(batch=args.batch), LearnMode(batch=args.batch)
    budget = _budget(g, args)
    example = torch.randn(args.batch, N_TOKENS, g.embed)
    gc.collect()
    rss0 = _vm_bytes("VmRSS:")
    t0 = time.time()
    rk = _rockmate(plastic, [example], budget, quiet=True, solver=args.solver, cache_dir=args.cache_dir)
    load_s = time.time() - t0
    del example
    gc.collect()
    rockmate_rss = _vm_bytes("VmRSS:") - rss0
    model = _Untuple(rk)
    opt = torch.optim.SGD(plastic.parameters(), lr=0.01, momentum=0.9)

    buffer = torch.randn(mm.buffer_size, N_TOKENS, g.embed, dtype=torch.float16)
    imgs = torch.randint(0, 255, (learn.new_images, 3, 128, 128), dtype=torch.uint8)
    gc.collect()
    t0 = time.time()
    with torch.no_grad():
        z_new = frozen(imgs.float() / 255)
    frozen_s = time.time() - t0
    z_old = buffer[torch.randperm(mm.buffer_size)[: learn.replay]]
    n_all = len(z_new) + len(z_old)
    labels = torch.randint(0, 50, (n_all,))
    hwm_setup = _vm_bytes("VmHWM:")

    times = []
    for s in range(args.warmup + args.steps):
        i = torch.randperm(n_all)[: args.batch]
        new, old = i[i < len(z_new)], i[i >= len(z_new)] - len(z_new)
        zb = torch.cat([z_new[new], z_old[old].float()])
        yb = torch.cat([labels[i[i < len(z_new)]], labels[i[i >= len(z_new)]]])
        t0 = time.time()
        loss = F.cross_entropy(model(zb), yb)
        opt.zero_grad(set_to_none=False)
        loss.backward()
        opt.step()
        if s >= args.warmup:
            times.append(time.time() - t0)
    print(json.dumps({
        "runtime_rss": runtime, "vmhwm_setup": hwm_setup, "vmhwm": _vm_bytes("VmHWM:"),
        "step_s": sum(times) / len(times), "frozen_s_per_image": frozen_s / learn.new_images,
        "load_s": load_s, "rockmate_rss": rockmate_rss, "loss": float(loss), "cgroup": _cgroup(),
    }))


def _child(phase, args, cut):
    cmd = [sys.executable, "-m", "utils.learn_rockmate", "--phase", phase, "--cut", str(cut),
           "--model", args.model, "--total-gib", str(args.total_gib), "--batch", str(args.batch),
           "--steps", str(args.steps), "--warmup", str(args.warmup), "--solver", args.solver,
           "--cache-dir", args.cache_dir, "--reserve-mib", str(args.reserve_mib)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("{")]
    if p.returncode != 0 or not lines:
        tail = "\n".join((p.stderr or p.stdout).splitlines()[-15:])
        return {"error": f"{phase} 失敗（exit {p.returncode}）\n{tail}"}
    return json.loads(lines[-1])


def main():
    ap = argparse.ArgumentParser(description="Learn mode + Rockmate 的樹莓派實測")
    ap.add_argument("--model", default="AutoFormer-S")
    ap.add_argument("--cuts", type=int, nargs="+", default=[9, 6])
    ap.add_argument("--total-gib", type=float, default=1.0, help="整個 process 的記憶體預算")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--solver", default="rotor", choices=["rotor", "rockmate"])
    ap.add_argument("--cache-dir", default="outputs/remat_cache")
    ap.add_argument("--reserve-mib", type=float, default=0.0,
                    help="第一輪從每步預算扣掉的 Rockmate 常駐記憶體（MiB）")
    ap.add_argument("--rounds", type=int, default=3, help="reserve 迭代的最多輪數")
    ap.add_argument("--out", default=None)
    ap.add_argument("--phase", choices=["build", "run"], help=argparse.SUPPRESS)
    ap.add_argument("--cut", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.phase == "build":
        return build(args)
    if args.phase == "run":
        return run(args)

    from utils.perf import pi_status

    out = args.out or os.path.join(
        ROOT, "output", "learn_rockmate", datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    results = []
    first_reserve = args.reserve_mib
    for cut in args.cuts:
        args.reserve_mib = first_reserve
        for rnd in range(1, args.rounds + 1):
            r = {"model": args.model, "cut": cut, "round": rnd, "reserve_mib": args.reserve_mib,
                 "total_gib": args.total_gib, "batch": args.batch, "solver": args.solver,
                 "status_before": pi_status()}
            print(f"== {args.model} ℓ={cut} 第 {rnd} 輪（reserve {args.reserve_mib:.0f} MiB）：build", flush=True)
            r["build"] = _child("build", args, cut)
            print(json.dumps(r["build"], ensure_ascii=False), flush=True)
            if "error" not in r["build"]:
                print(f"== {args.model} ℓ={cut} 第 {rnd} 輪：run", flush=True)
                r["run"] = _child("run", args, cut)
                print(json.dumps(r["run"], ensure_ascii=False), flush=True)
            r["status_after"] = pi_status()
            results.append(r)
            with open(out, "w") as f:
                json.dump(results, f, ensure_ascii=False, indent=1)
            u = r.get("run", {})
            if "rockmate_rss" not in u:
                break
            measured = u["rockmate_rss"] / MiB
            if abs(measured - args.reserve_mib) <= 8:
                break
            args.reserve_mib = round(measured)

    print(f"\n結果：{out}")
    for r in results:
        b, u = r["build"], r.get("run", {})
        head = f"ℓ={r['cut']} 第 {r['round']} 輪（reserve {r['reserve_mib']:.0f} MiB）"
        if "error" in b:
            print(f"{head}：{b['error']}")
            continue
        line = (f"{head}：每步預算 {b['step_budget'] / MiB:.0f} MiB｜PyTorch 峰值 {b['baseline_peak'] / MiB:.0f} MiB"
                f"、{b['baseline_step_s']:.2f} s｜Rockmate 峰值 {b['rockmate_peak'] / MiB:.0f} MiB"
                f"（模擬 {b['simulated_peak'] / MiB:.0f}）、{b['rockmate_step_s']:.2f} s、×{b['time_ratio']:.2f}"
                f"｜檢查 {'過' if b['check_ok'] else '沒過'}、梯度 {'一致' if b['grads_ok'] else '不一致'}"
                f"、逐 op {'過' if b['trace_ok'] else '沒過'}｜建構 {b['build_s']:.0f} s")
        if "error" in u:
            line += f"\n  run：{u['error']}"
        elif u:
            line += (f"\n  Learn mode：VmHWM {u['vmhwm'] / MiB:.0f} MiB（{'≤' if u['vmhwm'] <= args.total_gib * GiB else '>'}"
                     f" {args.total_gib:g} GiB；訓練前 {u['vmhwm_setup'] / MiB:.0f}、runtime {u['runtime_rss'] / MiB:.0f}）"
                     f"、Rockmate 常駐 {u['rockmate_rss'] / MiB:.0f} MiB"
                     f"、每步 {u['step_s']:.2f} s、凍結段 {u['frozen_s_per_image'] * 1000:.0f} ms/張、載入排程 {u['load_s']:.0f} s")
        print(line, f"｜溫度/時脈/降頻 {r['status_before']} → {r['status_after']}")

if __name__ == "__main__":
    main()
