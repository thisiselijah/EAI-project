"""
sched_check.py：檢查 Rockmate 的 remat 排程是否正確。

Rockmate 的排程是一串 op（Compute(FWD/BWD[...])、Delete(...)），可以逐個 op 走一遍檢查，
不必相信 Rockmate 自己的模擬。這裡獨立重算每個 op 之後哪些張量還活著，再檢查：

靜態檢查（不執行模型，幾秒內完成；apply_remat 每次建好排程都會跑）
  1. missing_input  每個 Compute 執行時，它需要的張量（rkgb 的 deps_real）都還活著。
                    反向要用的 activation 不是保留著，就是在那之前重算過。
  2. budget         依排程累加的峰值 ≤ 預算。
     peak_mismatch  這個峰值和 Rockmate 自己算的（op_sched.peak_mem）一致。
  3. leak           一步結束後，活著的張量和一步開始前相同：沒有遺留，也沒有少掉。
  4. bwd_count      每個反向 op 剛好執行一次（少了梯度會缺，多了梯度會重複累加）；
     fwd_missing    每個前向 op 至少執行一次。

執行時檢查（要在 Linux 上實際跑一步，見 trace_memory）
  5. 梯度和 PyTorch 一致（自我測試裡比對兩步）。
  6. 逐個 op 比對 mallinfo2 實測記憶體和排程模擬的記憶體。§4.2 的 del_base bug
     （linear 輸出的 base 沒被釋放）就是這種比對抓到的：實測比模擬多約 110 MiB。

峰值的定義和 Rockmate 相同：活著的張量加上 op 執行時的額外用量（overhead），
不含介面張量（模型的輸入、輸出和輸出的梯度）。參數的梯度也不在裡面。

自我測試（在 EAI-project 根目錄，要裝 --extra remat）：
  uv run --extra remat python -m utils.sched_check
  會建一個小排程並檢查它，再故意改壞排程（刪掉前向 op、刪掉 Delete、重複反向 op、
  壓低預算），確認每一種錯誤都抓得到；在 Linux 上也會跑執行時比對。
"""

import argparse
import collections
import copy
import gc
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

from utils.perf import MiB

CATEGORIES = (
    "missing_input", "budget", "peak_mismatch", "leak", "bwd_count", "fwd_missing", "unknown_op",
)


@dataclass
class ScheduleReport:
    peak: float  # 依排程獨立算出的峰值（bytes）
    rockmate_peak: float  # Rockmate 記錄的峰值（op_sched.peak_mem）
    budget: Optional[float]
    n_ops: int
    n_recomputed: int  # 前向 op 多執行的次數（重算）
    errors: list = field(default_factory=list)  # (類別, 說明)
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def categories(self) -> set:
        return {c for c, _ in self.errors}

    def __str__(self):
        b = f"，預算 {self.budget / MiB:.1f} MiB" if self.budget is not None else ""
        s = (
            f"排程檢查{'通過' if self.ok else '失敗'}：{self.n_ops} 個 op，重算 {self.n_recomputed} 次，"
            f"峰值 {self.peak / MiB:.1f} MiB（Rockmate 記錄 {self.rockmate_peak / MiB:.1f} MiB）{b}"
        )
        for c, msg in self.errors[:20]:
            s += f"\n  [{c}] {msg}"
        if len(self.errors) > 20:
            s += f"\n  ……另有 {len(self.errors) - 20} 個錯誤"
        for msg in self.warnings[:5]:
            s += f"\n  （警告）{msg}"
        return s


def _is_loss(cnode) -> bool:
    return "loss" in cnode.name


def check_schedule(op_sched, budget: Optional[float] = None, tol_bytes: float = 1.0) -> ScheduleReport:
    """
    靜態檢查一個 Rockmate 排程（rk.op_sched）。不執行模型。
    budget：Rockmate 的預算（bytes）；None 就不檢查預算。
    """
    from rockmate.op_schedule import ComputeOp, DeleteOp

    ops = op_sched.op_list
    interfaces = op_sched.interfaces
    interface_names = set(op_sched.interface_names)
    mem = {name: a.mem for name, a in op_sched.dict_alloc.items()}

    alive = {name: False for name in mem}
    alive.update(op_sched.init_alive_status)
    start = {k: v for k, v in alive.items() if k not in interface_names}
    for a in interfaces["input_data_anodes"]:
        alive[a.name] = True

    errors, warnings = [], []
    cur = sum(mem[k] for k, v in alive.items() if v and k not in interface_names)
    save, overhead = [], []
    runs = collections.Counter()

    def set_alive(name, value):
        nonlocal cur
        if name not in alive:
            alive[name] = False
        if alive[name] != value and name not in interface_names:
            cur += mem.get(name, 0) * (1 if value else -1)
        alive[name] = value

    for i, op in enumerate(ops):
        if op.disabled:
            if i == op_sched.loss_idx:
                for a in interfaces["output_grad_anodes"]:
                    set_alive(a.name, True)
        elif isinstance(op, ComputeOp):
            c = op.target
            runs[c.name] += 1
            missing = sorted(a.name for a in c.deps_real if not alive.get(a.name, False))
            if missing:
                errors.append(("missing_input", f"#{i} {op!r}：需要的張量還沒算出或已刪除：{missing}"))
            for a in c.users:
                if a.allocation_type == "phantoms" and op.fast_forward:
                    continue
                set_alive(a.name, True)
        elif isinstance(op, DeleteOp):
            name = op.target.name
            if not alive.get(name, False):
                warnings.append(f"#{i} {op!r}：刪除時已經不存在")
            set_alive(name, False)
        else:
            errors.append(("unknown_op", f"#{i} 不支援的 op 類型 {type(op).__name__}"))
        save.append(cur)
        overhead.append(0 if op.disabled else (op.overhead or 0))

    peak = max((s + o for s, o in zip(save, overhead)), default=0)
    rockmate_peak = float(op_sched.peak_mem)

    # 2. 預算，以及和 Rockmate 自己算的峰值比對
    if budget is not None and peak > budget + tol_bytes:
        errors.append(("budget", f"峰值 {peak / MiB:.2f} MiB 超過預算 {budget / MiB:.2f} MiB"))
    if abs(peak - rockmate_peak) > tol_bytes:
        errors.append((
            "peak_mismatch",
            f"獨立算出的峰值 {peak / MiB:.2f} MiB 和 Rockmate 記錄的 {rockmate_peak / MiB:.2f} MiB 不同",
        ))

    # 3. 一步結束後的狀態要和開始前相同
    for k, before in start.items():
        after = alive.get(k, False)
        if after and not before:
            errors.append(("leak", f"{k}（{mem.get(k, 0) / MiB:.2f} MiB）一步結束後還活著"))
        elif before and not after:
            errors.append(("leak", f"{k} 一步開始前活著，結束後被刪掉了，下一步會缺"))

    # 4. 每個反向 op 剛好一次，每個前向 op 至少一次
    n_recomputed = 0
    for c in op_sched.cluster.list_cnodes:
        if _is_loss(c):
            continue
        n = runs.get(c.name, 0)
        if c.is_fwd:
            if n == 0:
                errors.append(("fwd_missing", f"{c.name} 沒有執行"))
            n_recomputed += max(n - 1, 0)
        elif n != 1:
            errors.append(("bwd_count", f"{c.name} 執行了 {n} 次（應該剛好 1 次）"))

    return ScheduleReport(peak, rockmate_peak, budget, len(ops), n_recomputed, errors, warnings)


# =====================================================================
# 執行時檢查：逐個 op 比對實測和模擬的記憶體
# =====================================================================


@dataclass
class MemoryTrace:
    rows: list  # (op 編號, op 名稱, 模擬 bytes, 實測 bytes)，都相對於一步開始前
    sim_peak: float
    real_peak: float  # 整步取樣到的峰值（下限）
    tolerance: float

    @property
    def max_gap(self) -> float:
        return max((r - s for _, _, s, r in self.rows), default=0.0)

    @property
    def ok(self) -> bool:
        return self.max_gap <= self.tolerance and self.real_peak <= self.sim_peak + self.tolerance

    def __str__(self):
        worst = max(self.rows, key=lambda r: r[3] - r[2])
        return (
            f"執行時比對{'通過' if self.ok else '失敗'}：{len(self.rows)} 個 op，"
            f"模擬峰值 {self.sim_peak / MiB:.1f} MiB，實測峰值 {self.real_peak / MiB:.1f} MiB；"
            f"實測最多比模擬多 {self.max_gap / MiB:.1f} MiB（#{worst[0]} {worst[1][:50]}），"
            f"容許 {self.tolerance / MiB:.1f} MiB"
        )


def trace_memory(rk, step: Callable[[], object], tolerance: Optional[float] = None) -> MemoryTrace:
    """
    執行 step()（用 rk 跑一次完整的訓練步）兩次：第一次暖身（Rockmate 第一步會走初始化路徑），
    第二次在每個 op 之後記錄 mallinfo2，和 op_sched.save_mem 比對。只支援 Linux。

    容許的差距預設是「參數梯度的大小 + 模擬峰值的 5%」：參數梯度由 autograd 配置，
    不在 Rockmate 的模擬裡。
    """
    from utils.perf import malloc_bytes, peak_memory

    sched = rk.op_sched
    index = {id(op): i for i, op in enumerate(sched.op_list)}
    sim_after = sched.save_mem
    sim_peak = float(max(sched.save_mem + sched.overhead))
    if tolerance is None:
        grads = sum(p.numel() * p.element_size()
                    for p in rk.original_mod.parameters() if p.requires_grad)
        tolerance = grads + 0.05 * sim_peak

    step()
    rk.zero_grad()
    gc.collect()

    records = []
    orig = type(rk)._exec

    def _exec(op, disable=False):
        orig(rk, op, disable)
        records.append((id(op), malloc_bytes()))

    object.__setattr__(rk, "_exec", _exec)
    try:
        base = malloc_bytes()
        _, _, real_peak = peak_memory(step)
    finally:
        object.__delattr__(rk, "_exec")

    rows = []
    for oid, now in records:
        i = index.get(oid)
        if i is not None:
            rows.append((i, repr(sched.op_list[i]), float(sim_after[i]), float(now - base)))
    if not rows:
        raise RuntimeError("沒有記錄到任何排程裡的 op，Rockmate 的執行方式可能改了")
    return MemoryTrace(rows, sim_peak, float(real_peak), float(tolerance))


# =====================================================================
# 自我測試：故意改壞排程，確認每種錯誤都抓得到
# =====================================================================


def _mutant(op_sched, op_list, loss_idx=None):
    s = copy.copy(op_sched)
    s.op_list = op_list
    if loss_idx is not None:
        s.loss_idx = loss_idx
    return s


def mutation_tests(op_sched, budget):
    """回傳 [(改法, 預期的錯誤類別, 實際抓到的類別, 是否抓到)]"""
    from rockmate.op_schedule import ComputeOp, DeleteOp

    ops = list(op_sched.op_list)
    L = op_sched.loss_idx
    out = []

    def run(name, expect, s, b=budget):
        got = check_schedule(s, b).categories()
        out.append((name, expect, sorted(got), expect in got))

    # 刪掉第一個有使用者的前向 op：之後用到它輸出的 op 會缺輸入
    i = next(i for i, op in enumerate(ops) if isinstance(op, ComputeOp) and not op.disabled
             and op.target.is_fwd and any(a.users_real for a in op.target.users))
    run(f"刪掉 #{i} {ops[i]!r}", "missing_input",
        _mutant(op_sched, ops[:i] + ops[i + 1:], L - 1 if i < L else L))

    # 刪掉最後一個 Delete：那個張量一步結束後還活著
    i = max(i for i, op in enumerate(ops) if isinstance(op, DeleteOp) and not op.disabled)
    run(f"刪掉 #{i} {ops[i]!r}", "leak", _mutant(op_sched, ops[:i] + ops[i + 1:]))

    # 重複最後一個反向 op：梯度會累加兩次
    i = max(i for i, op in enumerate(ops) if isinstance(op, ComputeOp) and not op.disabled
            and not op.target.is_fwd)
    run(f"重複 #{i} {ops[i]!r}", "bwd_count", _mutant(op_sched, ops[:i + 1] + ops[i:]))

    # 把一個前向 op 搬到反向之後：反向要用的 activation 還沒算出
    i = next(i for i, op in enumerate(ops) if isinstance(op, ComputeOp) and not op.disabled
             and op.target.is_fwd and i > 0)
    moved = ops[:i] + ops[i + 1:] + [ops[i]]
    run(f"把 #{i} {ops[i]!r} 搬到最後", "missing_input", _mutant(op_sched, moved, L - 1))

    # 預算壓到峰值的 90%
    rep = check_schedule(op_sched, budget)
    run("預算改成峰值的 90%", "budget", op_sched, 0.9 * rep.peak)
    return out


def main():
    ap = argparse.ArgumentParser(description="Rockmate 排程檢查的自我測試")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--heads", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tokens", type=int, default=65)
    ap.add_argument("--budget-ratio", type=float, default=0.5)
    ap.add_argument("--solver", default="rotor", choices=["rotor", "rockmate"])
    ap.add_argument("--cache-dir", default="outputs/remat_cache")
    ap.add_argument("--no-runtime", action="store_true", help="不跑執行時比對")
    args = ap.parse_args()

    from utils.perf import measure_step
    from utils.remat import DemoPlastic, _rockmate

    torch.manual_seed(0)
    model = DemoPlastic(args.depth, args.dim, args.heads)
    z = torch.randn(args.batch, args.tokens, args.dim)
    budget = int(measure_step(model, [z], iters=1).peak_bytes * args.budget_ratio)
    ref = copy.deepcopy(model)
    rk = _rockmate(model, [z], budget, quiet=True, solver=args.solver,
                   cache_dir=args.cache_dir, check=False)
    budget = budget // MiB * MiB  # _rockmate 求解時用的預算

    rep = check_schedule(rk.op_sched, budget)
    print(rep)

    print("\n故意改壞排程，確認抓得到：")
    caught = True
    for name, expect, got, ok in mutation_tests(rk.op_sched, budget):
        caught &= ok
        print(f"  {'抓到' if ok else '沒抓到'}  {name}：預期 {expect}，實際 {got}")

    def step(m=None):
        y = (m or rk)(z)
        y = y[0] if isinstance(y, tuple) else y
        y.square().mean().backward()

    # 數值正確：兩步的梯度都和 PyTorch 一致（第一步走 Rockmate 的初始化路徑）
    grads_ok = True
    for _ in range(2):
        rk.zero_grad()
        ref.zero_grad()
        step()
        step(ref)
        grads_ok &= all(p.grad is not None and torch.allclose(p.grad, q.grad, rtol=1e-4, atol=1e-6)
                        for p, q in zip(model.parameters(), ref.parameters()))
    print(f"\n梯度和 PyTorch {'一致' if grads_ok else '不一致'}（兩步）")

    trace_ok = True
    if not args.no_runtime:

        try:
            tr = trace_memory(rk, step)
            print("\n" + str(tr))
            trace_ok = tr.ok
        except RuntimeError as e:
            print(f"\n略過執行時比對：{e}")

    ok = rep.ok and caught and grads_ok and trace_ok
    print(f"\n{'全部通過' if ok else '有檢查沒通過'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
