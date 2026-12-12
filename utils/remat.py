"""
remat.py：在 CPU（Mac / Raspberry Pi）上依記憶體預算對訓練中的模型做 rematerialization。

對應 base paper Algorithm 1 第 9–13 行：候選子網路的訓練記憶體超過預算時，
用 remat 壓進預算，再量 remat 之後的訓練時間。

決定（2026-12-12）：對齊 base paper，remat 用 Rockmate（CPU 版，見 patches/rockmate-cpu.patch，
要 uv sync --extra remat）；torch.utils.checkpoint 只在 Rockmate 失敗時當備案。

做法（apply_remat，預設 method="auto"）：
  1. 先量原模型一次訓練步（forward + backward）的峰值記憶體，沒超過預算就不開 remat。
  2. 超過就用 Rockmate 求出 remat 排程。solver="rotor"（預設）用 PureRotor 的動態規劃，求解快；
     solver="rockmate" 用 PureRockmate（ILP），慢很多（Mac 上 2 個 block 就要約 4 分鐘）。
     建好的排程會先用 sched_check.check_schedule 靜態檢查（張量依賴、預算、洩漏、反向 op 次數）。
     給 cache_dir 的話，計算圖、op 實測結果和排程會存起來，同樣的結構不用再花幾分鐘建構和求解。
  3. Rockmate 失敗或找不到可行排程時，退回 torch.utils.checkpoint：
     由前往後逐個 block 開 checkpoint，直到峰值記憶體進入預算。

「預算」的定義：一次訓練步在「已常駐的記憶體」之外額外配置的峰值。
已常駐的部分是權重、梯度、optimizer 狀態、replay buffer 和 Python/PyTorch 本身，
不在這個預算裡。量測和預算換算在 perf.py（measure_step、step_budget）。

注意：
  - 模型必須是一般的 nn.Module，而且有 .blocks（SubnetViT 用 net.plastic(l)）。AutoFormer 的 super 模組會在 set_sample_config 時
    把切好的權重存成一般屬性，torch.export 會把它們當常數，梯度不會流回參數；
    要先把子網路匯出成獨立的 ViT 再交給 Rockmate。
  - 求解時間（Mac，2 個 DeiT-S block、batch 64）：PureRotor 約 20 秒，PureRockmate 約 4 分鐘；
    Pi 4 會更久。

用法：
  from utils.perf import step_budget, GiB
  from utils.remat import apply_remat
  budget = step_budget(1 * GiB, plastic, optimizer, extra_bytes=buffer_bytes, runtime_bytes=...)
  res = apply_remat(plastic, [z], budget)
  y = res.model(z)            # 和原模型一樣的輸出，照常 loss.backward()、optimizer.step()

示範（在 EAI-project 根目錄執行）：
  uv run python -m utils.remat --budget-ratio 0.5
"""

import argparse
import contextlib
import copy
import hashlib
import inspect
import io
import pickle
import platform
import sys
import threading
import time
import types
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from utils.perf import MiB, StepStats, default_loss, measure_step


# =====================================================================
# 備案：block 層級的 torch.utils.checkpoint
# =====================================================================


def find_blocks(model: nn.Module, attr: Optional[str] = None) -> Sequence[nn.Module]:
    """找出要做 checkpoint 的 block 序列：預設找名為 blocks 的 Sequential / ModuleList"""
    if attr is not None:
        blocks = model.get_submodule(attr)
    elif hasattr(model, "blocks"):
        blocks = model.blocks
    else:
        raise ValueError("找不到 model.blocks，請用 blocks_attr 指定 block 序列的名稱")
    if not isinstance(blocks, (nn.Sequential, nn.ModuleList)):
        raise ValueError(
            f"block 序列必須是 nn.Sequential 或 nn.ModuleList，而不是 {type(blocks)}"
        )
    return list(blocks)


def _checkpointed_forward(self, *args, **kwargs):
    # 不經過 __call__，直接呼叫類別的 forward，避免遞迴
    fwd = type(self).forward.__get__(self)
    if not torch.is_grad_enabled():
        return fwd(*args, **kwargs)
    return checkpoint(fwd, *args, use_reentrant=False, **kwargs)


def set_checkpoint(blocks: Sequence[nn.Module], k: int):
    """前 k 個 block 開 checkpoint，其餘關閉。直接改實例的 forward，參數名稱不變"""
    for i, blk in enumerate(blocks):
        if i < k:
            blk.forward = types.MethodType(_checkpointed_forward, blk)
        elif "forward" in blk.__dict__:
            del blk.forward


# =====================================================================
# 主介面
# =====================================================================


class _Untuple(nn.Module):
    """讓 Rockmate 模組的輸出和原模型一致（Rockmate 一律回傳 tuple）"""

    def __init__(self, rk):
        super().__init__()
        self.rk = rk

    def forward(self, *args, **kwargs):
        y = self.rk(*args, **kwargs)
        return y[0] if isinstance(y, tuple) and len(y) == 1 else y

    def zero_grad(self, set_to_none: bool = False):
        self.rk.zero_grad(set_to_none=set_to_none)


@dataclass
class RematResult:
    model: nn.Module  # 拿來訓練的模組，輸出和原模型相同
    method: str  # "none" | "rockmate" | "checkpoint"
    budget: int
    baseline: StepStats  # 不做 remat 的量測
    stats: StepStats  # 套用 remat 之後的量測
    fits: bool  # stats.peak_bytes <= budget
    checkpointed_blocks: int = 0  # method == "checkpoint" 時開了幾個 block
    simulated_peak: Optional[int] = None  # Rockmate 自己模擬的峰值
    notes: list = field(default_factory=list)

    @property
    def time_ratio(self) -> float:
        """remat 之後的時間 / 原本的時間：成本模型要用的 remat 倍率"""
        return self.stats.step_ms / self.baseline.step_ms

    def __str__(self):
        s = (
            f"method={self.method} | budget {self.budget / MiB:.1f} MiB | "
            f"baseline {self.baseline} | remat {self.stats} | "
            f"time x{self.time_ratio:.2f} | fits={self.fits}"
        )
        if self.method == "checkpoint":
            s += f" | checkpointed blocks={self.checkpointed_blocks}"
        if self.simulated_peak is not None:
            s += f" | Rockmate simulated {self.simulated_peak / MiB:.1f} MiB"
        return s


SOLVERS = ("rotor", "rockmate")


# 快取格式或 Rockmate 行為改變時加一，讓舊的快取失效
CACHE_VERSION = 1
_PATCH = Path(__file__).resolve().parents[1] / "patches" / "rockmate-cpu.patch"


def _graph_key(model, inputs) -> str:
    """
    rkgb 的計算圖和 op 實測時間只取決於模型結構、輸入形狀和這台機器，跟預算、求解器無關。
    key 包含：模型的 repr、參數和 buffer 的名稱與形狀、各模組類別的原始碼、輸入形狀、
    torch 版本、CPU 架構、Rockmate CPU patch 的內容。
    """
    h = hashlib.sha256()

    def add(*xs):
        for x in xs:
            h.update(str(x).encode())
            h.update(b"\0")

    add(CACHE_VERSION, torch.__version__, platform.machine(), platform.node(), repr(model))
    for n, t in list(model.named_parameters()) + list(model.named_buffers()):
        add(n, tuple(t.shape), t.dtype, t.requires_grad)
    for cls in sorted({type(m) for m in model.modules()}, key=lambda c: c.__qualname__):
        try:
            add(cls.__module__, cls.__qualname__, inspect.getsource(cls))
        except (OSError, TypeError):
            add(cls.__module__, cls.__qualname__)
    for t in inputs:
        add(tuple(t.shape), t.dtype, t.requires_grad)
    if _PATCH.exists():
        add(_PATCH.read_bytes())
    return h.hexdigest()[:20]


def _deep(fn, *args):
    """
    在大 stack 的執行緒裡執行 fn（pickle / unpickle rkgb 的計算圖用）。
    計算圖的節點互相參照，pickle 會一路遞迴下去；AutoFormer-S 的可訓練段就會超過預設的遞迴上限。
    只在主執行緒調高上限可能讓 C stack 溢位，所以另開 stack 512 MiB 的執行緒。
    """
    out, err = [], []

    def run():
        sys.setrecursionlimit(1_000_000)
        try:
            out.append(fn(*args))
        except BaseException as e:  # noqa: BLE001  傳回主執行緒再丟出
            err.append(e)

    old_stack, old_limit = threading.stack_size(), sys.getrecursionlimit()
    threading.stack_size(512 * MiB)
    try:
        t = threading.Thread(target=run)
        t.start()
        t.join()
    finally:
        threading.stack_size(old_stack)
        sys.setrecursionlimit(old_limit)
    if err:
        raise err[0]
    return out[0] if out else None


def _load(path):
    with open(path, "rb") as f:
        return _deep(pickle.load, f)


def _strip(rkgb_res):
    """
    要存進快取的計算圖：拿掉 original_mod（整個模型和權重）和 example_inputs（建圖用的輸入）。
    它們只有 rkgb 建圖時用到；存進去的話，載入時會多出一份權重（AutoFormer-S ℓ=9 約 28 MiB、
    ℓ=6 約 49 MiB）和一份輸入（約 6 MiB），一直佔著記憶體。
    """
    res = copy.copy(rkgb_res)
    res.original_mod = None
    res.example_inputs = None
    return res


def _load_or_drop(path):
    """讀快取；檔案壞掉（例如寫到一半）就警告、刪掉，回傳 None 讓呼叫端重新建構"""
    try:
        return _load(path)
    except Exception as e:  # noqa: BLE001
        warnings.warn(f"Rockmate 快取 {path.name} 讀不出來（{type(e).__name__}），刪掉重建")
        path.unlink(missing_ok=True)
        return None


def _save(obj, path):
    """存快取；失敗只警告（快取是選用的），並刪掉寫到一半的檔案"""
    tmp = path.with_suffix(".tmp")
    try:
        with open(tmp, "wb") as f:
            _deep(pickle.dump, obj, f)
        tmp.replace(path)
    except Exception as e:  # noqa: BLE001
        tmp.unlink(missing_ok=True)
        warnings.warn(f"Rockmate 快取沒存成（{type(e).__name__}: {e}），下次會重新建構")


def _rockmate(model, inputs, budget, quiet, solver, cache_dir=None, check=True):
    """
    建 Rockmate 模組。cache_dir 不是 None 時：
      - rkgb 的計算圖和 op 實測結果存成 <key>_rkgb_res.pkl（求解前存，跟預算無關）；
      - 求出的排程存成 <key>_<solver>_<budget>_sched.pkl。
    同樣的模型和輸入形狀再來一次就不用重新實測；預算也一樣的話，連求解都省了。
    check=True 時，用 sched_check.check_schedule 靜態檢查排程，沒通過就丟出例外。
    預算先無條件捨去到整數 MiB 再求解：排程仍在原預算內，而量出來的預算每次會差幾 KB，
    捨去後快取的 key 才會一致。
    """
    from rockmate import PureRockmate, PureRotor

    cls = {"rotor": PureRotor, "rockmate": PureRockmate}[solver]
    inputs = list(inputs)
    budget = int(budget) // MiB * MiB
    graph_path = sched_path = None
    if cache_dir is not None:
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        key = _graph_key(model, inputs)
        graph_path = cache / f"{key}_rkgb_res.pkl"
        sched_path = cache / f"{key}_{solver}_{budget}_sched.pkl"

    out = io.StringIO()
    ctx = contextlib.redirect_stdout(out) if quiet else contextlib.nullcontext()
    with ctx:
        rkgb_res = None
        if graph_path is not None and graph_path.exists():
            rkgb_res = _load_or_drop(graph_path)
            if rkgb_res is not None:
                if rkgb_res.original_mod is not None:  # 舊格式帶著整個模型和輸入：轉存成新格式
                    _save(_strip(rkgb_res), graph_path)
                rkgb_res.original_mod = model  # 只有 rkgb 建圖時用到；指回現有的模型，不留第二份權重
                rkgb_res.example_inputs = None
        rk = cls(model, inputs, budget=budget, device="cpu", rkgb_res=rkgb_res,
                 solve_sched=False)
        if graph_path is not None and rkgb_res is None:
            _save(_strip(rk.rkgb_res), graph_path)
        sched = _load_or_drop(sched_path) if sched_path is not None and sched_path.exists() else None
        if sched is not None:
            rk.op_sched = sched
        else:
            rk.solve_sched(recursive=True)
            if rk.op_sched is None:
                raise RuntimeError("Rockmate 找不到符合預算的排程")
            if sched_path is not None:
                _save(rk.op_sched, sched_path)
        rk.get_compiled_fct()
    if check:
        from utils.sched_check import check_schedule

        rep = check_schedule(rk.op_sched, budget)
        if not rep.ok:
            raise RuntimeError(str(rep))
    return rk


def apply_remat(
    model: nn.Module,
    inputs: Sequence[torch.Tensor],
    budget: int,
    method: str = "auto",
    solver: str = "rotor",
    loss_fn: Callable = default_loss,
    blocks_attr: Optional[str] = None,
    quiet: bool = True,
    iters: int = 5,
    cache_dir: Optional[str] = None,
) -> RematResult:
    """
    讓 model 的一次訓練步（在 inputs 上）壓進 budget bytes。

    method：
      "auto"       （預設）沒超過預算就不做；超過先試 Rockmate，失敗再退回 checkpoint
      "checkpoint" 沒超過預算就不做；超過就只用 block 層級的 torch.utils.checkpoint
      "rockmate"   只用 Rockmate
      "none"       不做 remat，只量測
    solver："rotor"（PureRotor，預設，快）或 "rockmate"（PureRockmate，ILP，慢）。
    inputs 要和實際訓練時的形狀（尤其 batch size）相同，Rockmate 的排程是依這個形狀求的。
    cache_dir：Rockmate 的計算圖、op 實測結果和排程存在這裡，下次同樣的模型和輸入形狀直接載入
    （見 _rockmate）。快取綁定這台機器，換機器會重新實測。
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver 要是 {SOLVERS} 之一")
    if any(t.is_cuda for t in inputs) or any(p.is_cuda for p in model.parameters()):
        raise ValueError("remat.py 是給 CPU 用的；模型和輸入都要在 CPU 上")
    model.train()
    inputs = list(inputs)
    baseline = measure_step(model, inputs, loss_fn, iters=iters)

    def result(m, name, stats, **kw):
        return RematResult(
            m, name, budget, baseline, stats, stats.peak_bytes <= budget, **kw
        )

    if method == "none" or (method in ("auto", "checkpoint") and baseline.peak_bytes <= budget):
        return result(model, "none", baseline)

    notes = []
    if method in ("auto", "rockmate"):
        try:
            rk = _rockmate(model, inputs, budget, quiet, solver, cache_dir=cache_dir)
            wrapped = _Untuple(rk)
            stats = measure_step(wrapped, inputs, loss_fn, iters=iters)
            res = result(
                wrapped, "rockmate", stats, simulated_peak=int(rk.op_sched.peak_mem)
            )
            res.notes.append(f"solver={solver}")
            if res.fits or method == "rockmate":
                return res
            notes.append(f"Rockmate 實測峰值 {stats.peak_bytes / MiB:.1f} MiB 超過預算")
        except Exception as e:  # noqa: BLE001  Rockmate 失敗就退回 checkpoint
            if method == "rockmate":
                raise
            notes.append(f"Rockmate 失敗：{type(e).__name__}: {e}")

    # 由前往後逐個 block 開 checkpoint，直到進入預算
    blocks = find_blocks(model, blocks_attr)
    stats = baseline
    k = 0
    for k in range(1, len(blocks) + 1):
        set_checkpoint(blocks, k)
        stats = measure_step(model, inputs, loss_fn, iters=iters)
        if stats.peak_bytes <= budget:
            break
    return result(model, "checkpoint", stats, checkpointed_blocks=k, notes=notes)


# =====================================================================
# 示範：DeiT 結構的後段（Plastic），模擬 Learn mode 的一次訓練步
# =====================================================================


class _Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_ratio * dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(mlp_ratio * dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        h = self.heads
        qkv = self.qkv(self.norm1(x)).reshape(B, N, 3, h, C // h).permute(2, 0, 3, 1, 4)
        attn = (qkv[0] @ qkv[1].transpose(-2, -1)) * (C // h) ** -0.5
        y = (attn.softmax(dim=-1) @ qkv[2]).transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(y)
        return x + self.fc2(self.act(self.fc1(self.norm2(x))))


class DemoPlastic(nn.Module):
    """第 l+1..L 層 + LayerNorm + 平均池化 + 分類頭"""

    def __init__(self, depth=4, dim=384, heads=6, classes=50):
        super().__init__()
        self.blocks = nn.Sequential(*[_Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, classes)

    def forward(self, z):
        return self.head(self.norm(self.blocks(z))[:, 1:].mean(dim=1))


def main():
    ap = argparse.ArgumentParser(
        description="remat 示範：DeiT-S 結構的後段，128×128 輸入（65 tokens）"
    )
    ap.add_argument("--depth", type=int, default=4, help="要訓練的 block 數（L - l）")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--tokens", type=int, default=65)
    ap.add_argument(
        "--budget-ratio", type=float, default=0.5, help="預算 = 原本峰值 × 這個比例"
    )
    ap.add_argument(
        "--method", default="auto", choices=["auto", "rockmate", "checkpoint", "none"]
    )
    ap.add_argument("--solver", default="rotor", choices=list(SOLVERS))
    ap.add_argument("--verbose", action="store_true", help="顯示 Rockmate 求解過程")
    ap.add_argument("--cache-dir", default="outputs/remat_cache",
                    help="Rockmate 排程快取的目錄；給空字串就不快取")
    args = ap.parse_args()

    torch.manual_seed(0)
    model = DemoPlastic(args.depth, args.dim, args.heads)
    z = torch.randn(args.batch, args.tokens, args.dim)
    base = measure_step(model, [z])
    budget = int(base.peak_bytes * args.budget_ratio)
    print(f"原本：{base}；預算 {budget / MiB:.1f} MiB")
    t0 = time.time()
    res = apply_remat(
        model,
        [z],
        budget,
        method=args.method,
        solver=args.solver,
        quiet=not args.verbose,
        cache_dir=args.cache_dir or None,
    )
    print(f"套用 remat 耗時 {time.time() - t0:.0f} s")
    print(res)
    for n in res.notes:
        print("  -", n)


if __name__ == "__main__":
    main()
