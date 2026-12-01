"""
block_lut.py：在 Pi 4 上量 AutoFormer 每種 block 的時間，做成 NAS 成本模型的查找表。

成本模型用「把子網路每個 block 的時間加總」估計 T_train，所以要先量每種 block：
  - 搜尋空間：tiny / small / base 三個 supernet，block 由 (embed, mlp ratio, heads) 決定，共 57 種
  - 每種 block 量兩種時間（輸入 128×128 → 65 tokens）：
      fwd_nograd_ms  凍結段：只做前向（no_grad），決定 Learn mode 算 latent 的時間
      train_ms       可訓練段：前向 + 反向，決定 T_train
      sgd_ms         這個 block 的參數做一次 SGD（momentum）更新
      peak_act_mib   一次訓練步額外配置的峰值（activation + 暫存），需要 rkgb（uv sync --extra remat）
  - 固定成本：patch embedding（前向）、norm + pooling + 分類頭（前向 + 反向），依 embed 維度量

量測的是「實體化後的獨立 block」（一般 nn.Linear / nn.LayerNorm），也就是部署到 Pi 上的形狀，
不是 supernet 裡切 view 的版本。結構照抄 AutoFormer（--change_qk --relative_position：
pre-norm、每個 head 64 維、K / V 各一組 2D 相對位置編碼、GELU）；用 --verify 檢查兩者輸出一致。

用法（在 EAI-project 根目錄）：
  uv run python -m utils.block_lut --verify           # 先驗證獨立 block 和 AutoFormer 逐值一致
  uv run python -m utils.block_lut --quick            # 每個 supernet 只量 1 種 block，試跑
  uv run python -m utils.block_lut                    # 全部 57 種 block + 固定成本
  # 正式量測：限制 1 GB、關掉 swap（Pi 是 8 GB 版，不限制的話數字沒有意義）
  sudo systemd-run --scope -p MemoryMax=1G -p MemorySwapMax=0 --uid=$USER \
      $HOME/.local/bin/uv run python -m utils.block_lut

輸出：output/block_lut/<主機>_<時間>.csv（每量完一列就寫入）和同名 .json（環境、溫度、降頻）。
中斷後加 --resume <csv> 會略過已量過的列，接著量。

量測慣例（和 utils/perf.py 相同）：先 warm-up 3 步，之後梯度常駐（zero_grad(set_to_none=False)），
每次分開計時、取中位數。block 的輸入設 requires_grad，所以 train_ms 含「對輸入的梯度」，
對應可訓練段中間的 block；第 ℓ+1 層（可訓練段第一層）其實不需要這部分，會稍微高估。
"""

import argparse
import csv
import datetime
import itertools
import json
import os
import platform
import socket
import subprocess
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HEAD_DIM = 64  # AutoFormer 在 change_qkv=True 時每個 head 固定 64 維
MAX_REL = 14  # 相對位置編碼的最大距離（官方設定）
MiB = 1024**2

# Cream/AutoFormer/experiments/supernet/supernet-{T,S,B}.yaml
SUPERNETS = {
    "tiny": dict(super=dict(embed=256, mlp=4.0, heads=4),
                 embed=[192, 216, 240], mlp=[3.5, 4.0], heads=[3, 4]),
    "small": dict(super=dict(embed=448, mlp=4.0, heads=7),
                  embed=[320, 384, 448], mlp=[3.0, 3.5, 4.0], heads=[5, 6, 7]),
    "base": dict(super=dict(embed=640, mlp=4.0, heads=10),
                 embed=[528, 576, 624], mlp=[3.0, 3.5, 4.0], heads=[9, 10]),
}

FIELDS = [
    "kind", "supernet", "embed", "mlp_ratio", "heads", "tokens", "batch", "params",
    "fwd_nograd_ms", "train_ms", "sgd_ms", "peak_act_mib",
    "temp_c", "arm_mhz", "throttled",
]


# =====================================================================
# 獨立的 AutoFormer 模組（只依賴 torch）
# =====================================================================


def rel_pos_index(n_tokens, max_rel=MAX_REL):
    """AutoFormer RelativePosition2D_super 的查表索引；n_tokens 含 cls token（cls 用第 0 列）"""
    n = n_tokens - 1
    side = int(n**0.5)
    r = torch.arange(n)
    dv = (r[None, :] // side - r[:, None] // side).clamp(-max_rel, max_rel) + max_rel + 1
    dh = (r[None, :] % side - r[:, None] % side).clamp(-max_rel, max_rel) + max_rel + 1
    dv = F.pad(dv, (1, 0, 1, 0), "constant", 0).long()
    dh = F.pad(dh, (1, 0, 1, 0), "constant", 0).long()
    return dv, dh


class Attention(nn.Module):
    def __init__(self, dim, heads, n_tokens, max_rel=MAX_REL):
        super().__init__()
        self.heads = heads
        inner = heads * HEAD_DIM
        self.scale = HEAD_DIM**-0.5
        self.qkv = nn.Linear(dim, 3 * inner, bias=True)
        self.proj = nn.Linear(inner, dim)
        t = 2 * max_rel + 2
        # K / V 各一組相對位置編碼，每組有垂直（v）和水平（h）兩張表
        self.rel_k_v = nn.Parameter(torch.randn(t, HEAD_DIM) * 0.02)
        self.rel_k_h = nn.Parameter(torch.randn(t, HEAD_DIM) * 0.02)
        self.rel_v_v = nn.Parameter(torch.randn(t, HEAD_DIM) * 0.02)
        self.rel_v_h = nn.Parameter(torch.randn(t, HEAD_DIM) * 0.02)
        iv, ih = rel_pos_index(n_tokens, max_rel)
        self.register_buffer("idx_v", iv, persistent=False)
        self.register_buffer("idx_h", ih, persistent=False)

    def forward(self, x):
        B, N, _ = x.shape
        h = self.heads
        q, k, v = self.qkv(x).reshape(B, N, 3, h, -1).permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        r_k = self.rel_k_v[self.idx_v] + self.rel_k_h[self.idx_h]  # (N, N, 64)
        attn = attn + (q.permute(2, 0, 1, 3).reshape(N, h * B, -1) @ r_k.transpose(2, 1)) \
            .transpose(1, 0).reshape(B, h, N, N) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        r_v = self.rel_v_v[self.idx_v] + self.rel_v_h[self.idx_h]
        a1 = attn.permute(2, 0, 1, 3).reshape(N, B * h, -1)
        out = out + (a1 @ r_v).transpose(1, 0).reshape(B, h, N, -1).transpose(2, 1).reshape(B, N, -1)
        return self.proj(out)


class Block(nn.Module):
    """AutoFormer 的 pre-norm Transformer block（實體化後的固定尺寸版本）"""

    def __init__(self, dim, mlp_ratio, heads, n_tokens):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, n_tokens)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class PatchEmbed(nn.Module):
    """patch embedding + cls token + 絕對位置編碼（凍結段的開頭）"""

    def __init__(self, dim, img_size=128, patch=16):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, patch)
        n = (img_size // patch) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        return x + self.pos_embed


class Head(nn.Module):
    """norm + 對 patch token 取平均（--gp）+ 分類頭（可訓練段的結尾）"""

    def __init__(self, dim, num_classes=50):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, z):
        return self.head(self.norm(z)[:, 1:].mean(dim=1))


# =====================================================================
# 量測
# =====================================================================


def sh(*cmd):
    """執行系統指令（vcgencmd 等），失敗或不存在就回傳 None"""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return None


def pi_status():
    """Pi 的溫度（°C）、ARM 時脈（MHz）、降頻旗標；不是 Pi 就回傳空值"""
    temp = sh("vcgencmd", "measure_temp")  # temp=48.2'C
    clock = sh("vcgencmd", "measure_clock", "arm")  # frequency(48)=1800404352
    thr = sh("vcgencmd", "get_throttled")  # throttled=0x0
    t = float(temp.split("=")[1].split("'")[0]) if temp else ""
    c = round(int(clock.split("=")[1]) / 1e6) if clock else ""
    return t, c, (thr.split("=")[1] if thr else "")


def timed(fn, warmup, iters):
    """每次分開計時，取中位數（ms），比平均值不容易被偶發的背景工作干擾"""
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2] * 1000


def peak_act(fn):
    """一次訓練步額外配置的峰值（MiB）；沒有 rkgb 就回傳空值"""
    try:
        from utils.perf import peak_memory
    except ImportError:
        return ""
    try:
        _, _, peak = peak_memory(fn)
    except ImportError:
        return ""
    return round(peak / MiB, 2)


def measure_module(m, x, warmup, iters, with_train=True, input_grad=True):
    """回傳 (fwd_nograd_ms, train_ms, sgd_ms, peak_act_mib)"""
    params = [p for p in m.parameters() if p.requires_grad]

    m.eval()
    with torch.no_grad():
        fwd = timed(lambda: m(x), warmup, iters)
    if not with_train:
        return round(fwd, 3), "", "", ""

    m.train()
    xin = x.detach().clone().requires_grad_(input_grad)
    g = torch.randn_like(m(xin))  # 固定的上游梯度

    def step():
        m(xin).backward(g)

    def step_and_clear():
        step()
        m.zero_grad(set_to_none=False)

    train = timed(step_and_clear, warmup, iters)  # warm-up 後梯度已常駐
    peak = peak_act(step)
    m.zero_grad(set_to_none=False)

    opt = torch.optim.SGD(params, lr=1e-4, momentum=0.9)
    sgd = timed(opt.step, warmup, iters)  # 第一步會配置 momentum，包含在 warm-up 裡
    return round(fwd, 3), round(train, 3), round(sgd, 3), peak


def configs(names, quick):
    for name in names:
        s = SUPERNETS[name]
        combos = list(itertools.product(s["embed"], s["mlp"], s["heads"]))
        if quick:
            combos = combos[len(combos) // 2:len(combos) // 2 + 1]  # 取中間的一種
        for embed, mlp, heads in combos:
            yield name, embed, mlp, heads


# =====================================================================
# 驗證：獨立 block 和 AutoFormer 的 TransformerEncoderLayer 輸出一致
# =====================================================================


def verify(names, n_tokens, tol=1e-5):
    from utils import subnet_split  # noqa: F401  加入 Cream/AutoFormer 路徑和 torch._six 相容模組
    from model.supernet_transformer import TransformerEncoderLayer

    ok = True
    for name in names:
        s = SUPERNETS[name]
        sup = s["super"]
        layer = TransformerEncoderLayer(
            dim=sup["embed"], num_heads=sup["heads"], mlp_ratio=sup["mlp"], qkv_bias=True,
            relative_position=True, change_qkv=True, max_relative_position=MAX_REL,
        )
        # 隨機化 LayerNorm（預設全 1 / 全 0，驗證不到切片是否正確）
        for ln in (layer.attn_layer_norm, layer.ffn_layer_norm):
            nn.init.normal_(ln.weight, 1.0, 0.1)
            nn.init.normal_(ln.bias, 0.0, 0.1)
        for embed, mlp, heads in itertools.product(s["embed"], s["mlp"], s["heads"]):
            layer.set_sample_config(False, embed, mlp, heads, 0.0, 0.0, embed)
            layer.eval()
            blk = Block(embed, mlp, heads, n_tokens).eval()
            a = layer.attn
            with torch.no_grad():
                pairs = [
                    (blk.norm1, layer.attn_layer_norm.samples), (blk.attn.qkv, a.qkv.samples),
                    (blk.attn.proj, a.proj.samples), (blk.norm2, layer.ffn_layer_norm.samples),
                    (blk.fc1, layer.fc1.samples), (blk.fc2, layer.fc2.samples),
                ]
                for mod, smp in pairs:
                    mod.weight.copy_(smp["weight"])
                    mod.bias.copy_(smp["bias"])
                blk.attn.rel_k_v.copy_(a.rel_pos_embed_k.sample_embeddings_table_v)
                blk.attn.rel_k_h.copy_(a.rel_pos_embed_k.sample_embeddings_table_h)
                blk.attn.rel_v_v.copy_(a.rel_pos_embed_v.sample_embeddings_table_v)
                blk.attn.rel_v_h.copy_(a.rel_pos_embed_v.sample_embeddings_table_h)
                x = torch.randn(2, n_tokens, embed)
                diff = (blk(x) - layer(x)).abs().max().item()
            good = diff < tol
            ok &= good
            print(f"  {name:5s} embed={embed} mlp={mlp} heads={heads}：最大誤差 {diff:.2e} {'OK' if good else '不一致'}")
    return ok


# =====================================================================
# 主程式
# =====================================================================


def main():
    ap = argparse.ArgumentParser(description="量 AutoFormer block 的時間查找表（NAS 成本模型用）")
    ap.add_argument("--supernets", default="tiny,small,base", help="逗號分隔：tiny,small,base")
    ap.add_argument("--batch", type=int, default=128, help="可訓練段的 mini-batch（Learn mode 用 128）")
    ap.add_argument("--fwd-batch", type=int, default=None, help="凍結段前向的 batch，預設同 --batch")
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--num-classes", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--quick", action="store_true", help="每個 supernet 只量 1 種 block，試跑用")
    ap.add_argument("--no-fixed", action="store_true", help="不量 patch embedding 和分類頭")
    ap.add_argument("--verify", action="store_true", help="只驗證獨立 block 和 AutoFormer 的輸出一致")
    ap.add_argument("--resume", default=None, help="接續之前的 CSV，略過已量過的列")
    ap.add_argument("--out-dir", default=os.path.join("output", "block_lut"))
    args = ap.parse_args()

    names = [n.strip() for n in args.supernets.split(",") if n.strip()]
    for n in names:
        if n not in SUPERNETS:
            ap.error(f"未知的 supernet：{n}（可用：{', '.join(SUPERNETS)}）")
    n_tokens = (args.img_size // 16) ** 2 + 1
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    if args.verify:
        print(f"驗證獨立 block 和 AutoFormer TransformerEncoderLayer（{n_tokens} tokens）：")
        sys.exit(0 if verify(names, n_tokens) else 1)

    fwd_batch = args.fwd_batch or args.batch
    host = socket.gethostname().split(".")[0]
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    if args.resume:
        csv_path = args.resume
    else:
        os.makedirs(args.out_dir, exist_ok=True)
        csv_path = os.path.join(args.out_dir, f"{host}_{stamp}.csv")
    # 接續時另存一份 JSON，不覆蓋第一次量測的環境紀錄
    json_path = os.path.splitext(csv_path)[0] + (f".resume-{stamp}.json" if args.resume else ".json")

    done = set()
    if args.resume and os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["kind"], r["supernet"], r["embed"], r["mlp_ratio"], r["heads"]))

    t, c, thr = pi_status()
    meta = dict(
        host=host, started=stamp, machine=platform.machine(), python=platform.python_version(),
        torch=torch.__version__, threads=args.threads, cpu_count=os.cpu_count(),
        tokens=n_tokens, batch=args.batch, fwd_batch=fwd_batch, warmup=args.warmup, iters=args.iters,
        num_classes=args.num_classes, args=vars(args),
        start_status=dict(temp_c=t, arm_mhz=c, throttled=thr),
    )
    rss_kb = None
    try:
        import resource

        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        pass
    meta["rss_after_import_raw"] = rss_kb  # Linux 單位是 KiB，macOS 是 bytes

    print(f"torch {torch.__version__}，{args.threads} threads，{n_tokens} tokens，batch {args.batch}"
          f"（前向 {fwd_batch}）→ {csv_path}")
    if t != "":
        print(f"開始：{t}°C，{c} MHz，throttled={thr}")

    new_file = not os.path.exists(csv_path)
    f = open(csv_path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        w.writeheader()

    def write(row):
        row.update(zip(("temp_c", "arm_mhz", "throttled"), pi_status()))
        w.writerow(row)
        f.flush()
        flag = f"  [throttled={row['throttled']}]" if row["throttled"] not in ("", "0x0") else ""
        print(f"  {row['kind']:11s} {row['supernet']:5s} E={row['embed']:<4} mlp={row['mlp_ratio']:<4} "
              f"h={row['heads']:<3} fwd {row['fwd_nograd_ms']:>8} ms  train {row['train_ms']:>8} ms  "
              f"sgd {row['sgd_ms']:>6} ms  peak {row['peak_act_mib']} MiB{flag}")

    def key(kind, name, embed, mlp, heads):
        return (kind, name, str(embed), str(mlp), str(heads))

    # 熱機：讓執行緒池、記憶體配置器和 CPU 時脈先穩定下來，第一個量到的 block 才不會偏慢
    warm = Block(384, 4.0, 6, n_tokens)
    timed(lambda: warm(torch.randn(args.batch, n_tokens, 384)).sum().backward(), 0, 5)
    del warm

    t_start = time.time()
    rows = list(configs(names, args.quick))
    for i, (name, embed, mlp, heads) in enumerate(rows, 1):
        if key("block", name, embed, mlp, heads) in done:
            continue
        print(f"[{i}/{len(rows)}]", end="")
        blk = Block(embed, mlp, heads, n_tokens)
        x = torch.randn(args.batch, n_tokens, embed)
        fwd, train, sgd, peak = measure_module(blk, x, args.warmup, args.iters)
        if fwd_batch != args.batch:  # 凍結段的前向另外用 fwd_batch 量
            fwd, _, _, _ = measure_module(blk, torch.randn(fwd_batch, n_tokens, embed),
                                          args.warmup, args.iters, with_train=False)
        write(dict(kind="block", supernet=name, embed=embed, mlp_ratio=mlp, heads=heads,
                   tokens=n_tokens, batch=args.batch, params=sum(p.numel() for p in blk.parameters()),
                   fwd_nograd_ms=fwd, train_ms=train, sgd_ms=sgd, peak_act_mib=peak))

    if not args.no_fixed:
        embeds = sorted({e for n in names for e in SUPERNETS[n]["embed"]})
        if args.quick:
            embeds = [e for (_, e, _, _) in configs(names, True)]
        for embed in embeds:
            name = next(n for n in names if embed in SUPERNETS[n]["embed"])
            if key("patch_embed", name, embed, "", "") not in done:
                pe = PatchEmbed(embed, args.img_size)
                img = torch.randn(fwd_batch, 3, args.img_size, args.img_size)
                fwd, _, _, _ = measure_module(pe, img, args.warmup, args.iters, with_train=False)
                write(dict(kind="patch_embed", supernet=name, embed=embed, mlp_ratio="", heads="",
                           tokens=n_tokens, batch=fwd_batch, params=sum(p.numel() for p in pe.parameters()),
                           fwd_nograd_ms=fwd, train_ms="", sgd_ms="", peak_act_mib=""))
            if key("head", name, embed, "", "") not in done:
                hd = Head(embed, args.num_classes)
                z = torch.randn(args.batch, n_tokens, embed)
                fwd, train, sgd, peak = measure_module(hd, z, args.warmup, args.iters)
                write(dict(kind="head", supernet=name, embed=embed, mlp_ratio="", heads="",
                           tokens=n_tokens, batch=args.batch, params=sum(p.numel() for p in hd.parameters()),
                           fwd_nograd_ms=fwd, train_ms=train, sgd_ms=sgd, peak_act_mib=peak))
    f.close()

    t, c, thr = pi_status()
    meta["end_status"] = dict(temp_c=t, arm_mhz=c, throttled=thr)
    meta["elapsed_s"] = round(time.time() - t_start, 1)
    try:
        import resource

        meta["peak_rss_raw"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        pass
    with open(json_path, "w") as jf:
        json.dump(meta, jf, ensure_ascii=False, indent=2)
    print(f"完成，耗時 {meta['elapsed_s']} s → {csv_path}")
    if thr not in ("", "0x0"):
        print(f"注意：曾經降頻或電壓不足（throttled={thr}），請檢查散熱和電源，並標記這份數據")


if __name__ == "__main__":
    main()
