"""
特徵品質檢查（TODO 近期工作第 4 項）：凍結的 AutoFormer 特徵在 CORe50 上夠不夠好？

做法：子網路完全不訓練（ImageNet 權重），取第 ℓ 層的 latent（patch token 平均），
只在上面訓練線性分類器，看測試準確率。回答三個問題：
  1. 128×128 可行嗎：同一張影像直接用 128 輸入（位置編碼內插），
     對比放大到 224（原本的訓練解析度）；差距小就表示 224 → 128 的做法可行。
  2. 凍結層夠不夠好：第 0 批只訓練 ℓ 以後的層，凍結段一直是 ImageNet 權重。
     第 ℓ 層 latent 的線性可分程度是後段能學到多好的下限參考。
  3. 切在哪一層：比較 ℓ = 6 / 9 / 11 和最後一層。

兩種設定：
  batch0  用 NICv2 第 0 批（2999 張、10 個物件）訓練，在精簡測試集中這 10 個物件上測試。
          和實際情況一樣只看過第 0 批。
  all50   用全部訓練批次降採樣（--train-keep，預設每 20 張取 1 張）訓練，在 50 個物件上測試；
          代表「凍結特徵看過所有物件時」的上限。

分類器：
  lda     SLDA 的封閉解（類別平均 + 共用共變異數 + 收縮），等於 SLDA 看完所有資料後的結果
  logreg  標準化後的 multinomial logistic regression（L-BFGS，L2）

用法（在 EAI-project 根目錄；要先下載 CORe50 和 supernet 權重）：
  uv run python -m utils.feature_check                         # AutoFormer-S，128 和 224
  uv run python -m utils.feature_check --models T S B --sizes 128
  uv run python -m utils.feature_check --selftest              # 不需要資料，用合成資料測流程

輸出：表格印在終端機，完整結果存到 output/feature_check/<時間>.json。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "autoformer_cl"))

from utils.nas import OFFICIAL, Genome  # noqa: E402

MODELS = {"T": "AutoFormer-T", "S": "AutoFormer-S", "B": "AutoFormer-B"}
DEFAULT_LAYERS = (6, 9, 11)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# =====================================================================
# 特徵
# =====================================================================


def build_model(name: str, img_size: int):
    """官方子網路匯出成獨立 ViT（不存檔）；224 時不內插位置編碼"""
    from export_subnet import export_genome

    g = Genome(cut=DEFAULT_LAYERS[1], **OFFICIAL[name])
    return export_genome(g, img_size=img_size, check=False)["net"].eval()


@torch.no_grad()
def pooled_features(net, x: torch.Tensor, layers: Sequence[int]) -> Dict[int, torch.Tensor]:
    """
    回傳 {ℓ: (B, D)}：第 ℓ 層輸出的 patch token 平均（不含 CLS）。
    ℓ = net.depth 時先過最後的 LayerNorm，等於分類頭的輸入。
    """
    want = set(layers)
    out = {}
    z = net.embed(x)
    for i, blk in enumerate(net.blocks, start=1):
        z = blk(z)
        if i in want:
            zz = net.norm(z) if i == net.depth else z
            out[i] = zz[:, 1:].mean(dim=1)
        if i >= max(want):
            break
    return out


@torch.no_grad()
def extract(net, images: torch.Tensor, layers: Sequence[int], img_size: int, device, batch: int = 64):
    """images：uint8 (N, 3, 128, 128)；img_size ≠ 128 時用 bicubic 放大"""
    from src.core50 import normalize

    net = net.to(device)
    feats: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    for i in range(0, len(images), batch):
        x = normalize(images[i : i + batch]).to(device)
        if img_size != x.shape[-1]:
            x = F.interpolate(x, size=(img_size, img_size), mode="bicubic", align_corners=False)
        for l, f in pooled_features(net, x, layers).items():
            feats[l].append(f.float().cpu())
    return {l: torch.cat(v) for l, v in feats.items()}


# =====================================================================
# 分類器
# =====================================================================


def _remap(y_train: torch.Tensor, y_test: torch.Tensor):
    classes = torch.unique(y_train)
    lut = torch.full((int(max(y_train.max(), y_test.max())) + 1,), -1, dtype=torch.long)
    lut[classes] = torch.arange(len(classes))
    return lut[y_train], lut[y_test], len(classes)


def lda_accuracy(xtr, ytr, xte, yte, shrinkage: float = 1e-4) -> float:
    """SLDA 的封閉解：W = (Σ + εI)^-1 μ_c，b_c = -½ μ_cᵀ W_c（Hayes & Kanan 2020 的預設 ε = 1e-4）"""
    ytr, yte, k = _remap(ytr, yte)
    xtr, xte = xtr.double(), xte.double()
    mu = torch.stack([xtr[ytr == c].mean(0) for c in range(k)])  # (k, D)
    centered = xtr - mu[ytr]
    cov = centered.T @ centered / len(xtr)
    prec = torch.linalg.inv((1 - shrinkage) * cov + shrinkage * torch.eye(cov.shape[0], dtype=cov.dtype))
    W = mu @ prec  # (k, D)
    b = -0.5 * (W * mu).sum(1)
    pred = (xte @ W.T + b).argmax(1)
    return (pred == yte).double().mean().item()


def logreg_accuracy(xtr, ytr, xte, yte, l2: float = 1e-3, iters: int = 200) -> float:
    ytr, yte, k = _remap(ytr, yte)
    mean, std = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xte = (xtr - mean) / std, (xte - mean) / std
    lin = torch.nn.Linear(xtr.shape[1], k)
    opt = torch.optim.LBFGS(lin.parameters(), lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lin(xtr), ytr) + l2 * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (lin(xte).argmax(1) == yte).float().mean().item()


CLASSIFIERS = {"lda": lda_accuracy, "logreg": logreg_accuracy}


# =====================================================================
# 主流程
# =====================================================================


def splits(train_keep: float):
    """回傳 {設定: (訓練 items, 測試 items)}"""
    from src.core50 import NICv2, subsample

    sc = NICv2()
    test = sc.test(reduced=True)
    b0 = sc.train[0]
    seen = {it.label for it in b0}
    everything = [it for b in sc.train for it in b]
    return {
        "batch0": (b0, [it for it in test if it.label in seen]),
        "all50": (subsample(everything, train_keep), test),
    }


def run(models, sizes, layers, train_keep, device, batch):
    from src.core50 import load_images

    sets = splits(train_keep)
    # 所有用到的影像只讀一次
    uniq = sorted({it for tr, te in sets.values() for it in tr + te}, key=lambda it: it.path)
    t0 = time.time()
    images, _ = load_images(uniq)
    index = {it.path: i for i, it in enumerate(uniq)}
    print(f"讀入 {len(uniq)} 張影像（{time.time() - t0:.0f} s）："
          + "，".join(f"{k} 訓練 {len(tr)} / 測試 {len(te)}" for k, (tr, te) in sets.items()))

    def gather(feats, items):
        idx = torch.tensor([index[it.path] for it in items])
        return feats[idx], torch.tensor([it.label for it in items])

    rows = []
    for m in models:
        name = MODELS[m]
        for size in sizes:
            net = build_model(name, size)
            ls = sorted({l for l in layers if l < net.depth} | {net.depth})
            t0 = time.time()
            feats = extract(net, images, ls, size, device, batch)
            t_feat = time.time() - t0
            for setting, (tr, te) in sets.items():
                for l in ls:
                    xtr, ytr = gather(feats[l], tr)
                    xte, yte = gather(feats[l], te)
                    row = dict(model=name, img_size=size, setting=setting, layer=l, depth=net.depth,
                               n_train=len(tr), n_test=len(te), feature_s=round(t_feat, 1))
                    for cname, fn in CLASSIFIERS.items():
                        row[cname] = round(fn(xtr, ytr, xte, yte), 4)
                    rows.append(row)
                    print(f"  {name}  {size:3d}  {setting:6s}  ℓ={l:2d}{'(L)' if l == net.depth else '   '}  "
                          f"LDA {row['lda'] * 100:5.1f}%  logreg {row['logreg'] * 100:5.1f}%")
            del net, feats
    return rows


def summarize(rows):
    """128 對 224 的差距（同模型、設定、層、分類器）"""
    by = {(r["model"], r["setting"], r["layer"], r["img_size"]): r for r in rows}
    out = []
    for (m, s, l, size), r in by.items():
        other = by.get((m, s, l, 224))
        if size == 128 and other:
            out.append(dict(model=m, setting=s, layer=l,
                            **{f"{c}_drop": round(other[c] - r[c], 4) for c in CLASSIFIERS}))
    return out


# =====================================================================
# 自我測試（不需要資料）
# =====================================================================


def selftest():
    torch.manual_seed(0)
    # 分類器：分得開的高斯資料要接近 100%，標籤不連續也要能處理
    k, d, n = 5, 32, 400
    centers = torch.randn(k, d) * 4
    labels = torch.tensor([0, 7, 12, 30, 49])
    def make(m):
        c = torch.randint(0, k, (m,))
        return centers[c] + torch.randn(m, d), labels[c]
    xtr, ytr = make(n)
    xte, yte = make(n)
    for name, fn in CLASSIFIERS.items():
        acc = fn(xtr, ytr, xte, yte)
        assert acc > 0.95, (name, acc)
    print(f"✓ LDA / logreg 在分得開的合成資料上 > 95%")

    # 特徵：第 L 層的平均特徵 = 分類頭的輸入，且 128 和 224 都跑得動
    from vit_subnet import SubnetViT

    for size in (128, 224):
        net = SubnetViT(64, [2.0] * 4, [1] * 4, img_size=size, num_classes=10).eval()
        x = torch.randint(0, 256, (6, 3, 128, 128), dtype=torch.uint8)
        feats = extract(net, x, [2, 4], size, torch.device("cpu"), batch=4)
        assert feats[2].shape == (6, 64) and feats[4].shape == (6, 64)
        from src.core50 import normalize
        xi = normalize(x)
        if size != 128:
            xi = F.interpolate(xi, size=(size, size), mode="bicubic", align_corners=False)
        with torch.no_grad():
            assert torch.allclose(net.head(feats[4]), net(xi), atol=1e-5)
    print("✓ 第 ℓ 層特徵抽取正確（最後一層經 head 等於模型輸出），128 / 224 都可用")


def main():
    ap = argparse.ArgumentParser(description="凍結 AutoFormer 特徵在 CORe50 上的線性可分程度")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=["S"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[128, 224])
    ap.add_argument("--layers", nargs="+", type=int, default=list(DEFAULT_LAYERS), help="另外一定會加上最後一層")
    ap.add_argument("--train-keep", type=float, default=0.05, help="all50 設定的訓練資料降採樣比例")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "output", "feature_check"))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    device = pick_device(args.device)
    print(f"裝置：{device}")
    rows = run(args.models, args.sizes, args.layers, args.train_keep, device, args.batch)
    drops = summarize(rows)
    if drops:
        print("224 → 128 掉多少（正數 = 128 比較差，百分點）：")
        for d in drops:
            print(f"  {d['model']}  {d['setting']:6s}  ℓ={d['layer']:2d}  "
                  + "  ".join(f"{c} {d[f'{c}_drop'] * 100:+.1f}" for c in CLASSIFIERS))

    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, time.strftime("%Y%m%d-%H%M%S") + ".json")
    with open(path, "w") as f:
        json.dump({"args": vars(args), "device": str(device), "rows": rows, "drop_224_to_128": drops},
                  f, ensure_ascii=False, indent=2)
    print(f"結果：{path}")


if __name__ == "__main__":
    main()
