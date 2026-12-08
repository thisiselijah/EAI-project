"""
依 genome 從 AutoFormer 官方 supernet（tiny / small / base）切出子網路，並在第 ℓ 層切成兩個獨立的 nn.Module：
  FrozenNet  (patch embed + block 1..ℓ，凍結、只推論，輸出 latent)
  PlasticNet (block ℓ+1..L + norm + 50 類 head，在裝置上訓練)
給 latent replay 持續學習使用。兩段各自擁有權重，可以分別存成 .pth、量化、部署。

Python：
  from utils.nas import Genome, OFFICIAL
  from utils.subnet_split import split_subnet, save_split, load_split
  s = split_subnet(Genome(cut=9, **OFFICIAL["AutoFormer-S"]))     # s.net / s.frozen / s.plastic
  save_split(s, "output/subnets")                                   # full.pth、frozen.pth、plastic.pth、genome.json
  frozen, plastic, meta = load_split("output/subnets/<名稱>")        # 只需要 torch + autoformer_cl/vit_subnet.py

CLI（在 EAI-project 根目錄）：
  uv run python -m utils.subnet_split                          # 官方 T / S / B（三個 supernet），ℓ=9
  uv run python -m utils.subnet_split --official S -l 6 9 11   # 同一個子網路切多個 ℓ
  uv run python -m utils.subnet_split --nas output/nas/<時間>.json --rank 0 1 2
  uv run python -m utils.subnet_split --genome g.json          # Genome.to_dict() 格式（單一或清單）
  uv run python -m utils.subnet_split --no-save                # 只驗證不寫檔

輸出：output/subnets/<名稱>/{full,frozen,plastic}.pth + genome.json
需要：torch、numpy（AutoFormer 的模型檔只依賴這兩個）、weights/supernet-<name>.pth
"""

import argparse
import json
import os
import sys
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "Cream", "AutoFormer"))

# AutoFormer 是為 torch 1.7 寫的，會 import 已在 torch 2.x 移除的 torch._six。
# 這裡補一個相容模組，不必修改 Cream 子模組本身。
if "torch._six" not in sys.modules:
    import collections.abc
    import types

    _six = types.ModuleType("torch._six")
    _six.container_abcs = collections.abc
    _six.string_classes = (str, bytes)
    _six.int_classes = int
    sys.modules["torch._six"] = _six
from model.supernet_transformer import Vision_TransformerSuper  # noqa: E402
from model.module.Linear_super import LinearSuper  # noqa: E402

# 三個 supernet 的最大架構（Cream/AutoFormer/experiments/supernet/supernet-{T,S,B}.yaml）
SUPERNETS = {
    "tiny": dict(embed_dim=256, depth=14, num_heads=4, mlp_ratio=4.0),
    "small": dict(embed_dim=448, depth=14, num_heads=7, mlp_ratio=4.0),
    "base": dict(embed_dim=640, depth=16, num_heads=10, mlp_ratio=4.0),
}
SUPERNET_S = SUPERNETS["small"]

# 權重檔放在專案的 weights/ 或專案外一層的 weights/（不進 git）
# 下載：https://github.com/silent-chen/AutoFormer-model-zoo/releases/download/v1.0/supernet-{tiny,small,base}.pth
WEIGHT_DIRS = [os.path.join(HERE, "..", "weights"), os.path.join(HERE, "..", "..", "weights")]


def default_ckpt(supernet="small"):
    """回傳第一個存在的 supernet-<name>.pth；都找不到就回傳專案 weights/ 下的路徑（讓錯誤訊息指向那裡）"""
    name = f"supernet-{supernet}.pth"
    for d in WEIGHT_DIRS:
        path = os.path.normpath(os.path.join(d, name))
        if os.path.exists(path):
            return path
    return os.path.normpath(os.path.join(WEIGHT_DIRS[0], name))

# 官方搜尋出的 AutoFormer-S 子網路（Cream/AutoFormer/experiments/subnet/AutoFormer-S.yaml，ImageNet 81.7%）
AUTOFORMER_S = dict(
    embed_dim=[384] * 13,
    mlp_ratio=[3.0, 3.5, 3.0, 3.5, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 3.5, 4.0],
    num_heads=[6, 6, 5, 7, 5, 5, 5, 6, 6, 7, 7, 6, 7],
    layer_num=13,
)


def build_supernet(ckpt_path=None, img_size=128, num_classes=1000, supernet="small"):
    # 官方測試指令使用 --gp --change_qk --relative_position，這裡一併開啟
    arch = SUPERNETS[supernet]
    ckpt_path = ckpt_path or default_ckpt(supernet)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"找不到 {ckpt_path}。下載：curl -L -o weights/supernet-{supernet}.pth "
            f"https://github.com/silent-chen/AutoFormer-model-zoo/releases/download/v1.0/supernet-{supernet}.pth"
        )
    model = Vision_TransformerSuper(
        img_size=img_size,
        patch_size=16,
        num_classes=1000,
        qkv_bias=True,
        gp=True,
        change_qkv=True,
        relative_position=True,
        max_relative_position=14,
        **arch,
    )

    # 權重是在 GPU 上存的，一定要 map_location='cpu'（Pi 沒有 CUDA）
    state = torch.load(ckpt_path, map_location="cpu")["model"]

    # 絕對位置編碼：224 輸入是 1+14×14=197 個 token，改成 img_size 時要內插
    pe = state["pos_embed"]  # (1, 197, 448)
    n_old = int((pe.shape[1] - 1) ** 0.5)
    n_new = img_size // 16
    if n_new != n_old:
        cls_pe, grid = pe[:, :1], pe[:, 1:]
        grid = grid.reshape(1, n_old, n_old, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(
            grid, size=(n_new, n_new), mode="bicubic", align_corners=False
        )
        grid = grid.permute(0, 2, 3, 1).reshape(1, n_new * n_new, -1)
        state["pos_embed"] = torch.cat([cls_pe, grid], dim=1)
    # 相對位置編碼依序列長度動態計算，不需要調整

    msg = model.load_state_dict(state, strict=True)
    print("load_state_dict:", msg)

    # 換成 CORe50 的 50 類 head（ImageNet 的 1000 類 head 用不到）
    if num_classes != 1000:
        model.num_classes = num_classes
        model.head = LinearSuper(arch["embed_dim"], num_classes)
    return model


# =====================================================================
# 依 genome 從三個 supernet 切出子網路，在 ℓ 切成 Frozen / Plastic，輸出 nn.Module 與 .pth
# =====================================================================


@dataclass
class Split:
    """split_subnet 的結果：完整子網路 + 在 ℓ 切開的兩個獨立 nn.Module（權重各自擁有）"""

    genome: "Genome"
    net: nn.Module        # SubnetViT（完整，forward_frozen / forward_plastic 也可用）
    frozen: nn.Module     # FrozenNet：影像 → latent
    plastic: nn.Module    # PlasticNet：latent → logits
    params: dict = field(default_factory=dict)
    diff: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)

    @property
    def name(self):
        return self.files.get("name") or self.genome.key()


AUTOFORMER_CL = os.path.normpath(os.path.join(HERE, "..", "autoformer_cl"))


def _vit():
    # 和 export_subnet 用同一個模組名稱（vit_subnet），避免同一個檔案被 import 成兩個模組
    if AUTOFORMER_CL not in sys.path:
        sys.path.insert(0, AUTOFORMER_CL)
    import vit_subnet
    return vit_subnet


def _export_mod():
    # export_subnet 會 import 本模組的 build_supernet，所以延後到用的時候才 import，避免循環
    _vit()
    import export_subnet
    return export_subnet


def split_subnet(genome, img_size=128, num_classes=50, ckpt=None, sup=None, check=True):
    """
    依 genome（utils.nas.Genome：supernet / embed / mlp / heads / cut）切出子網路並在 ℓ 切開。
    tiny / small / base 三個 supernet 都可以；給了 sup 就重用已載入的 supernet。
    check=True 時驗證：子網路 = supernet 切片的輸出、frozen→plastic = 完整前向。
    """
    split_net = _vit().split_net
    ex = _export_mod()
    r = ex.export_genome(genome, img_size, num_classes, ckpt=ckpt, sup=sup, check=check)
    net = r["net"].eval()
    frozen, plastic = split_net(net, genome.cut)
    frozen.eval(), plastic.eval()
    s = Split(genome, net, frozen, plastic)
    s.params = {"total": r["params"],
                "frozen": sum(p.numel() for p in frozen.parameters()),
                "plastic": sum(p.numel() for p in plastic.parameters())}
    assert s.params["frozen"] + s.params["plastic"] == s.params["total"]
    if check:
        with torch.no_grad():
            x = torch.randn(2, 3, img_size, img_size)
            s.diff = {"supernet": r["diff"], "split": (plastic(frozen(x)) - net(x)).abs().max().item()}
        assert s.diff["split"] < ex.TOL, f"切開後輸出不一致：{s.diff['split']:.2e}"
    return s


def save_split(s: Split, out_dir, name=None, source=None):
    """
    寫出：
      <out_dir>/<name>/full.pth      完整子網路（vit_subnet.load_subnet）
      <out_dir>/<name>/frozen.pth    前段（vit_subnet.load_part）
      <out_dir>/<name>/plastic.pth   後段（vit_subnet.load_part）
      <out_dir>/<name>/genome.json   genome、參數量、驗證誤差
    """
    save_part, save_subnet = _vit().save_part, _vit().save_subnet
    g = s.genome
    name = name or f"{g.supernet}_e{g.embed}_d{g.depth}_l{g.cut}_{s.net.config['img_size']}"
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    meta = dict(supernet=g.supernet, cut=g.cut, sample_config=g.config(), name=name,
                source=source or os.path.basename(default_ckpt(g.supernet)))
    files = {k: os.path.join(d, f"{k}.pth") for k in ("full", "frozen", "plastic")}
    save_subnet(s.net, files["full"], **meta)
    save_part(s.frozen, files["frozen"], **meta)
    save_part(s.plastic, files["plastic"], **meta)
    files["genome"] = os.path.join(d, "genome.json")
    with open(files["genome"], "w") as f:
        json.dump({**g.to_dict(), "name": name, "img_size": s.net.config["img_size"],
                   "num_classes": s.net.config["num_classes"], "params": s.params, "diff": s.diff},
                  f, indent=2, ensure_ascii=False)
    s.files = {**files, "name": name, "dir": d}
    return s.files


def load_split(path, map_location="cpu"):
    """讀回 save_split 的資料夾：回傳 (frozen, plastic, meta)"""
    load_part = _vit().load_part
    frozen = load_part(os.path.join(path, "frozen.pth"), map_location)
    plastic = load_part(os.path.join(path, "plastic.pth"), map_location)
    with open(os.path.join(path, "genome.json")) as f:
        meta = json.load(f)
    return frozen, plastic, meta


def load_genomes(args):
    """依 CLI 參數產生要切的 genome 清單：[(名稱, Genome)]"""
    from utils.nas import OFFICIAL, Genome

    ex = _export_mod()
    cuts = args.cut or [9]
    if args.genome:
        with open(args.genome) as f:
            d = json.load(f)
        items = d if isinstance(d, list) else [d]
        base = os.path.splitext(os.path.basename(args.genome))[0]
        return [(f"{base}{i if len(items) > 1 else ''}", ex.genome_from_dict(x)) for i, x in enumerate(items)]
    if args.nas:
        with open(args.nas) as f:
            top = json.load(f)["top"]
        return [(f"nas_top{r}", ex.genome_from_dict(top[r])) for r in args.rank]
    names = args.official or ["T", "S", "B"]
    return [(f"AutoFormer-{n}_l{c}_{args.img_size}", Genome(cut=c, **OFFICIAL[f"AutoFormer-{n}"]))
            for n in names for c in cuts]


def bench(s: Split, batch, img_size, num_classes, repeat=3):
    """前段推論時間、後段一次 SGD 訓練步的時間（取 repeat 次的中位數）、latent 大小"""
    import copy
    import statistics
    import time

    plastic = copy.deepcopy(s.plastic).train()  # 用副本訓練，不改動要存檔的權重

    torch.set_num_threads(os.cpu_count() or 4)
    x = torch.randn(batch, 3, img_size, img_size)
    y = torch.randint(0, num_classes, (batch,))
    t_f, t_p = [], []
    with torch.no_grad():
        for _ in range(repeat):
            t0 = time.perf_counter(); z = s.frozen(x); t_f.append(time.perf_counter() - t0)
    opt = torch.optim.SGD(plastic.parameters(), lr=0.01, momentum=0.9)
    for _ in range(repeat):
        t0 = time.perf_counter()
        torch.nn.functional.cross_entropy(plastic(z), y).backward()
        opt.step(); opt.zero_grad()
        t_p.append(time.perf_counter() - t0)
    kb = z[0].numel() * 4 / 1024
    print(f"  前段推論 {1000 * statistics.median(t_f):.0f} ms / {batch} 張；後段一次訓練步 "
          f"{1000 * statistics.median(t_p):.0f} ms；latent {tuple(z.shape[1:])}，每筆 {kb:.1f} KB（1500 筆 ≈ {1500 * kb / 1024:.1f} MB）")


def main():
    ap = argparse.ArgumentParser(description="依 genome 從 AutoFormer supernet 切出子網路，輸出 frozen / plastic 的 .pth")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--official", nargs="+", choices=["T", "S", "B"],
                     help="官方子網路（預設 T S B 三個，對應 tiny / small / base supernet）")
    src.add_argument("--genome", help="Genome.to_dict() 格式的 JSON（單一或清單）")
    src.add_argument("--nas", help="utils.nas 的輸出 JSON；配合 --rank")
    ap.add_argument("--rank", type=int, nargs="+", default=[0], help="--nas 時取 top 的第幾名（可多個）")
    ap.add_argument("--cut", "-l", type=int, nargs="+", help="--official 時的切層 ℓ（可多個，預設 9）")
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--num-classes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0, help="新的 50 類 head 的初始化種子")
    ap.add_argument("--out-dir", default=os.path.join(HERE, "..", "output", "subnets"))
    ap.add_argument("--no-save", action="store_true", help="只切開並驗證，不寫檔")
    ap.add_argument("--bench", action="store_true", help="量測前段推論與後段一次訓練步的時間（Pi 實測用）")
    ap.add_argument("--batch", type=int, default=32, help="--bench 的 batch 大小")
    ap.add_argument("--latent-layer", type=int, help=argparse.SUPPRESS)  # 舊參數名，等同 --cut
    args = ap.parse_args()
    if args.latent_layer and not args.cut:
        args.cut = [args.latent_layer]

    load_part = _vit().load_part
    out_dir = os.path.normpath(args.out_dir)
    sups = {}
    for name, g in load_genomes(args):
        if g.supernet not in sups:  # 同一個 supernet 只載入一次
            sups.clear()
            torch.manual_seed(args.seed)  # 新的 50 類 head 在 build_supernet 裡初始化
            sups[g.supernet] = build_supernet(None, args.img_size, args.num_classes, supernet=g.supernet)
        s = split_subnet(g, args.img_size, args.num_classes, sup=sups[g.supernet])
        p = s.params
        print(f"{name}：{g.supernet} supernet，e{g.embed} d{g.depth} ℓ={g.cut}，"
              f"frozen {p['frozen'] / 1e6:.2f}M + plastic {p['plastic'] / 1e6:.2f}M = {p['total'] / 1e6:.2f}M；"
              f"誤差 supernet {s.diff['supernet']:.1e} / 切開 {s.diff['split']:.1e}")
        if args.bench:
            bench(s, args.batch, args.img_size, args.num_classes)
        if args.no_save:
            continue
        files = save_split(s, out_dir, name=name)
        # 重新載入確認
        f2, p2 = load_part(files["frozen"]).eval(), load_part(files["plastic"]).eval()
        x = torch.randn(2, 3, args.img_size, args.img_size)
        with torch.no_grad():
            assert torch.equal(p2(f2(x)), s.plastic(s.frozen(x)))
        mb = {k: os.path.getsize(files[k]) / 2**20 for k in ("frozen", "plastic")}
        print(f"  → {files['dir']}（frozen {mb['frozen']:.1f} MB、plastic {mb['plastic']:.1f} MB），重新載入檢查通過")


if __name__ == "__main__":
    main()
