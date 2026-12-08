"""
從 AutoFormer supernet（tiny / small / base）匯出「獨立、尺寸固定」的子網路，給 Pi 使用。

匯出後的檔案只依賴 torch + vit_subnet.py（不需要 Cream 子模組），
權重只包含子網路本身，可直接做 INT8 量化與 remat。

用法（在 EAI-project 根目錄）：
  uv run python autoformer_cl/export_subnet.py                          # 官方 AutoFormer-S
  uv run python autoformer_cl/export_subnet.py --official AutoFormer-T  # 官方 T / S / B
  uv run python autoformer_cl/export_subnet.py --nas output/nas/<時間>.json --rank 0   # NAS 的 top-1
  uv run python autoformer_cl/export_subnet.py --genome g.json          # 單一 genome（utils.nas 的 Genome.to_dict()）
  uv run python autoformer_cl/export_subnet.py --config cfg.json --supernet small --cut 9
  uv run python autoformer_cl/export_subnet.py --selftest               # 每個有權重的 supernet 隨機抽幾個 genome 驗證

--config 的 JSON 格式（與 AutoFormer 相同）：
  {"embed_dim": [384, ...], "mlp_ratio": [3.0, ...], "num_heads": [6, ...], "layer_num": 13}
--genome 的 JSON 格式：
  {"supernet": "small", "cut": 9, "config": {...同上...}}

權重預設在 weights/supernet-<name>.pth（專案內或專案外一層），也可用 --ckpt 指定。
匯出檔預設寫到 output/subnets/<名稱>_l<cut>_128.pth；檔案內記錄 supernet、cut、config。
"""
import argparse
import json
import os
import random
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from utils.nas import CUTS, IMG_SIZE, NUM_CLASSES, OFFICIAL, Genome, Search, SearchConfig, frozen_params, plastic_params, within_supernet  # noqa: E402
from utils.subnet_split import build_supernet, default_ckpt  # noqa: E402
from vit_subnet import SubnetViT, load_subnet, save_subnet  # noqa: E402

TOL = 1e-4  # 匯出前後輸出的最大容許差異（FP32）


@torch.no_grad()
def export(sup, cfg, img_size, num_classes):
    L = cfg["layer_num"]
    D = cfg["embed_dim"][0]
    assert all(d == D for d in cfg["embed_dim"][:L]), "AutoFormer 子網路每層 embed_dim 相同"
    sup.set_sample_config(cfg)

    net = SubnetViT(D, cfg["mlp_ratio"][:L], cfg["num_heads"][:L], img_size=img_size,
                    num_classes=num_classes, max_rel=sup.blocks[0].attn.max_relative_position)

    # patch embedding、CLS、位置編碼
    net.patch_embed.weight.copy_(sup.patch_embed_super.proj.weight[:D])
    net.patch_embed.bias.copy_(sup.patch_embed_super.proj.bias[:D])
    net.cls_token.copy_(sup.cls_token[..., :D])
    net.pos_embed.copy_(sup.pos_embed[..., :D])

    for i in range(L):
        sb, nb = sup.blocks[i], net.blocks[i]
        # 直接使用 AutoFormer 自己切好的權重（sb.*.samples），確保切法完全一致
        # （qkv 的權重列是交錯取 q/k/v，bias 則是連續取前段，這是 AutoFormer 的實作細節）
        nb.norm1.weight.copy_(sb.attn_layer_norm.samples["weight"])
        nb.norm1.bias.copy_(sb.attn_layer_norm.samples["bias"])
        nb.attn.qkv.weight.copy_(sb.attn.qkv.samples["weight"])
        nb.attn.qkv.bias.copy_(sb.attn.qkv.samples["bias"])
        nb.attn.proj.weight.copy_(sb.attn.proj.samples["weight"])
        nb.attn.proj.bias.copy_(sb.attn.proj.samples["bias"])
        nb.attn.rel_k.table_v.copy_(sb.attn.rel_pos_embed_k.sample_embeddings_table_v)
        nb.attn.rel_k.table_h.copy_(sb.attn.rel_pos_embed_k.sample_embeddings_table_h)
        nb.attn.rel_v.table_v.copy_(sb.attn.rel_pos_embed_v.sample_embeddings_table_v)
        nb.attn.rel_v.table_h.copy_(sb.attn.rel_pos_embed_v.sample_embeddings_table_h)
        nb.norm2.weight.copy_(sb.ffn_layer_norm.samples["weight"])
        nb.norm2.bias.copy_(sb.ffn_layer_norm.samples["bias"])
        nb.fc1.weight.copy_(sb.fc1.samples["weight"])
        nb.fc1.bias.copy_(sb.fc1.samples["bias"])
        nb.fc2.weight.copy_(sb.fc2.samples["weight"])
        nb.fc2.bias.copy_(sb.fc2.samples["bias"])

    net.norm.weight.copy_(sup.norm.samples["weight"])
    net.norm.bias.copy_(sup.norm.samples["bias"])
    net.head.weight.copy_(sup.head.samples["weight"])
    net.head.bias.copy_(sup.head.samples["bias"])
    return net


@torch.no_grad()
def verify(sup, net, cfg, img_size, cut, n=4):
    """比對 supernet（切片）與匯出模型的輸出；兩者應只差浮點誤差。"""
    sup.eval(); net.eval()
    sup.set_sample_config(cfg)
    x = torch.randn(n, 3, img_size, img_size)
    diff = (sup(x) - net(x)).abs().max().item()
    # 在 genome 的切層 ℓ 切開（frozen + plastic），結果要和完整前向一樣
    diff_split = (net.forward_plastic(net.forward_frozen(x, cut), cut) - net(x)).abs().max().item()
    return diff, diff_split


def genome_from_config(supernet, cfg, cut):
    L = cfg["layer_num"]
    return Genome(supernet, cfg["embed_dim"][0], tuple(cfg["mlp_ratio"][:L]), tuple(cfg["num_heads"][:L]), cut)


def genome_from_dict(d):
    """接受 Genome.to_dict()，或 NAS 輸出裡的一筆 Evaluation（含 "genome" 欄位）"""
    d = d.get("genome", d)
    return genome_from_config(d["supernet"], d["config"], d["cut"])


def export_genome(g: Genome, img_size=128, num_classes=50, ckpt=None, sup=None, out=None, name=None, check=True):
    """匯出一個 genome；給了 sup 就重用已載入的 supernet（同一個 supernet 匯出多個時比較快）"""
    assert within_supernet(g, CUTS + (g.cut,)), f"genome 超出 {g.supernet} supernet 的範圍：{g.key()}"
    cfg = g.config()
    sup = sup or build_supernet(ckpt, img_size, num_classes, supernet=g.supernet)
    net = export(sup, cfg, img_size, num_classes)
    result = {"genome": g, "net": net, "params": sum(p.numel() for p in net.parameters())}
    # NAS 成本模型的參數公式要和實際模型一致（公式固定 128 輸入、50 類，其他設定時位置編碼 / head 大小不同）
    if (img_size, num_classes) == (IMG_SIZE, NUM_CLASSES):
        assert result["params"] == frozen_params(g) + plastic_params(g), "utils.nas 的參數公式和匯出模型不一致"
    if check:
        diff, diff_split = verify(sup, net, cfg, img_size, g.cut)
        result.update(diff=diff, diff_split=diff_split)
        assert diff < TOL and diff_split < TOL, f"匯出結果與 supernet 不一致：{diff:.2e} / {diff_split:.2e}"
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        save_subnet(net, out, source=os.path.basename(ckpt or default_ckpt(g.supernet)), supernet=g.supernet,
                    cut=g.cut, sample_config=cfg, name=name or g.key())
        result["out"] = out
    return result


def default_out(name, g, img_size):
    return os.path.join(ROOT, "output", "subnets", f"{name}_l{g.cut}_{img_size}.pth")


def selftest(img_size, num_classes, per_supernet=3, seed=0):
    """每個有權重的 supernet：官方子網路 + 幾個隨機 genome，驗證匯出前後輸出一致"""
    rng = random.Random(seed)
    search = Search(None, SearchConfig(seed=seed))  # 只借用 random_genome()
    official = {cfg["supernet"]: Genome(cut=CUTS[1], **cfg) for cfg in OFFICIAL.values()}
    ok, skipped = True, []
    for name in ("tiny", "small", "base"):
        ckpt = default_ckpt(name)
        if not os.path.exists(ckpt):
            skipped.append(name)
            continue
        sup = build_supernet(ckpt, img_size, num_classes, supernet=name)
        genomes = [official[name]]
        while len(genomes) < per_supernet + 1:
            g = search.random_genome()
            if g.supernet == name:
                genomes.append(g)
        for g in genomes:
            torch.manual_seed(rng.randrange(2**31))
            r = export_genome(g, img_size, num_classes, sup=sup)
            print(f"  {name:5s} e{g.embed} d{g.depth} ℓ={g.cut}  {r['params'] / 1e6:5.2f}M  "
                  f"差異 {r['diff']:.1e} / 切開 {r['diff_split']:.1e}  OK")
    if skipped:
        print(f"跳過（找不到權重）：{', '.join(skipped)}；下載方式見 utils/subnet_split.py 的 WEIGHT_DIRS 註解")
    return ok and len(skipped) < 3


def main():
    ap = argparse.ArgumentParser(description="從 AutoFormer supernet 匯出獨立子網路")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--official", choices=list(OFFICIAL), help="官方子網路（預設 AutoFormer-S）")
    src.add_argument("--nas", help="utils.nas 的輸出 JSON；配合 --rank 取 top-k 的第幾名")
    src.add_argument("--genome", help="單一 genome 的 JSON（Genome.to_dict() 格式）")
    src.add_argument("--config", help="AutoFormer 格式的子網路設定 JSON；要配合 --supernet")
    src.add_argument("--selftest", action="store_true", help="隨機 genome 驗證匯出，不存檔")
    ap.add_argument("--rank", type=int, default=0, help="--nas 時取 top 的第幾名（0 = 最好）")
    ap.add_argument("--supernet", choices=["tiny", "small", "base"], default="small", help="--config 時用")
    ap.add_argument("--cut", type=int, default=9, help="切層 ℓ（--official / --config 時用；只影響驗證和檔名）")
    ap.add_argument("--ckpt", help="supernet 權重；預設 weights/supernet-<name>.pth")
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--num-classes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0, help="新的 50 類 head 的初始化種子")
    ap.add_argument("--out", help="輸出路徑；預設 output/subnets/<名稱>_l<cut>_<img>.pth")
    args = ap.parse_args()

    if args.selftest:
        torch.manual_seed(args.seed)
        ok = selftest(args.img_size, args.num_classes, seed=args.seed)
        print("✓ 匯出自我測試通過" if ok else "✗ 沒有任何 supernet 權重可以測")
        sys.exit(0 if ok else 1)

    if args.nas:
        data = json.load(open(args.nas))
        g, name = genome_from_dict(data["top"][args.rank]), f"nas_top{args.rank}"
    elif args.genome:
        g, name = genome_from_dict(json.load(open(args.genome))), os.path.splitext(os.path.basename(args.genome))[0]
    elif args.config:
        g, name = genome_from_config(args.supernet, json.load(open(args.config)), args.cut), f"{args.supernet}_custom"
    else:
        name = args.official or "AutoFormer-S"
        g = Genome(cut=args.cut, **OFFICIAL[name])

    torch.manual_seed(args.seed)
    out = args.out or default_out(name, g, args.img_size)
    r = export_genome(g, args.img_size, args.num_classes, ckpt=args.ckpt, out=out, name=name)
    print(f"與 supernet 輸出的最大差異：{r['diff']:.2e}；在 ℓ={g.cut} 切開與完整前向的差異：{r['diff_split']:.2e}")

    net = r["net"]
    size_mb = os.path.getsize(out) / 2**20
    print(f"已匯出：{out}")
    print(f"  {g.supernet} supernet，參數量 {r['params'] / 1e6:.2f}M，檔案 {size_mb:.1f} MB，{net.depth} 層，"
          f"embed {net.config['embed_dim']}，ℓ={g.cut}，輸入 {args.img_size}×{args.img_size}，{args.num_classes} 類")

    # 確認重新載入也一樣
    net2 = load_subnet(out).eval()
    x = torch.randn(2, 3, args.img_size, args.img_size)
    assert torch.equal(net.eval()(x), net2(x))
    print("重新載入檢查：通過")


if __name__ == "__main__":
    main()
