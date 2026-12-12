"""
獨立的 AutoFormer 子網路（只依賴 torch）。

由 export_subnet.py 從 AutoFormer supernet 匯出：每一層都是尺寸固定的一般 nn.Linear / nn.LayerNorm，
因此可以直接使用 torch.ao.quantization.quantize_dynamic（INT8）、torch.utils.checkpoint（remat 主線）、Rockmate，
也不需要 Cream 子模組或 set_sample_config。

計算方式與 AutoFormer 相同（--gp --change_qk --relative_position）：
  - pre-norm Transformer block
  - 每層的 head 數與 MLP ratio 可以不同；每個 head 的維度固定 64
  - attention 加上 2D 相對位置編碼（K 與 V 各一組）
  - 分類時對 patch token 取平均（不使用 CLS token）

用法：
  from vit_subnet import load_subnet
  model = load_subnet("subnet_autoformer_s_128.pth")
  z = model.forward_frozen(x, l)      # 第 1..l 層 → latent (B, 1+N, D)
  y = model.forward_plastic(z, l)     # 第 l+1..L 層 + norm + head → logits

remat（checkpoint）：
  model.set_checkpoint(k)             # 可訓練段（第 l+1 層起）的前 k 個 block 做 checkpoint；0 = 關閉
  plastic = model.plastic(l)          # 只含第 l+1..L 層的 nn.Module（共用參數），可交給 utils.remat.apply_remat
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

HEAD_DIM = 64


class RelPos2D(nn.Module):
    """AutoFormer 的 2D 相對位置編碼：依 token 之間的列、行距離查表後相加（CLS token 用第 0 列）。"""

    def __init__(self, head_dim, max_rel=14, n_tokens=65):
        super().__init__()
        self.max_rel = max_rel
        self.table_v = nn.Parameter(torch.zeros(2 * max_rel + 2, head_dim))
        self.table_h = nn.Parameter(torch.zeros(2 * max_rel + 2, head_dim))
        # 預設 token 數的索引存成 buffer（不進 state_dict）：torch.export / Rockmate（rkgb）追蹤時
        # 才認得它；放在 Python dict 裡會被當成來路不明的常數，rkgb 建圖失敗。
        dv, dh = self._compute(n_tokens, "cpu")
        self.register_buffer("index_v", dv, persistent=False)
        self.register_buffer("index_h", dh, persistent=False)
        self._cache = {}

    def _compute(self, n_tokens, device):
        n = n_tokens - 1                    # 去掉 CLS token
        side = int(n ** 0.5)
        r = torch.arange(n, device=device)
        dv = (r[None, :] // side - r[:, None] // side).clamp(-self.max_rel, self.max_rel) + self.max_rel + 1
        dh = (r[None, :] % side - r[:, None] % side).clamp(-self.max_rel, self.max_rel) + self.max_rel + 1
        dv = F.pad(dv, (1, 0, 1, 0), value=0).long()
        dh = F.pad(dh, (1, 0, 1, 0), value=0).long()
        return dv, dh

    def _index(self, n_tokens, device):
        if n_tokens == self.index_v.shape[0]:
            return self.index_v, self.index_h
        key = (n_tokens, device)
        if key not in self._cache:
            self._cache[key] = self._compute(n_tokens, device)
        return self._cache[key]

    def forward(self, n_tokens):
        dv, dh = self._index(n_tokens, self.table_v.device)
        return self.table_v[dv] + self.table_h[dh]          # (N, N, head_dim)


class Attention(nn.Module):
    def __init__(self, dim, num_heads, max_rel=14, n_tokens=65):
        super().__init__()
        self.h = num_heads
        qk = num_heads * HEAD_DIM
        self.scale = HEAD_DIM ** -0.5
        self.qkv = nn.Linear(dim, 3 * qk)
        self.proj = nn.Linear(qk, dim)
        self.rel_k = RelPos2D(HEAD_DIM, max_rel, n_tokens)
        self.rel_v = RelPos2D(HEAD_DIM, max_rel, n_tokens)

    def forward(self, x):
        B, N, _ = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, HEAD_DIM).permute(2, 0, 3, 1, 4)   # 各 (B, h, N, 64)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        rk = self.rel_k(N)                                                               # (N, N, 64)
        attn = attn + torch.einsum("bhnd,nmd->bhnm", q, rk) * self.scale
        attn = attn.softmax(dim=-1)
        out = attn @ v                                                                   # (B, h, N, 64)
        rv = self.rel_v(N)
        out = out + torch.einsum("bhnm,nmd->bhnd", attn, rv)
        out = out.transpose(1, 2).reshape(B, N, self.h * HEAD_DIM)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio, max_rel=14, n_tokens=65):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, max_rel, n_tokens)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class SubnetViT(nn.Module):
    def __init__(self, embed_dim, mlp_ratio, num_heads, img_size=128, patch_size=16,
                 num_classes=50, max_rel=14):
        super().__init__()
        assert len(mlp_ratio) == len(num_heads)
        self.config = dict(embed_dim=embed_dim, mlp_ratio=list(mlp_ratio), num_heads=list(num_heads),
                           img_size=img_size, patch_size=patch_size, num_classes=num_classes, max_rel=max_rel)
        n_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, embed_dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        self.blocks = nn.ModuleList(Block(embed_dim, h, m, max_rel, n_patches + 1)
                                    for h, m in zip(num_heads, mlp_ratio))
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self.ckpt_blocks = 0  # 可訓練段前幾個 block 做 checkpoint（不存進權重檔）

    @property
    def depth(self):
        return len(self.blocks)

    def embed(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1)
        return x + self.pos_embed

    def forward_frozen(self, x, l):
        """影像 → 第 l 層的 latent，(B, 1+N, D)"""
        x = self.embed(x)
        for blk in self.blocks[:l]:
            x = blk(x)
        return x

    def forward_plastic(self, z, l):
        """latent → logits；訓練時可訓練段的前 ckpt_blocks 個 block 用 checkpoint（只存輸入，反向時重算）"""
        for j, blk in enumerate(self.blocks[l:]):
            if j < self.ckpt_blocks and torch.is_grad_enabled():
                z = checkpoint(blk, z, use_reentrant=False)
            else:
                z = blk(z)
        z = self.norm(z)
        return self.head(z[:, 1:].mean(dim=1))

    def forward(self, x):
        return self.forward_plastic(self.forward_frozen(x, 0), 0)

    # ── remat ───────────────────────────────────────
    def set_checkpoint(self, k):
        """可訓練段的前 k 個 block 做 checkpoint（k = 0 關閉）；和 src.nas 的成本模型同一個定義"""
        assert k >= 0
        self.ckpt_blocks = k
        return self

    def plastic(self, l):
        """第 l+1..L 層 + norm + head 組成的 nn.Module（和本模型共用參數）"""
        return Plastic(self, l)

    # ── 給持續學習用的小工具 ─────────────────────────
    def frozen_modules(self, l):
        return [self.patch_embed] + list(self.blocks[:l])

    def plastic_modules(self, l):
        return list(self.blocks[l:]) + [self.norm, self.head]

    def freeze_until(self, l):
        """凍結第 1..l 層（含 patch embedding、CLS、位置編碼），其餘可訓練；回傳可訓練參數。"""
        for p in self.parameters():
            p.requires_grad_(True)
        for m in self.frozen_modules(l):
            m.eval()
            m.requires_grad_(False)
        self.cls_token.requires_grad_(False)
        self.pos_embed.requires_grad_(False)
        return [p for m in self.plastic_modules(l) for p in m.parameters()]


class Plastic(nn.Module):
    """SubnetViT 的可訓練段：有 .blocks 屬性，utils.remat 的 checkpoint 搜尋可以直接用"""

    def __init__(self, net, l):
        super().__init__()
        self.l = l
        self.blocks = nn.ModuleList(net.blocks[l:])
        self.norm, self.head = net.norm, net.head

    def forward(self, z):
        for blk in self.blocks:
            z = blk(z)
        z = self.norm(z)
        return self.head(z[:, 1:].mean(dim=1))


def load_subnet(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    model = SubnetViT(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model


def save_subnet(model, path, **extra):
    torch.save({"config": model.config, "state_dict": model.state_dict(), **extra}, path)


# ── 在 ℓ 切開成兩個獨立模型（各自擁有權重，可以分別存檔、量化、部署）────────────


class FrozenNet(nn.Module):
    """前段：patch embedding + 第 1..ℓ 層，影像 → latent (B, 1+N, D)。只推論，適合做 INT8 量化。"""

    kind = "frozen"

    def __init__(self, config, cut):
        super().__init__()
        c = config
        self.config, self.cut = dict(c), cut
        n_patches = (c["img_size"] // c["patch_size"]) ** 2
        D = c["embed_dim"]
        self.patch_embed = nn.Conv2d(3, D, c["patch_size"], c["patch_size"])
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, D))
        self.blocks = nn.ModuleList(Block(D, h, m, c["max_rel"], n_patches + 1)
                                    for h, m in zip(c["num_heads"][:cut], c["mlp_ratio"][:cut]))

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return x


class PlasticNet(nn.Module):
    """後段：第 ℓ+1..L 層 + norm + head，latent → logits。在裝置上訓練，支援 block 級 checkpoint。"""

    kind = "plastic"

    def __init__(self, config, cut):
        super().__init__()
        c = config
        self.config, self.cut = dict(c), cut
        D = c["embed_dim"]
        n_tokens = (c["img_size"] // c["patch_size"]) ** 2 + 1
        self.blocks = nn.ModuleList(Block(D, h, m, c["max_rel"], n_tokens)
                                    for h, m in zip(c["num_heads"][cut:], c["mlp_ratio"][cut:]))
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, c["num_classes"])
        self.ckpt_blocks = 0

    def set_checkpoint(self, k):
        assert k >= 0
        self.ckpt_blocks = k
        return self

    def forward(self, z):
        for j, blk in enumerate(self.blocks):
            if j < self.ckpt_blocks and torch.is_grad_enabled():
                z = checkpoint(blk, z, use_reentrant=False)
            else:
                z = blk(z)
        z = self.norm(z)
        return self.head(z[:, 1:].mean(dim=1))


PARTS = {"frozen": FrozenNet, "plastic": PlasticNet}


@torch.no_grad()
def split_net(net: SubnetViT, cut):
    """把 SubnetViT 在 ℓ=cut 切成 (FrozenNet, PlasticNet)，權重是複製的（不和 net 共用）"""
    assert 0 < cut < net.depth, f"ℓ 要介於 1 和 {net.depth - 1}"
    frozen, plastic = FrozenNet(net.config, cut), PlasticNet(net.config, cut)
    sd = net.state_dict()
    fsd = {k: sd[k] for k in ("patch_embed.weight", "patch_embed.bias", "cls_token", "pos_embed")}
    psd = {f"norm.{k}": v for k, v in net.norm.state_dict().items()}
    psd.update({f"head.{k}": v for k, v in net.head.state_dict().items()})
    for i, blk in enumerate(net.blocks):
        dst, j = (fsd, i) if i < cut else (psd, i - cut)
        dst.update({f"blocks.{j}.{k}": v for k, v in blk.state_dict().items()})
    frozen.load_state_dict({k: v.clone() for k, v in fsd.items()}, strict=True)
    plastic.load_state_dict({k: v.clone() for k, v in psd.items()}, strict=True)
    return frozen.to(net.head.weight.device), plastic.to(net.head.weight.device)


def save_part(part, path, **extra):
    torch.save({"kind": part.kind, "config": part.config, "cut": part.cut,
                "state_dict": part.state_dict(), **extra}, path)


def load_part(path, map_location="cpu"):
    """載入 save_part 存的 frozen / plastic 檔"""
    ckpt = torch.load(path, map_location=map_location)
    part = PARTS[ckpt["kind"]](ckpt["config"], ckpt["cut"])
    part.load_state_dict(ckpt["state_dict"], strict=True)
    return part
