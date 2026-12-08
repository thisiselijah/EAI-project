"""
獨立的 AutoFormer 子網路（只依賴 torch）。

由 export_subnet.py 從 AutoFormer supernet 匯出：每一層都是尺寸固定的一般 nn.Linear / nn.LayerNorm，
因此可以直接使用 torch.ao.quantization.quantize_dynamic（INT8）、Rockmate、torch.utils.checkpoint，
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
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

HEAD_DIM = 64


class RelPos2D(nn.Module):
    """AutoFormer 的 2D 相對位置編碼：依 token 之間的列、行距離查表後相加（CLS token 用第 0 列）。"""

    def __init__(self, head_dim, max_rel=14):
        super().__init__()
        self.max_rel = max_rel
        self.table_v = nn.Parameter(torch.zeros(2 * max_rel + 2, head_dim))
        self.table_h = nn.Parameter(torch.zeros(2 * max_rel + 2, head_dim))
        self._cache = {}

    def _index(self, n_tokens, device):
        key = (n_tokens, device)
        if key not in self._cache:
            n = n_tokens - 1                    # 去掉 CLS token
            side = int(n ** 0.5)
            r = torch.arange(n, device=device)
            dv = (r[None, :] // side - r[:, None] // side).clamp(-self.max_rel, self.max_rel) + self.max_rel + 1
            dh = (r[None, :] % side - r[:, None] % side).clamp(-self.max_rel, self.max_rel) + self.max_rel + 1
            dv = F.pad(dv, (1, 0, 1, 0), value=0).long()
            dh = F.pad(dh, (1, 0, 1, 0), value=0).long()
            self._cache[key] = (dv, dh)
        return self._cache[key]

    def forward(self, n_tokens):
        dv, dh = self._index(n_tokens, self.table_v.device)
        return self.table_v[dv] + self.table_h[dh]          # (N, N, head_dim)


class Attention(nn.Module):
    def __init__(self, dim, num_heads, max_rel=14):
        super().__init__()
        self.h = num_heads
        qk = num_heads * HEAD_DIM
        self.scale = HEAD_DIM ** -0.5
        self.qkv = nn.Linear(dim, 3 * qk)
        self.proj = nn.Linear(qk, dim)
        self.rel_k = RelPos2D(HEAD_DIM, max_rel)
        self.rel_v = RelPos2D(HEAD_DIM, max_rel)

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
    def __init__(self, dim, num_heads, mlp_ratio, max_rel=14):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, max_rel)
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
        self.blocks = nn.ModuleList(Block(embed_dim, h, m, max_rel) for h, m in zip(num_heads, mlp_ratio))
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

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
        """latent → logits"""
        for blk in self.blocks[l:]:
            z = blk(z)
        z = self.norm(z)
        return self.head(z[:, 1:].mean(dim=1))

    def forward(self, x):
        return self.forward_plastic(self.forward_frozen(x, 0), 0)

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


def load_subnet(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location)
    model = SubnetViT(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model


def save_subnet(model, path, **extra):
    torch.save({"config": model.config, "state_dict": model.state_dict(), **extra}, path)
