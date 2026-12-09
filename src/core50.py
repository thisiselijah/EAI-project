"""
core50.py：讀取 CORe50（128×128）和 NICv2 情境的批次清單。

資料放在 data/core50/（已在 .gitignore）：
  data/core50/core50_128x128/s1/o1/C_01_01_000.png ...   官方 core50_128x128.zip 解壓縮
  data/core50/filelists_NICv2/NIC_v2_391/run0/            官方 batches_filelists_NICv2.zip 解壓縮
      train_batch_00_filelist.txt ... train_batch_390_filelist.txt
      test_filelist.txt
  data/core50/test_filelist_reduced.txt                   NICv2 論文的精簡測試集（約 1/20）

下載（約 5.9 GB，CC BY 4.0，論文要引用 Lomonaco & Maltoni, CoRL 2017）：
  mkdir -p data/core50 && cd data/core50
  curl -LO http://bias.csr.unibo.it/maltoni/download/core50/core50_128x128.zip && unzip -q core50_128x128.zip
  curl -LO https://vlomonaco.github.io/core50/data/batches_filelists_NICv2.zip
  unzip -q batches_filelists_NICv2.zip -d filelists_NICv2
  curl -LO https://vlomonaco.github.io/core50/data/test_filelist_reduced.txt

清單格式：每行「相對路徑 標籤」，例如 `s2/o21/C_02_21_230.png 20`。
  - 標籤是物件編號 0–49（o1–o50），每 5 個物件是同一類（插頭、手機、剪刀…）。
  - session 3、7、10 是測試集，其餘 8 個 session 是訓練用。

NICv2-391（實際檢查 run0 的清單）：
  - 第 0 批：2999 張，10 個物件（每類 1 個），當作初始訓練。
  - 第 1–390 批：每批 300 張，都是「某個物件在某個 session」的一段連續影格，
    可能是新物件，也可能是看過的物件換了 session（新的背景、光線）。
  - 測試集：session 3、7、10 全部 44972 張，所有批次共用。

用法（在 EAI-project 根目錄）：
  uv run python -m src.core50 --check            # 檢查檔案是否齊全、列出情境統計、試讀一批
  from src.core50 import NICv2, load_images
  sc = NICv2()                                   # NIC_v2_391、run 0
  x, y = load_images(sc.train[1])                # uint8 (300, 3, 128, 128)、long (300,)
  x = normalize(x)                               # float，ImageNet 平均和標準差（AutoFormer 訓練時用的）
"""

from __future__ import annotations

import argparse
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

# 環境變數 CORE50_ROOT 可以改資料位置（例如叢集上解壓到節點本機的 $TMPDIR，比共享檔案系統讀小檔快）
ROOT = os.environ.get("CORE50_ROOT") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "core50")
IMG_DIR = "core50_128x128"
FILELISTS = "filelists_NICv2"

NUM_OBJECTS = 50
NUM_CATEGORIES = 10
TEST_SESSIONS = (3, 7, 10)
CATEGORIES = (  # 物件 o1–o5、o6–o10 … 依序屬於這 10 類
    "plug_adapter", "mobile_phone", "scissors", "light_bulb", "can",
    "glasses", "ball", "marker", "cup", "remote_control",
)

# timm 的 IMAGENET_DEFAULT_MEAN / STD（Cream/AutoFormer/lib/datasets.py 用的）
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

_NAME = re.compile(r"C_(\d+)_(\d+)_(\d+)\.png$")


class Item(NamedTuple):
    path: str  # 相對於 core50_128x128/
    label: int  # 物件 0–49
    session: int  # 1–11
    frame: int  # 影格編號

    @property
    def category(self) -> int:
        return self.label // 5


def parse_filelist(path: str) -> List[Item]:
    items = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rel, label = line.split()
            m = _NAME.search(rel)
            if m is None:
                raise ValueError(f"無法解析檔名：{rel}（{path}）")
            items.append(Item(rel, int(label), int(m.group(1)), int(m.group(3))))
    return items


class NICv2:
    """一個 NICv2 情境的一個 run：train[0] 是初始批次，train[1:] 是增量批次"""

    def __init__(self, root: str = ROOT, scenario: str = "NIC_v2_391", run: int = 0):
        self.root, self.scenario, self.run = root, scenario, run
        d = os.path.join(root, FILELISTS, scenario, f"run{run}")
        if not os.path.isdir(d):
            raise FileNotFoundError(f"找不到批次清單 {d}，下載方式見 src/core50.py 開頭的說明")
        n = sum(1 for f in os.listdir(d) if f.startswith("train_batch_"))
        self.train: List[List[Item]] = [
            parse_filelist(os.path.join(d, f"train_batch_{i:02d}_filelist.txt")) for i in range(n)
        ]
        self._dir = d

    @property
    def img_root(self) -> str:
        return os.path.join(self.root, IMG_DIR)

    def test(self, reduced: bool = False) -> List[Item]:
        """完整測試集（44972 張），或 NICv2 論文的精簡測試集（約 1/20）"""
        path = (os.path.join(self.root, "test_filelist_reduced.txt") if reduced
                else os.path.join(self._dir, "test_filelist.txt"))
        return parse_filelist(path)

    def __len__(self) -> int:
        return len(self.train)


def subsample(items: Sequence[Item], keep: float = 0.2) -> List[Item]:
    """
    時間降採樣：依（物件、session、影格）排序後每隔 round(1/keep) 張取一張。
    對應 Learn mode「影格以 20 fps 進來，只留 20%」。清單本身是打亂的，所以要先排序。
    """
    if keep >= 1:
        return list(items)
    step = max(1, round(1 / keep))
    ordered = sorted(items, key=lambda it: (it.label, it.session, it.frame))
    return ordered[::step]


def _read(path: str) -> np.ndarray:
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_images(items: Sequence[Item], root: str = ROOT, workers: int = 8) -> Tuple[torch.Tensor, torch.Tensor]:
    """讀成 uint8 (N, 3, H, W) 和 long (N,)；先存 uint8 比較省記憶體，要用時再 normalize()"""
    img_root = os.path.join(root, IMG_DIR)
    paths = [os.path.join(img_root, it.path) for it in items]
    with ThreadPoolExecutor(workers) as ex:
        arrays = list(ex.map(_read, paths))
    x = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor([it.label for it in items], dtype=torch.long)
    return x, y


def normalize(x: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """uint8 (N, 3, H, W) → 用 ImageNet 平均和標準差正規化的浮點數"""
    mean = torch.tensor(MEAN, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=dtype).view(1, 3, 1, 1)
    return (x.to(dtype) / 255 - mean) / std


def iter_batches(items: Sequence[Item], batch_size: int, root: str = ROOT) -> Iterable[Tuple[torch.Tensor, torch.Tensor]]:
    """分段讀取（給測試集這種一次讀不完的清單）：每次回傳 normalize 過的一段"""
    for i in range(0, len(items), batch_size):
        x, y = load_images(items[i:i + batch_size], root)
        yield normalize(x), y


# =====================================================================
# 檢查
# =====================================================================


def describe(sc: NICv2) -> dict:
    """情境統計：每批大小、每批是新物件還是看過的物件"""
    seen, new_obj, sizes = set(), 0, []
    for b in sc.train[1:]:
        sizes.append(len(b))
        labels = {it.label for it in b}
        if labels - seen - {it.label for it in sc.train[0]}:
            new_obj += 1
        seen |= labels
    init = sc.train[0]
    return {
        "batches": len(sc.train),
        "initial_images": len(init),
        "initial_objects": sorted({it.label for it in init}),
        "incremental_size_min_max": (min(sizes), max(sizes)) if sizes else None,
        "batches_with_new_object": new_obj,
        "train_images": sum(len(b) for b in sc.train),
        "test_images": len(sc.test()),
        "test_reduced_images": len(sc.test(reduced=True)),
    }


def check(root: str = ROOT, scenario: str = "NIC_v2_391", run: int = 0, verify_all: bool = False):
    sc = NICv2(root, scenario, run)
    for k, v in describe(sc).items():
        print(f"{k:>26}: {v}")

    img_root = sc.img_root
    if not os.path.isdir(img_root):
        print(f"✗ 找不到影像資料夾 {img_root}（core50_128x128.zip 還沒解壓縮？）")
        return
    lists = [*sc.train, sc.test()] if verify_all else [sc.train[0], sc.train[1], sc.test(reduced=True)]
    missing = [it.path for lst in lists for it in lst if not os.path.exists(os.path.join(img_root, it.path))]
    total = sum(len(l) for l in lists)
    print(f"{'檔案檢查':>24}: {total - len(missing)}/{total} 存在" + ("（全部清單）" if verify_all else "（初始批次、第 1 批、精簡測試集）"))
    if missing:
        print("  缺少，例如：", missing[:5])
        return

    t = time.perf_counter()
    x, y = load_images(sc.train[1], root)
    dt = time.perf_counter() - t
    xn = normalize(x)
    print(f"{'讀取第 1 批':>23}: {tuple(x.shape)} {x.dtype}，{dt:.2f} s（{len(y) / dt:.0f} 張/秒）")
    print(f"{'標籤':>24}: {sorted(set(y.tolist()))}（類別 {sorted({it.category for it in sc.train[1]})}）")
    print(f"{'normalize 後':>23}: mean {xn.mean():.3f}，std {xn.std():.3f}")
    print(f"{'降採樣 20%':>23}: {len(sc.train[1])} → {len(subsample(sc.train[1]))} 張")


def main():
    p = argparse.ArgumentParser(description="CORe50 / NICv2 資料讀取")
    p.add_argument("--check", action="store_true", help="檢查資料、列出情境統計、試讀一批")
    p.add_argument("--all", action="store_true", help="--check 時檢查全部清單的檔案（較慢）")
    p.add_argument("--root", default=ROOT)
    p.add_argument("--scenario", default="NIC_v2_391", choices=["NIC_v2_79", "NIC_v2_196", "NIC_v2_391"])
    p.add_argument("--run", type=int, default=0)
    a = p.parse_args()
    if a.check:
        check(a.root, a.scenario, a.run, a.all)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
