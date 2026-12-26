"""
依 splits/core50/ 的清單，把 CORe50（128×128）影像分成 train/ 和 test/ 資料夾，方便不用 src.core50 的人直接拿來用。

切法（官方，NICv2-391 run 0）：session 1 2 4 5 6 8 9 11 訓練（119,894 張）、session 3 7 10 測試（44,972 張）；
test_reduced/ 是官方精簡測試集（2,249 張，測試集的子集）。說明見 docs/dataset.md。

先下載官方影像並解壓縮（約 5.5 GB，CC BY 4.0，要引用 Lomonaco & Maltoni, CoRL 2017）：
  mkdir -p data/core50 && cd data/core50
  curl -LO http://bias.csr.unibo.it/maltoni/download/core50/core50_128x128.zip && unzip -q core50_128x128.zip

再執行（在專案根目錄）：
  python scripts/make_core50_split.py                      # 預設用符號連結，不多佔空間
  python scripts/make_core50_split.py --copy               # 真的複製（約 5.8 GB，可以整包搬走）
  python scripts/make_core50_split.py --by-object          # 改成 train/o01/... 的「一個物件一個資料夾」

輸出（預設 data/core50_split/，已在 .gitignore）：
  train/s1/o1/C_01_01_000.png ...     保留原本的 session / 物件結構（預設）
  test/s3/o1/...    test_reduced/s3/o1/...
  每個資料夾旁邊有同名的 *_filelist.txt（「相對路徑 標籤」，標籤 0–49 = o1–o50）
"""

from __future__ import annotations

import argparse
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LISTS = os.path.join(ROOT, "splits", "core50")
SPLITS = {"train": "train_filelist.txt", "test": "test_filelist.txt", "test_reduced": "test_filelist_reduced.txt"}


def read_list(path):
    with open(path) as f:
        return [(rel, int(lab)) for rel, lab in (line.split() for line in f if line.strip())]


def main():
    ap = argparse.ArgumentParser(description="把 CORe50 影像分成 train / test 資料夾")
    ap.add_argument("--src", default=os.path.join(ROOT, "data", "core50", "core50_128x128"),
                    help="core50_128x128 解壓縮後的資料夾（裡面是 s1 … s11）")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "core50_split"))
    ap.add_argument("--copy", action="store_true", help="複製檔案（預設建立符號連結）")
    ap.add_argument("--by-object", action="store_true", help="輸出成 <split>/o01/<檔名>，不分 session")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    a = ap.parse_args()

    if not os.path.isdir(os.path.join(a.src, "s1")):
        raise SystemExit(f"找不到 {a.src}/s1：請先下載並解壓縮 core50_128x128.zip（見本檔開頭）")
    src = os.path.abspath(a.src)
    for split in a.splits:
        items = read_list(os.path.join(LISTS, SPLITS[split]))
        out_dir = os.path.join(a.out, split)
        lines, missing = [], 0
        for rel, lab in items:
            s = os.path.join(src, rel)
            if not os.path.exists(s):
                missing += 1
                continue
            new_rel = f"o{lab + 1:02d}/{os.path.basename(rel)}" if a.by_object else rel
            d = os.path.join(out_dir, new_rel)
            os.makedirs(os.path.dirname(d), exist_ok=True)
            if os.path.lexists(d):
                os.remove(d)
            if a.copy:
                shutil.copy2(s, d)
            else:
                os.symlink(s, d)
            lines.append(f"{new_rel} {lab}\n")
        with open(os.path.join(a.out, f"{split}_filelist.txt"), "w") as f:
            f.writelines(lines)
        print(f"{split:13s} {len(lines):6d} 張 → {os.path.relpath(out_dir, ROOT)}"
              + (f"（缺 {missing} 張）" if missing else ""))


if __name__ == "__main__":
    main()
