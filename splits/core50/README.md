# CORe50 訓練 / 測試清單（NICv2-391 run 0）

影像本身（約 5.8 GB）不放 GitHub；這裡只放切分清單。說明見 [`docs/dataset.md`](../../docs/dataset.md)。

| 檔案 | 張數 | 內容 |
|---|---|---|
| `train_filelist.txt` | 119,894 | 訓練：session 1 2 4 5 6 8 9 11，依串流順序（第 0 批 → 第 390 批） |
| `train_batches.tsv` | 119,894 | 同上，多了批次編號和 session（`batch path label session`） |
| `test_filelist.txt` | 44,972 | 完整測試集：session 3 7 10 |
| `test_filelist_reduced.txt` | 2,249 | 官方精簡測試集（每 20 張取 1，完整測試集的子集） |

格式：每行「相對路徑 標籤」，例如 `s1/o1/C_01_01_000.png 0`；路徑相對於 `core50_128x128/`，標籤 0–49 對應物件 o1–o50（每 5 個是同一類）。

## 拿到分好的影像資料夾

1. 下載官方影像並解壓縮（約 5.5 GB；CC BY 4.0，使用時引用 Lomonaco & Maltoni, CoRL 2017）：
   ```bash
   mkdir -p data/core50 && cd data/core50 && curl -LO http://bias.csr.unibo.it/maltoni/download/core50/core50_128x128.zip && unzip -q core50_128x128.zip && cd ../..
   ```
2. 在專案根目錄執行（只需要 Python，不用裝其他套件）：
   ```bash
   python scripts/make_core50_split.py
   ```
   會產生 `data/core50_split/train/`、`test/`、`test_reduced/`，以及各自的 `*_filelist.txt`。預設用符號連結（幾秒完成、不多佔空間）；要整包搬到別台電腦用 `--copy`；要「一個物件一個資料夾」（`train/o01/…`，像 ImageFolder）加 `--by-object`。
