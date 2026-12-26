# EAI Final Project：樹莓派上的持續學習系統

在樹莓派 4（8 GB，訓練程序限制在 1 GB）上，結合 **NAS + rematerialization**（Chen et al., GECCO 2025）與 **Latent Replay**（Pellegrini et al., IROS 2020），在 CORe50 串流資料上持續學習新物品。

## 文件

| 文件 | 內容 |
|---|---|
| [REPORT.md](REPORT.md) | 樹莓派上的記憶體與 remat 量測：Rockmate CPU 移植、Learn mode 壓進 1 GB、block 時間查找表、記憶體公式校正、NAS 模型初步實測 |
| [REPORT-nas.md](REPORT-nas.md) | NAS 結果：完整測試集 3 seeds 主結果、搜尋、代理準確率、論點 2–4 |
| [docs/handout.md](docs/handout.md)（[PDF](docs/handout.pdf)） | 團隊講義：設計理由、提案對照、demo 設定、待辦清單（§10.2） |
| [docs/dataset.md](docs/dataset.md) | CORe50 / NICv2-391 的訓練和測試切法、每個實驗用哪份測試集 |
| [docs/usage.md](docs/usage.md) | 各工具的指令：持續學習、代理準確率、記憶體公式、子網路切分和匯出 |
| [docs/rockmate.md](docs/rockmate.md) | Rockmate 的運作方式和 CPU 移植 |
| [docs/papers/](docs/papers/) | base paper（Chen et al., GECCO 2025） |
| 圖 | 不放 repo，在 Google Drive `EAI/EAI_figures`（重畫：`scripts/plot_*.py`） |
| [EAI-demo](https://github.com/thisiselijah/EAI-demo) | 現場 demo：網頁 client 和樹莓派端 server |

## Quick Start

```bash
git clone --recursive https://github.com/thisiselijah/EAI-project.git
cd EAI-project
```

已經 clone 過的話：`git pull && git submodule update --init --recursive`

### 安裝環境（uv）

用 [uv](https://docs.astral.sh/uv/) 管理 Python 版本、虛擬環境和套件（設定在 `pyproject.toml`，Python 版本在 `.python-version`）：

```bash
uv sync                  # Create .venv and install dependencies
uv sync --extra remat    # Rockmate CPU 版（remat 主線，對齊 base paper），要 C 編譯器
uv run python -m utils.subnet_split -l 9
```

### 下載預訓練權重（不放在 git 裡）

把權重放在 repo 裡的 `weights/`（已在 `.gitignore`，不會被 commit；也可以放在 repo 外一層的 `../weights/`）：

```bash
mkdir -p weights && cd weights
# AutoFormer 官方 supernet：tiny（47 MB）、small（139 MB）、base（321 MB），NAS 三個都要
for n in tiny small base; do
  wget https://github.com/silent-chen/AutoFormer-model-zoo/releases/download/v1.0/supernet-$n.pth
done
# 官方 DeiT-S（88 MB，選用）
wget https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth
cd ..
```

### 下載 CORe50（約 5.9 GB，不放在 git 裡）

放在 `data/core50/`（已在 `.gitignore`）。授權 CC BY 4.0，論文要引用 Lomonaco & Maltoni（CoRL 2017）。

```bash
mkdir -p data/core50 && cd data/core50
curl -LO http://bias.csr.unibo.it/maltoni/download/core50/core50_128x128.zip && unzip -q core50_128x128.zip
curl -LO https://vlomonaco.github.io/core50/data/batches_filelists_NICv2.zip
unzip -q batches_filelists_NICv2.zip -d filelists_NICv2
curl -LO https://vlomonaco.github.io/core50/data/test_filelist_reduced.txt
cd ../..
uv run python -m src.core50 --check   # 檢查檔案、列出 NICv2-391 的統計、試讀一批
```

接下來各工具的指令見 [docs/usage.md](docs/usage.md)。

## 專案結構

| 路徑 | 內容 |
|---|---|
| `src/` | 主程式：CORe50 / NICv2 讀取（`core50`）、持續學習（`cl`）、NAS（`nas`）、代理準確率（`proxy`、`validate_proxy`）、完整測試集多 seed 實驗（`seeds`）、在目標裝置直接量的成本模型（`measured_cost`）。用 `python -m src.<模組>` 執行 |
| `utils/` | 共用工具：子網路切分（`subnet_split`）、量測和 block 時間查找表（`perf`）、記憶體公式（`memory`）、remat（`remat`、`sched_check`）、Learn mode + Rockmate 實測（`learn_rockmate`、樹莓派 cgroup 版 `pi_learn`）、特徵品質檢查（`feature_check`）、新物件偵測的 AUROC（`novelty`）。用 `python -m utils.<模組>` 執行 |
| `autoformer_cl/` | 獨立的 ViT 子網路和在 ℓ 切開（`vit_subnet`）、從 supernet 匯出（`export_subnet`） |
| `patches/` | Rockmate 的 CPU 移植 patch |
| `scripts/` | 畫圖（`plot_*`）、Markdown 轉 PDF（`md2pdf`）、依清單切 CORe50 資料夾（`make_core50_split`）；`nano5/` 是國網中心 Nano5（Slurm）的腳本 |
| `splits/core50/` | NICv2-391 run 0 的訓練 / 測試檔案清單（說明見該資料夾的 README） |
| `output/` | 樹莓派量測結果（block 時間查找表、Rockmate 時間倍率、記憶體校正）；其他輸出不進 git |
| `weights/` | 權重（不進 git） |
| `docs/` | 文件和論文 |
| `Cream/` | 子模組：microsoft/Cream，使用其中的 `AutoFormer/`（ViT supernet 與 NAS） |
| `rockmate/` | 子模組：Rockmate，自動 rematerialization 工具（CPU 版，remat 主線，對齊 base paper；見 [docs/rockmate.md](docs/rockmate.md)） |
| `EAI-demo/` | 子模組：現場 demo（網頁 client 和樹莓派端 server）。開發時在 `~/EAI-demo` 改，和 EAI-project 並排 |
