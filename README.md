# EAI Final Project：Raspberry Pi 上的持續學習系統

在 Raspberry Pi 5（1 GB 訓練記憶體預算）上，結合 **NAS + rematerialization**（Chen et al., GECCO 2025）與 **Latent Replay**（Pellegrini et al., IROS 2020），在 CORe50 串流資料上持續學習新物品。

## Quick Start 

```bash
git clone --recursive https://github.com/thisiselijah/EAI-project.git
cd EAI-project
```

### 安裝環境（uv）

用 [uv](https://docs.astral.sh/uv/) 管理 Python 版本、虛擬環境和套件（設定在 `pyproject.toml`，Python 版本在 `.python-version`）：

```bash
uv sync                  # Create .venv and install dependencies
uv sync --extra remat    # Rockmate CPU 版（remat 主線，對齊 base paper），要 C 編譯器
uv run python -m utils.subnet_split -l 9
```

第一次 `uv sync` 會產生 `uv.lock`，請一起 commit。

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

### 持續學習（CORe50 NICv2）

```bash
uv run python -m src.cl --selftest                         # 合成資料，不需要 CORe50
uv run python -m src.cl --official S --cut 11 --batches 50  # latent replay，前 50 批
uv run python -m src.cl --official S --method slda          # baseline：SLDA / naive
```

結果存在 `output/cl/`。在 Pi 上改用 `--subnet output/subnets/<檔名>.pth`（不需要 supernet 權重）。

### NAS 的代理準確率

```bash
uv run python -m src.proxy --selftest                  # 前 3 批，檢查 latent 快取和可重現性
uv run python -m src.proxy --official S --cuts 6 9 11  # 縮小版 NICv2 的代理分數（每個約 1–2 分鐘）
uv run python -m src.nas                             # NAS 預設用這個代理；--accuracy fake 只測流程
```

結果快取在 `output/proxy/results.jsonl`，同設定的 genome 不會重算。

### 記憶體公式

```bash
uv run python -m utils.memory --pi-check     # 公式 vs REPORT.md 的 Pi 實測
uv run python -m utils.memory --validate     # 隨機 genome 的訓練步峰值：公式 vs 實測（Mac 也能量）
uv run python -m utils.memory --calibrate    # Pi：量整個 process 的峰值 RSS，之後用 --fit-pi 重新擬合
```

### 依 genome 切出子網路並在第 ℓ 層分段

```bash
uv run python -m utils.subnet_split                          # 官方 T / S / B（三個 supernet），ℓ=9
uv run python -m utils.subnet_split --official S -l 6 9 11   # 同一個子網路切多個 ℓ
uv run python -m utils.subnet_split --nas output/nas/<時間>.json --rank 0 1 2
uv run python -m utils.subnet_split --official S -l 9 --bench --no-save   # 量測推論與訓練步時間
```

輸出 `output/subnets/<名稱>/`：`full.pth`（完整子網路）、`frozen.pth`（前段，影像 → latent）、`plastic.pth`（後段，latent → logits）、`genome.json`。
讀回只需要 torch 和 `autoformer_cl/vit_subnet.py`：`load_part("frozen.pth")`，或 `utils.subnet_split.load_split(<資料夾>)`。

### 匯出子網路（給 Pi 用的獨立 ViT）

```bash
uv run python autoformer_cl/export_subnet.py --selftest                 # 每個有權重的 supernet 隨機抽 genome 驗證
uv run python autoformer_cl/export_subnet.py --official AutoFormer-T --cut 9
uv run python autoformer_cl/export_subnet.py --nas output/nas/<時間>.json --rank 0   # NAS 的 top-1
```

匯出檔在 `output/subnets/`，只依賴 torch 和 `autoformer_cl/vit_subnet.py`。remat 主線用 Rockmate（`utils/remat.py`）；`net.set_checkpoint(k)`（可訓練段前 k 個 block 做 checkpoint）是 Rockmate 失敗時的備案；會檢查和 supernet 的輸出一致、在 ℓ 切開結果不變、參數量和 `src.nas` 的公式一致。

## 專案結構

| 路徑 | 內容 |
|---|---|
| `src/` | 在 Pi 上執行的主程式：CORe50 / NICv2 資料讀取（`core50`）、持續學習核心（`cl`）、訓練（Learn mode）、辨識（Recognize mode）。用 `python -m src.<模組>` 執行 |
| `utils/` | 共用工具：子網路切分（`subnet_split`）、量測（`perf`）、記憶體公式（`memory`）、remat（`remat`）、NAS（`nas`）。用 `python -m utils.<模組>` 執行 |
| `Cream/` | 子模組：microsoft/Cream，使用其中的 `AutoFormer/`（ViT supernet 與 NAS） |
| `rockmate/` | 子模組：Rockmate，自動 rematerialization 工具（CPU 版，remat 主線，對齊 base paper；patch 在 `patches/rockmate-cpu.patch`） |
| `EAI-demo/` | 子模組：現場 demo（網頁 client 和樹莓派端 server）。開發時在 `~/EAI-demo` 改，和 EAI-project 並排 |

## 簡介
### Rockmate 是在做什麼
分成四個階段，前三個只在建構時做一次：

1. 建圖（rkgb）： 追蹤模型，得到 op 層級的計算圖（linear、softmax、gelu…）。
2. 實測每個 op（rkgb）： 在樹莓派上逐個執行 op，量時間和記憶體。這是建構時最慢的一步，測試模型約 1–4 分鐘。CPU 版的記憶體用 profiler 量，時間用牆鐘計時。
3. 求解： 給定記憶體預算，找出最省時間的排程，也就是哪些 activation 要保留、哪些要刪掉之後重算。PureRotor 用動態規劃（C 寫的），PureRockmate 用 ILP（系統 CBC）。結果是一串 op：Compute(FWD)、Compute(BWD)、Delete(data / grad / base)。
4. 執行： 每個 op 編譯成一小段 Python 程式碼。
   - 前向時用 exec 依序執行，Delete 就是把張量的 .data 換成空張量。
   - autograd 要存的張量用 saved_tensors_hooks 攔截，交給 Rockmate 管理。
   - 反向時照排程重算、算梯度。

CPU 移植改了什麼： CUDA 的 stream、event、同步都改成不做事；RNG 改用 CPU 版；ILP 改用系統 CBC。另外修了兩個 bug：detach，和 del_base 刪錯對象。


