# 各工具的指令

都在 EAI-project 根目錄執行。環境、權重、CORe50 的準備見 [README](../README.md#quick-start)。

## 持續學習（CORe50 NICv2）

```bash
uv run python -m src.cl --selftest                         # 合成資料，不需要 CORe50
uv run python -m src.cl --official S --cut 11 --batches 50  # latent replay，前 50 批
uv run python -m src.cl --official S --method slda          # baseline：SLDA / naive
```

結果存在 `output/cl/`。在樹莓派上改用 `--subnet output/subnets/<檔名>.pth`（不需要 supernet 權重）。

## NAS 的代理準確率

```bash
uv run python -m src.proxy --selftest                  # 前 3 批，檢查 latent 快取和可重現性
uv run python -m src.proxy --official S --cuts 6 9 11  # 縮小版 NICv2 的代理分數（每個約 1–2 分鐘）
uv run python -m src.nas                             # NAS 預設用這個代理；--accuracy fake 只測流程
```

結果快取在 `output/proxy/results.jsonl`，同設定的 genome 不會重算。

## 記憶體公式

```bash
uv run python -m utils.memory --pi-check     # 公式 vs REPORT.md 的樹莓派實測
uv run python -m utils.memory --validate     # 隨機 genome 的訓練步峰值：公式 vs 實測（Mac 也能量）
uv run python -m utils.memory --calibrate    # 樹莓派：量整個 process 的峰值 RSS，之後用 --fit-pi 重新擬合
```

## 依 genome 切出子網路並在第 ℓ 層分段

```bash
uv run python -m utils.subnet_split                          # 官方 T / S / B（三個 supernet），ℓ=9
uv run python -m utils.subnet_split --official S -l 6 9 11   # 同一個子網路切多個 ℓ
uv run python -m utils.subnet_split --nas output/nas/<時間>.json --rank 0 1 2
uv run python -m utils.subnet_split --official S -l 9 --bench --no-save   # 量測推論與訓練步時間
```

輸出 `output/subnets/<名稱>/`：`full.pth`（完整子網路）、`frozen.pth`（前段，影像 → latent）、`plastic.pth`（後段，latent → logits）、`genome.json`。
讀回只需要 torch 和 `autoformer_cl/vit_subnet.py`：`load_part("frozen.pth")`，或 `utils.subnet_split.load_split(<資料夾>)`。

## 匯出子網路（給樹莓派用的獨立 ViT）

```bash
uv run python autoformer_cl/export_subnet.py --selftest                 # 每個有權重的 supernet 隨機抽 genome 驗證
uv run python autoformer_cl/export_subnet.py --official AutoFormer-T --cut 9
uv run python autoformer_cl/export_subnet.py --nas output/nas/<時間>.json --rank 0   # NAS 的 top-1
```

匯出檔在 `output/subnets/`，只依賴 torch 和 `autoformer_cl/vit_subnet.py`。remat 主線用 Rockmate（`utils/remat.py`，見 [rockmate.md](rockmate.md)）；`net.set_checkpoint(k)`（可訓練段前 k 個 block 做 checkpoint）是 Rockmate 失敗時的備案；會檢查和 supernet 的輸出一致、在 ℓ 切開結果不變、參數量和 `src.nas` 的公式一致。
