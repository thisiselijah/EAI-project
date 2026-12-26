# 實驗報告：樹莓派 4 上的記憶體、時間與 Rockmate 量測

最後更新 2026-12-18　量測：teenSpirit（分支 `feature/training-on-pi`）

所有數字都是樹莓派 4 上的實測。這份只放量測設定、數字和結論；NAS 和準確率見 `REPORT-nas.md`，整理過的版本見 `docs/handout.md` §5。

## 1. 設定

| 項目 | 設定 |
|---|---|
| 硬體 | Raspberry Pi 4B 8 GB（Cortex-A72，4 核，1800 MHz），加裝風扇 |
| 軟體 | Raspberry Pi OS 64 位元；Python 3.11、torch 2.7.1+cpu、4 threads；Rockmate / rkgb（CPU 移植版，`patches/rockmate-cpu.patch`），ILP 用系統 CBC 2.10.12 |
| 記憶體限制 | `systemd-run --user --scope -p MemoryMax=1G -p MemorySwapMax=0`；讀 cgroup `memory.peak` |
| 記憶體量測 | 整個 process：`VmHWM`；訓練步：背景取樣 glibc `mallinfo2()`（PyTorch profiler 只量單一步時會漏記常駐記憶體，不採用） |
| 狀態檢查 | 正式數字的量測期間全程 `throttled=0x0`（沒有降頻、沒有電壓不足），37–63°C；四核滿載 5 分鐘穩定在 56–58°C，約 29–31 GFLOP/s |
| Learn mode | 和 NAS 相同：batch 64、buffer 1500 筆 FP16、新舊 latent 不合併、SGD momentum；學一個新物件 = 60 張凍結段前向 + 12 個訓練步 |

## 2. Rockmate 在 CPU 上

作者的 CPU 版 Rockmate 已遺失，所以自己移植。移植時修了兩個記憶體問題：
- backward 後 activation 沒有釋放：把排程裡帶 `grad_fn` 的張量 detach。
- `del_base` 刪錯對象：CPU 上 linear 的輸出是 view，base 一直沒有釋放。

**記憶體**（`test_cpu.py` 的 4 個 block，dim 192，batch 64，預算 110.2 MiB）：

| | PyTorch | Rockmate 修正前 | **Rockmate 修正後** | Rockmate 模擬 |
|---|---|---|---|---|
| 單步峰值 | 229.9 MiB | 208.5 MiB | **114.0 MiB** | 103.8 MiB |
| 步與步之間常駐 | +0.5 MiB | +117.4 MiB | +7.6 MiB（梯度） | — |

修正後 activation 峰值 106.4 MiB，和模擬差 2.5%，`test_cpu.py` 5 項全部通過。

**時間**（4 個 DeiT-S block，dim 384，batch 128，預算是原本峰值的 50%）：

| 做法 | 峰值（模擬） | 每步 | 倍率 | 建構 + 求解 |
|---|---|---|---|---|
| 不做 remat | 891.3 MiB | 16.6 s | 1.00 | — |
| PureRotor | 443.5 MiB（441.4） | 19.6 s | 1.18 | 約 4.8 分鐘 |
| PureRockmate | 443.9 MiB（441.9） | 19.2 s | 1.16 | 約 8.4 分鐘 |

- 大模型上實測峰值和模擬也只差約 0.5%。
- **Rockmate 本身的開銷約 2%**：不重算時每步 16.82 s，PyTorch 是 16.46 s。
- **rkgb 預估的 op 時間誤差 2–5%**。多出的 18% 就是重算：59 個前向 op 重算了 36 個，共 3.02 s。

## 3. Learn mode 加 Rockmate 放進 1 GiB

AutoFormer-S（隨機權重、隨機資料）。每步預算 = 1 GiB 扣掉訓練步以外的常駐記憶體，再扣掉 Rockmate 自己的常駐記憶體（reserve）。

| AutoFormer-S | ℓ = 9 | ℓ = 6 |
|---|---|---|
| PyTorch 原生的訓練步峰值 | 489 MiB | 819 MiB |
| Rockmate 常駐（reserve） | 62 MiB | 76–90 MiB |
| 每步預算 | 290 MiB（原生的 59%） | 229 MiB（28%） |
| Rockmate 訓練步峰值（模擬） | 289 MiB（287） | 222 MiB（220） |
| 整個 process 的 VmHWM | 993 MiB | 992 MiB |
| **cgroup 峰值（`memory.peak`）** | **962 MiB** | **896 MiB** |
| OOM | 0 | 0 |
| 每步時間 | 10.9 s | 20.6 s |
| 凍結段 | 101 ms／張 | 64 ms／張 |
| **學一個新物件** | **約 137 s** | **約 251 s** |

- **AutoFormer-S 切在 ℓ = 9、6 用 Rockmate 都能在 1 GiB、禁用 swap 下跑完**；不做 remat 的話放不進 1 GiB。
- 排程檢查、梯度和 PyTorch 一致、逐 op 記憶體比對（最多差 7.5 MiB）全部通過。
- Rockmate 自己常駐約 60–90 MiB，隨排程的 op 數增加，記憶體公式要另外算。
- 時間都超過 60 s 的上限，所以這兩個設定只在 5 分鐘情境可行。

## 4. Rockmate 時間倍率

同一個 process 裡先量 PyTorch 原生、再量 Rockmate，排程和預算照 §3（`output/learn_rockmate/ratio_l{9,6}.json`）：

| AutoFormer-S | PyTorch 原生 | Rockmate | 倍率 | 預算 / 原生峰值 | 重算的 op |
|---|---|---|---|---|---|
| ℓ = 9 | 8.87 s，489 MiB | 10.90 s，289 MiB | **×1.23** | 59% | 49 / 577 |
| ℓ = 6 | 15.25 s，819 MiB | 20.05 s，222 MiB | **×1.31** | 28% | 147 / 1121 |

預算壓得越低越慢：壓到原生的 59% 慢 23%，壓到 28% 慢 31%。NAS 的 remat 時間就用這兩個倍率，其他 ℓ 線性內插。

## 5. block 時間查找表（batch 64）

在 cgroup 1 GiB 下量搜尋空間的 57 種 block，加上官方 AutoFormer-T 用的 mlp 3.0、patch embedding、分類頭，共 81 列；每種暖身 3 次、計時 10 次取中位數。結果在 `output/block_lut/caatlab_20261212-172306.csv`。

| supernet | 訓練一步（前向 + 反向） | 凍結段前向（60 張） | SGD | activation 峰值 |
|---|---|---|---|---|
| tiny | 0.91 s | 0.27 s | 7 ms | 78 MiB |
| small | 2.03 s | 0.60 s | 18 ms | 130 MiB |
| base | 4.16 s | 1.32 s | 37 ms | 198 MiB |

**查找表加總 vs 直接量**（AutoFormer-S，不做 remat）：

| | 查找表 | 實測 | 差 |
|---|---|---|---|
| ℓ = 9 每步 | 9.17 s | 8.87 s | +3% |
| ℓ = 6 每步 | 15.55 s | 15.25 s | +2% |
| ℓ = 9 凍結段 | 92 ms／張 | 99 ms／張 | −7% |
| ℓ = 6 凍結段 | 61 ms／張 | 64 ms／張 | −5% |

**官方子網路學一個新物件的時間**（查找表，不做 remat）：

| | ℓ = 11 | ℓ = 9 | ℓ = 6 |
|---|---|---|---|
| AutoFormer-T | 20 s | 38 s | 64 s |
| AutoFormer-S | 60 s | 116 s | 190 s |
| AutoFormer-B | 165 s | 262 s | 408 s |

60 s 內只有 T 的 ℓ = 11、9，和剛好壓線的 S ℓ = 11。

## 6. 記憶體公式校正

官方 T / S / B（ℓ = 6、9、11）和 6 個隨機子網路，各量「不做 checkpoint」和「可訓練段一半 checkpoint」，共 28 個點，每個點用獨立的 process 讀 VmHWM（`output/memory/pi_rss.json`）。

| | runtime | fragmentation | 平均絕對誤差 | 最大低估 | 最大高估 |
|---|---|---|---|---|---|
| 舊係數（5 個點） | 245 MiB | 130.3 MiB + 0.123 × 峰值 | 4.9% | −10.2% | +11.6% |
| **新係數（28 個點）** | **211 MiB** | **108.7 MiB + 0.357 × 峰值** | **2.9%** | **−7.9%** | **+5.8%** |

- 最大的低估是 tiny ℓ = 6（少 66–68 MiB），所以公式值 ≤ 約 940 MiB（1 GiB 的 92%）才算安全。5 分鐘 NAS 因此用 950 MiB 預算。
- 訓練步峰值公式和實測差 +2.7% / +1.2%（S ℓ = 9 / 6）。
- 用新係數預測 §3 的 Rockmate 實測：預測 1035 / 1012 MiB，實測 993 / 992 MiB，偏保守 2–4%。

## 7. NAS 選出模型的初步實測

用 demo 的樹莓派端程式（thisiselijah/EAI-demo 的 `raspberry/`）和**合成影像**跑完整流程，worker 在 cgroup 1 GiB 裡：

| | nas-p2-l11 | nas-p12-l10 | NAS 估計（p2 / p12） |
|---|---|---|---|
| 每個訓練步 | 約 1.6 s | 約 2.5–3.5 s | 1.5 / 3.2 s |
| 凍結段 60 張 | 約 7 s | — | 5.2 / 4.8 s |
| cgroup 峰值 | 480–580 MiB | 607–719 MiB | 639 / 776 MiB |
| 辨識一張 | 約 400 ms | — | — |

- 兩個模型都在 60 s、1 GiB 內。可訓練段只有 1–2 個 block，不需要 remat：nas-p12-l10 關掉 remat 峰值 719 MiB。
- 這是初步數字：時間只有大約值，nas-p12-l10 也沒有凍結段時間。正式數字要用 `utils/pi_learn --cgroup 1G` 量 T_learn 分段、峰值和溫度。

## 8. 限制

- **時間沒有算 page fault**：glibc 用 mmap 配置大張量、用完歸還，每步要重新清零分頁，約佔每步 3–6%；查找表和 rkgb 的時間模型都沒算這一項。
- **查找表還沒做獨立驗收**：目前只和 AutoFormer-S 的兩個切點比過（≤ 7%）。還要在沒拿來建表的約 20 個子網路上，報告誤差和 Kendall τ。
- **ILP 有時間上限**：87 次求解中有 6 次撞到 60 秒上限，這時排程會和 CBC 版本有關。
- 查找表的做法和 FBNet、ProxylessNAS、HAT 等論文類似，寫進論文前要查證原文。

## 9. 結論

1. **Rockmate 移植到 CPU 後和模擬一致**：記憶體差 0.5–2.5%，本身開銷約 2%，op 時間預估誤差 2–5%。
2. **AutoFormer-S 用 Rockmate 可以在 1 GiB cgroup 裡跑 Learn mode**：ℓ = 9 / 6 的峰值 962 / 896 MiB，代價是每步慢 23% / 31%，學一個新物件約 137 / 251 s。
3. **NAS 用的成本模型有樹莓派數據支撐**：
   - block 查找表的每步時間誤差 2–3%。
   - 記憶體公式平均誤差 2.9%、最大低估 7.9%。
   - Rockmate 倍率 ×1.23 / ×1.31。
4. **NAS 選出的 nas-p12-l10、nas-p2-l11 初步實測都在 60 s、1 GiB 內**，正式量測待補。

## 附錄 A：早期設定（batch 128）的量測

`utils/memory.py` 的 `PI_POINTS`（`--pi-check`）用這組點。設定：AutoFormer-S、batch 128、buffer 1500 筆 FP32、不做 remat；當時還沒裝風扇，時間有降頻，不採用。

| ℓ | 可訓練參數 | 訓練步峰值 | 整個 process 最高 RSS |
|---|---|---|---|
| 11 | 3.54M | 496.7 MiB | 1163.8 MiB |
| 9 | 7.30M | 964.8 MiB | 1731.7 MiB |
| 6 | 12.54M | 1618.1 MiB | 2483.3 MiB |
| 9，checkpoint 1 個 block | 7.30M | 743.0 MiB | 1502.5 MiB |

runtime（Python + torch，還沒建模型時的 RSS）約 211–245 MiB，每次執行會浮動；ℓ = 9 在 runtime 245.5 MiB 時重量一次，RSS 1754.3 MiB。
