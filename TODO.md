# TODO：樹莓派 4 上的持續物件學習

實驗數據和細節見 `REPORT.md`。

## 樹莓派環境、Rockmate、成本模型

**樹莓派環境**
- [x] 樹莓派 4 8 GB，64 位元 OS（aarch64）
- [x] 裝風扇（滿載穩定在 56–58°C，不降頻）
- [x] memory cgroup
- [x] build-essential、clone、套用 Rockmate patch、`uv sync --extra remat`
- [x] PyTorch 能跑（所有平台固定 torch 2.7.1）
- [x] 量 runtime（Python + torch）記憶體：約 211–245 MiB

**Rockmate CPU 移植**（對齊 base paper；作者的 CPU 版已遺失）
- [x] CUDA 專用部分改成 CPU 版
- [x] ILP 改用系統 CBC（`coinor-cbc`）
- [x] 修正步與步之間留住 activation（detach）
- [x] 修正 `del_base`，linear 輸出的 base 沒被釋放（峰值 208.5 → 114.0 MiB，和模擬差 2.5%）
- [x] `test_cpu.py` 5 項全過
- [ ] `test_cpu.py` 的峰值測試改用 mallinfo2
- [x] 量時間倍率和求解時間：PureRotor 1.18 倍，PureRockmate 1.16 倍，求解約 5–8 分鐘（`REPORT.md` §7）
- [x] 量 Rockmate 本身的執行開銷：只有約 2%，op 時間預估也準，多出的時間就是重算（`REPORT.md` §7）
- [x] 排程檢查（`utils/sched_check.py`）：張量依賴、預算、洩漏、反向 op 次數；故意改壞的排程都抓得到；梯度和 PyTorch 一致；逐 op 實測和模擬差 ≤ 1.6 MiB。`apply_remat` 每次建好排程都會自動檢查
- [x] 排程快取：計算圖、op 實測結果和排程存到 `outputs/remat_cache`，同樣的結構不用重新建構和求解
- [x] Learn mode（AutoFormer-S，ℓ = 9、6；batch 64、FP16 buffer、不合併）用 Rockmate 壓進每步預算：峰值 344 / 304 MiB ≤ 預算 345 / 309 MiB，檢查和梯度全過（`utils/learn_rockmate.py`）
- [x] 整個 process 壓進 1 GB：VmHWM 979 / 988 MiB（快取不存權重；每步預算扣掉 Rockmate 常駐 62 / 77–90 MiB，`REPORT.md` §8）
- [x] 排除樹莓派電壓不足（換電源後 5 分鐘滿載 `throttled=0x0`）
- [x] 沒有降頻的情況下重量 PyTorch 原生的每步時間：Rockmate 倍率 ℓ = 9 ×1.23、ℓ = 6 ×1.31（`REPORT.md` §11.1）
- [ ] 和組員討論時間上限：AutoFormer-S 學一個新物件 ℓ = 9 約 137 s、ℓ = 6 約 251 s，超過 60 s
- [x] 在 cgroup 1 GB 下實測：`systemd-run --user --scope -p MemoryMax=1G -p MemorySwapMax=0 ...`，ℓ = 9 / 6 的 cgroup 峰值 962 / 896 MiB，沒有 OOM（`REPORT.md` §8）

**子網路與成本模型**
- [x] 通用子網路建構和匯出：任意 genome（三個 supernet）→ 獨立 ViT（`utils/subnet_split.py`、`autoformer_cl/export_subnet.py`）
- [ ] DeiT-S / -B 用同樣的 Frozen / Plastic 切法
- [ ] 匯出的子網路權重和參考輸出傳到樹莓派
- [ ] AutoFormer 在 128×128 的準確率（ImageNet val 子集）
- [x] 記憶體公式（`utils/memory.py`，Mac 部分）
- [x] 記憶體公式在樹莓派上校正：28 個點，平均誤差 2.9%、最大低估 7.9%，`MemoryModel` 預設值已更新（`REPORT.md` §11.2）
- [x] block 時間查找表（樹莓派，batch 64）：`output/block_lut/caatlab_20261212-172306.csv`，81 列沒有降頻，AutoFormer-S 每步加總只差 +3%（`REPORT.md` §10）
- [ ] `src/nas.py` 的 `AnalyticCost` 讀查找表
- [ ] Rockmate 時間倍率接進成本模型：`AnalyticCost.remat()` 改成 Rockmate（給定預算 → 峰值和時間），先和 brain 對介面
- [ ] T_limit：DeiT-S 只靠 Rockmate 壓進 1 GB 時的每批時間（ℓ = 6、9、11）
- [ ] 樹莓派端量測腳本：cgroup、peak RSS、每批時間、溫度和時脈
- [ ] 校正有效 GFLOPS；CIFAR-100 per-step 時間比例重現 [2]
- [ ] 驗收：成本模型在沒用來校正的子網路（約 20 個）上，記憶體和時間誤差 ≤ 15%，並報告預測和實測的 Kendall τ（`REPORT.md` §9）
- [ ] 查證 `REPORT.md` §9 引用的論文（FBNet、ProxylessNAS、OFA、HAT、HW-NAS-Bench、nn-Meter）的做法和數字

## NAS 和持續學習

- [x] NAS 骨架（`src/nas.py`）：genome、交配和突變、Algorithm 1、fitness = Acc / T
- [x] 持續學習核心：CORe50（128×128）、NICv2-391 串流、reservoir buffer（1500 筆）、SLDA、評估指標（`src/cl.py`）
- [ ] baselines：FSA + SLDA（naive fine-tune、latent replay、SLDA 已完成）
- [x] 代理準確率（`src/proxy.py`），11 個候選驗證排名相關性：Kendall τ = 0.75（`REPORT-nas.md`）
- [ ] 跑演化 NAS，產出 Pareto 前緣
- [ ] 前幾名（約 5 個）在樹莓派上用 cgroup 實測，並在 Colab 跑 NICv2-391 的 3 個 seed
- [ ] NAS 對照組：Remat-only（DeiT-S + remat）、Compressed-only、固定 backbone 列舉
- [ ] 樹莓派端訓練迴圈：端到端跑通 latent replay + remat
- [ ] 驗收：cgroup 1 GB 下跑得動、Learn mode 一次 ≤ 1 分鐘、Acc/T 優於固定 backbone 最佳者、比 SLDA 的差距 > 2σ

## Demo 和結果

- [ ] Demo：Recognize → 新物件 → Learn → 再辨識，顯示時間和記憶體
- [ ] NICv2 的準確度和遺忘曲線
- [ ] NAS 對照組的取捨圖（仿 base paper Fig. 4）

## Stretch（W7–8）

- [ ] 擴大 ℓ 的範圍
- [ ] INT8 buffer 和凍結層、latent 壓縮
- [ ] 能耗量測（USB 功率計）
- [ ] 拿到 FLORA supernet 的話，換成低秩搜尋空間再跑一次

| 順序 | 要量什麼 |
| :---: | :--- | 
| 1 | Learn mode + Rockmate 能不能跑 | 
| 2 | block 時間查找表 |  
| 3 | Rockmate 時間倍率 |
| 4 | 記憶體公式校正 |

