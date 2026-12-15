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
- [x] 時間上限：維持 60 s（2026-12-15 決定；提案簡報 p.19 寫的是 ≤ 5 min，報告要說明）。AutoFormer-S 學一個新物件 ℓ = 9 約 137 s、ℓ = 6 約 251 s，超過上限
- [x] 在 cgroup 1 GB 下實測：`systemd-run --user --scope -p MemoryMax=1G -p MemorySwapMax=0 ...`，ℓ = 9 / 6 的 cgroup 峰值 962 / 896 MiB，沒有 OOM（`REPORT.md` §8）

**子網路與成本模型**
- [x] 通用子網路建構和匯出：任意 genome（三個 supernet）→ 獨立 ViT（`utils/subnet_split.py`、`autoformer_cl/export_subnet.py`）
- [ ] DeiT-S / -B 用同樣的 Frozen / Plastic 切法
- [ ] 匯出的子網路權重和參考輸出傳到樹莓派
- [ ] AutoFormer 在 128×128 的準確率（ImageNet val 子集）
- [x] 記憶體公式（`utils/memory.py`，Mac 部分）
- [x] 記憶體公式在樹莓派上校正：28 個點，平均誤差 2.9%、最大低估 7.9%，`MemoryModel` 預設值已更新（`REPORT.md` §11.2）
- [x] block 時間查找表（樹莓派，batch 64）：`output/block_lut/caatlab_20261212-172306.csv`，81 列沒有降頻，AutoFormer-S 每步加總只差 +3%（`REPORT.md` §10）
- [x] `src/nas.py` 的 `AnalyticCost` 讀查找表（brain，`--lut`；見下方 NAS 段）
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
- [x] 代理準確率（`src/proxy.py`），11 個候選驗證排名相關性：Kendall τ = 0.75（`REPORT-nas.md` §5）
- [x] Learn mode 改成 batch 64 + FP16 buffer + 不合併，S 的三個切點放得進 1 GB、準確率不變（`REPORT-nas.md` §7）
- [x] lr 在新 Learn mode 下重選：維持 0.01（Nano5，S × ℓ × 3 個 lr，`REPORT-nas.md` §3）
- [x] 代理設定比較 7 種：維持 20 批、第 0 批 25%、1 個 seed；代理的雜訊主要來自抽到哪幾批（`REPORT-nas.md` §5）
- [x] NAS 試跑（Nano5，佔位時間模型，1045 個代理、約 40 分）：只剩 tiny 和少數 S-l11 可行；Pareto 前緣 nas-p0（tiny ℓ=11）、nas-p1（tiny ℓ=9）完整 final 78.1 / 78.4%，比官方 T-l11 / T-l9 高 1.0 / 1.7（1 個 seed）。代理高估 NAS 選出的候選（從上千個挑最高分的選擇偏差）
- [x] `src/nas.py` 的 `AnalyticCost` 讀 block 查找表（`output/block_lut/caatlab_20261212-172306.csv`，`--lut`）：官方 9 個子網路的 T_learn 和 `REPORT.md` §10 一致；舊的 FLOPs 估計對 S 準、對 tiny 低估約 2 倍。用新時間重算 NAS 試跑的 1050 個可行候選：49 個變成超時（多是 tiny ℓ=6、S ℓ=11），Pareto 前緣不變（nas-p0 T_learn 11 s、nas-p1 28 s）
- [ ] remat 接進成本模型：搜尋時用記憶體公式 + Rockmate 實測倍率（ℓ 9 ×1.23、ℓ 6 ×1.31）估算，不對每個候選解 ILP；和 teenSpirit 對介面
- [x] 正式 NAS（Nano5，`--fitness acc`，切點 6–12，30 代，樹莓派時間）：評估 2507 個、可行 1550、時間淘汰 874（記憶體只 83），代理 1542 個約 67 分。最佳 small e320 ℓ=10：代理 75.1%、T_learn 44 s、785 MiB，比所有官方子網路的代理分數高；前 10 名幾乎相同。結果 `output/nas_acc/20261214-013959.json`（`REPORT-nas.md` §11）
- [x] 第二階段：Pareto 前緣 14 個 + 前 3 名用完整實驗重排。限制內最好 small e320 ℓ=10 完整 81.9%（43 s），比官方 T-l11 高 4.8、比隨機 S-l11 高 1.1；前緣 11 s 78.4% → 23 s 80.6% → 43 s 81.9%。代理高估 NAS 候選平均 4.6、最多 7.4 個百分點（`REPORT-nas.md` §11）
- [x] 論文用圖 3 張：代理驗證、選擇偏差、準確率 vs 樹莓派時間（含 3 個 seed 的範圍）（`figures/`，`scripts/plot_proxy_vs_full.py`）
- [x] 決定（2026-12-15）：時間上限維持 60 s、fitness 用「限制內準確率最高」（Acc）；demo 用 nas-p12（small e320 ℓ=10，T_learn 估計 43 s、785 MiB，完整 81.7 ± 0.2%，不需要 remat）
- [x] remat 時間接 Rockmate 實測倍率：`src/nas.py --remat-time rockmate`（記憶體仍用 checkpoint 估計；時間 = 不 remat 的 T_train × ℓ 6 ×1.315 / ℓ 9 ×1.229，其他 ℓ 線性內插）。官方 S-l6 / S-l9 估 249 / 141 s，Pi 實測 251 / 137 s（舊的 checkpoint 估計 214 / 124 s）。預設仍是 checkpoint，60 s 的結果不變
- [ ] 試跑 5 min + Rockmate（提案設定；60 s 的結果保留）：`--fitness acc --learn-limit 300 --remat-time rockmate --budget-mib 950 --cuts 6 7 8 9 10 11 12 --generations 30 --out-dir output/nas_5min`。記憶體預算 950 MiB（留約 7% 安全邊界，對應記憶體公式最多低估 7.9%；60 s 那輪是 1024 MiB，報告要說明）。本機用假準確率乾跑：可行 300 個裡 253 個要 remat，base 全部被記憶體淘汰。跑完再做第二階段完整重排（和 S-l6 / S-l9 + Rockmate 比）
- [x] ~~（可選）fitness = Acc/T 再跑一次~~：不跑。試跑已經顯示 Acc/T 會退化成選最快的模型（前 10 名都是 tiny ℓ=11；準確率只差約 1.15 倍、時間差約 40 倍），時間上限和 remat 都不起作用；正式搜尋用「限制內準確率最高」
- [x] 前緣 nas-p0（11 s）、nas-p2（23 s）、nas-p12（43 s）和對照 T-l11、rand1-S-l11 × 3 seed（`src.seeds`）：nas-p12 81.7 ± 0.2%，比 T-l11 高 4.7 ± 0.3（3 個 seed 都贏）；比隨機 rand1-S-l11 只高 1.2 ± 1.3（不顯著）；nas-p2 和隨機打平但快 7 s；nas-p0 對 T-l11 +0.8 ± 0.8（不顯著）（`REPORT-nas.md` §11，圖 c 加了 seed 範圍）
- [ ] 完整測試集重算（精簡測試集同時用來挑模型和報告，會偏樂觀；`DATASET.md` §5）：Nano5 `sbatch scripts/nano5/seeds.sbatch --full-test --slda S`（5 個候選 × 3 seeds 全部重跑 + SLDA，約 1–2 小時），結果 `output/seeds/*-fulltest.json`；報告的最終數字改用這份
- [ ] 固定 backbone 列舉對照組：small e320 / e384 × ℓ 10–12 等少數宏觀設定，看 NAS 的逐層微調實際貢獻多少
- [ ] 前幾名（約 5 個）在樹莓派上用 cgroup 實測，並在 Nano5 跑 NICv2-391 的 3 個 seed
- [ ] NAS 對照組：Remat-only（DeiT-S + remat）、Compressed-only、固定 backbone 列舉
- [ ] 樹莓派端訓練迴圈：端到端跑通 latent replay + remat
- [ ] 驗收：cgroup 1 GB 下跑得動、Learn mode 一次 ≤ 1 分鐘、Acc/T 優於固定 backbone 最佳者、比 SLDA 的差距 > 2σ

**國網 Nano5（晶創25，H100）**：完整實驗和代理都在這裡跑（S 的完整實驗 2–6 分、代理 2–5 s／個）。腳本在 `scripts/nano5/`，細節和踩過的坑見 `REPORT-nas.md` §8。

| 步驟 | 在哪裡 | 指令 |
|---|---|---|
| 登入 | Mac | `ssh -o ServerAliveInterval=60 <主機帳號>@nano5.nchc.org.tw`（密碼 + OTP） |
| 更新 | Nano5 | `cd ~/EAI-project && git pull`（第一次先 `bash scripts/nano5/setup.sh`；CORe50 從 Mac 用 `sftp -P 2222` 的 `reput` 上傳） |
| 送出 | Nano5 | `mkdir -p logs && DATA_DIR=data/core50 sbatch scripts/nano5/<validate_proxy / lr_sweep / proxy_sweep / nas>.sbatch [參數]` |
| 狀態 | Nano5 | `squeue -u $USER`（看一次就好；空了就是跑完、停止計費）；`sacct -j <jobid>` 看 `COMPLETED` / `FAILED` |
| 輸出 | Nano5 | `tail -n 30 logs/<job 名稱>-<jobid>.out` |
| 傳回 | Mac | `scp -r -P 2222 <主機帳號>@nano5.nchc.org.tw:EAI-project/output/<資料夾> output/`（`nas.sbatch` 跑完會印出這行；預設的 `output/nas` 傳到 `output/nas_nano5`） |

## Demo 和結果

- [ ] Demo：Recognize → 新物件 → Learn → 再辨識，顯示時間和記憶體（模型 nas-p12；輸入照提案用 CORe50 以 20 fps 重播，不用相機）
  - [ ] 匯出 nas-p12 給 Pi（`autoformer_cl/export_subnet.py --genome`），附參考輸出
  - [x] 量測工具 `utils/pi_learn.py`：讀匯出的子網路，用 `src.cl.LatentReplay` 跑完整的 Learn mode（隨機資料、buffer 填滿），量 T_learn（凍結段 / 每步）、VmHWM、cgroup `memory.peak`、溫度、throttled，並和 NAS 的估計比較；`--cgroup 1G` 讓每個子網路各自在 systemd-run 的 cgroup 裡跑（Mac 上測過流程）
  - [ ] Pi 上實測 nas-p12（之後 nas-p2、nas-p0、T-l11、rand1-S-l11）：`uv run python -m utils.pi_learn output/subnets/nas-p12_l10_128.pth --cgroup 1G`；結果 `output/pi_learn/`，估計是 43.0 s / 776 MiB
  - [ ] Pi 上用 `src.cl --subnet` 跑通 nas-p12 的 latent replay（CORe50 真資料，含資料讀取）
  - [ ] 起始狀態離線準備：先學好的物件的 Plastic 權重 + buffer，打包帶到 Pi（台上不跑初始訓練）
  - [ ] demo 程式和畫面：預測、T_learn 計時、cgroup `memory.peak`、溫度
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

