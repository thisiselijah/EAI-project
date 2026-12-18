# 實驗報告：樹莓派 4 上的記憶體與 remat 量測

日期：2026-12-03　分支：`feature/training-on-pi`

所有數字都在樹莓派上實測，以樹莓派為準。這份記錄樹莓派環境建置、Rockmate 在 CPU 上的問題、記憶體量測方法的修正，以及 Learn mode 在 1 GB 預算下的記憶體和 remat 效果。

## 環境

| 項目 | 設定 |
|---|---|
| 硬體 | 樹莓派 4（Cortex-A72，ARMv8.0），8 GB（`free` 顯示 7.6 GiB），4 核 |
| 系統 | Raspberry Pi OS 64 位元（aarch64） |
| Python / PyTorch | 3.11.18 / torch 2.7.1+cpu，4 threads |
| remat | Rockmate / rkgb（`patches/rockmate-cpu.patch`），pulp 2.7.0 + 系統 CBC 2.10.12（`coinor-cbc`） |
| 記憶體量測 | `utils.perf.peak_memory()`：背景執行緒取樣 glibc `mallinfo2()`（malloc 配置中的 bytes）；整個 process 的峰值看 `/proc/self/status` 的 `VmHWM` |

## 1. PyTorch 版本：所有平台固定 2.7.1

- torch 2.15.0+cu132（lock 檔原本給 Python 3.11 的版本）在樹莓派上連 512×512 的矩陣乘法都會 `Illegal instruction`。
- torch 2.7.1 正常。
- 改成所有平台都固定 `torch==2.7.1`（`613ada5`），讓其他機器上的結果能直接套到樹莓派上。

## 2. Rockmate 的 ILP 求解器：改用系統 CBC

- pulp 2.7.0 內建的 CBC 只有 x86-64 版，PureRockmate 在樹莓派上會 `Exec format error`。
- patch 讓 Rockmate 改用系統的 CBC（`COIN_CMD`），找不到就報錯並提示 `sudo apt install coinor-cbc`（`613ada5`）。
- ILP 有時間上限：87 次求解中有 6 次撞到 60 秒的上限。這時結果會跟 CBC 版本有關，所以各機器要用同一版 CBC。

## 3. Rockmate CPU 測試（`rockmate/test/test_cpu.py`）

| 測試 | torch 2.15.0 | 2.7.1，內建 CBC | 2.7.1，系統 CBC | 加上 detach 修正（§4.1） |
|---|---|---|---|---|
| `test_memory_tracker_cpu` | Illegal instruction | ✅ | ✅ | ✅ |
| 梯度一致 `PureRotor-0.5` | — | ✅ 41.7 s | ✅ 41.5 s | ✅ 41.3 s |
| 梯度一致 `PureRockmate-1.0` | — | ❌ CBC | ✅ 264.8 s | ✅ 297.8 s |
| 梯度一致 `PureRockmate-0.5` | — | ❌ CBC | ✅ 268.4 s | ✅ 260.2 s |
| `test_peak_memory_below_budget` | — | ❌ CBC | ❌ 201.3 MiB | ❌ 201.8 MiB |

再加上 `del_base` 修正（§4.2）後，5 項全部通過（共 868.5 s）。

峰值測試的預算是 PyTorch 峰值的 50%（220.4 × 0.5 = 110.2 MiB）。這只是壓力測試，跟樹莓派的 1 GB 沒有關係。它用 profiler 量單一步的增量，這個量法不可靠（見 §5）。

## 4. Rockmate 在 CPU 上的記憶體

測試模型：`test_cpu.py` 的 4 個 block（dim 192），batch 64，預算 110.2 MiB。

### 4.1 步與步之間留住 activation（已修正）

| 步與步之間常駐（mallinfo2） | batch 32 | batch 64 |
|---|---|---|
| PyTorch | +0.5 MiB | +0.5 MiB |
| Rotor（修正前） | +62.6 MiB | +117.4 MiB |
| Rotor（修正後） | — | +7.6 MiB（梯度） |

- 常駐量跟 batch 成正比，所以是 activation。`gc.collect()` 也釋放不了，所以不是循環引用。
- 原因：Rockmate 用 `.data = torch.empty(0)` 釋放 activation，但 `storage.ld` 裡有 88 個張量資料已經清空、`grad_fn` 還在，圖裡的 saved tensors 仍持有資料。
- 修正：backward 全部結束後，把 `storage.ld` 裡帶 `grad_fn` 的張量 detach（`8ab7be0`）。梯度測試照樣通過。

### 4.2 單步峰值沒降下來（已修正）

| | 修正前 | 修正後 |
|---|---|---|
| PyTorch | 229.9 MiB | 229.9 MiB |
| Rotor | 208.5 MiB | **114.0 MiB** |
| PureRockmate | 211.5 MiB | **114.0 MiB** |
| Rockmate 模擬 | 103.8 MiB | 103.8 MiB |

單步絕對峰值，用 mallinfo2 量，包含步與步之間常駐的梯度 7.6 MiB。修正後 activation 峰值是 106.4 MiB，跟模擬值差 2.5%，在 110.2 MiB 的預算內，記憶體比 PyTorch 少一半。

**怎麼找到的**（`diag_rk.py`，逐個 op 比對 schedule 模擬的記憶體和 mallinfo2 實測）
- 前 9 個 op 完全一致。第 9 個 op `Delete(__2_linear data)` 開始，模擬值下降，實測值不變。之後每次刪除 linear 的輸出都一樣。
- 每個 block 有 4 個 linear 輸出（qkv 9.14、proj 3.05、fc1 12.19、fc2 3.05 MiB），共 27.4 MiB。4 個 block 是 109.7 MiB，正好等於實測和模擬的差距。

**原因：Rockmate 的 `del_base` 刪錯對象**
- torch 2.7.1 在 CPU 上，3D 輸入的 `aten.linear` 輸出是 2D addmm 結果的 **view**。對 view 做 `.data = empty` 不會釋放 base（實驗：3D 輸入釋放 0 MiB，2D 輸入釋放 9.14 MiB）。
- Rockmate 對每個輸出存兩個名字：
  - `_x`：op 產生的張量，有 grad_fn，`_base` 指向 2D 結果；
  - `x`：detach 後的別名，`_base` 是 None。
- rkgb 有正確偵測到 `has_attribute__base = True`，也排了 `del_base`，但 `del_base` 作用在 `x` 上。`x._base` 是 None，所以直接 return，2D 結果一直沒被釋放。
- 修正：`del_base` 先看 `x`，沒有 base 就改看 `_x`。改在 `rockmate/src/rockmate/compiler.py` 的 `Fct_del.del_base`，已更新到 `patches/rockmate-cpu.patch`。
- GPU 上 linear 的輸出通常不是 view，所以原版 Rockmate 沒碰到這個問題。

**pack hook 的檢查**

另外檢查了 forward 時 autograd 存的張量：
- Rockmate 接手管理的有 134.3 MiB。
- 沒接手的有兩類：
  - matmul 內部的複本 24.5 MiB；
  - softmax 輸出、layer_norm 輸入等別名 15.4 MiB。

這些都不是峰值差距的主因：修正後模擬和實測已經一致。

**修正前的推測（保留作記錄）**

下面是修正前做的小實驗：在計算圖還在的時候，對張量做 `.data = torch.empty(0)`，看記憶體有沒有釋放（torch 2.7.1）。

| op | autograd 存的是 | 清空輸入的 `.data` | 清空輸出的 `.data` |
|---|---|---|---|
| sin、gelu | 輸入 | ✅ 釋放 | ✅ 釋放 |
| exp、softmax | **輸出** | ✅ | ❌ 不釋放 |
| matmul，輸入是 view | **view** | ❌ 不釋放 | — |

當時推測原因是 softmax 的輸出和 q/k/v 的 view 被 autograd 留住，以及 rkgb 用 profiler 量的 op 記憶體不準。逐 op 比對後發現都不是主因：
- Rockmate 用 `saved_tensors_hooks` 接手了 autograd 存的大部分張量；
- profiler 量的 op 記憶體也夠準，修正後模擬和實測只差 2.5%。

## 5. 記憶體量測方法：profiler 改成 mallinfo2

- `test_cpu.py` 和舊版 `perf.peak_memory()` 都用 PyTorch profiler（rkgb 的 `MemoryTrackerCPU`）量**單一步**：
  - 會漏記開始量之前就配置的 block 的釋放。
  - 也看不到步與步之間常駐的記憶體。
  - 所以 Rockmate 的單步峰值被高估，常駐的 110 MiB 則完全沒被看到。
- 從頭**連續 profile 整段訓練**時，結果跟 mallinfo2 一致：常駐 117.1 vs 117.4 MiB，峰值 206.2 vs 208.5 MiB。base paper 也是用 profiler 量整段訓練的 M_max（§2、式 1），所以 profiler 本身大致可信，問題在用法。
- profiler 開著時呼叫 `gc.collect()`，數字會不一致。
- `perf.py` 改用 mallinfo2 取樣，`measure_step()` 也加上 `held_bytes`，記錄步與步之間的常駐記憶體（`05fb5c5`）。只支援 Linux。
- TODO 裡 Mac 上「Rockmate 實測 104 MiB」那個結果是用舊方法量的，應該重新檢驗。

## 6. Learn mode 的記憶體（不做 remat）

**設定**
- 模型：AutoFormer-S 子網路照 Learn mode 切開，以獨立的 ViT 組成，用 `utils.perf.Block`，已驗證和 AutoFormer 逐值一致。
  - Frozen：patch embedding 加第 1 到 ℓ 層，no_grad。
  - Plastic：第 ℓ+1 到 13 層，加 norm、global pooling 和 50 類 head，用 SGD momentum 訓練。
- 資料：batch 128，影像 128×128（65 個 token）。
- replay buffer：1500 筆 FP32 latent（142.8 MiB），實際配置出來。
- 每步預算：`step_budget(1 GiB)`，扣掉 runtime、可訓練參數 + 梯度 + momentum、凍結段權重、buffer。
- 量測腳本是暫時的 `measure_learn.py`，沒有放進 repo。

| ℓ | 可訓練參數 | 訓練步峰值 | 每步預算 | 結果 | 整個 process 最高 RSS | 每步時間 |
|---|---|---|---|---|---|---|
| 11 | 3.54M | 496.7 MiB | 555.4 MiB | 照公式放得下 | 1163.8 MiB | 8.7 s |
| 9 | 7.30M | 964.8 MiB | 528.6 MiB | 超過 436 MiB | 1731.7 MiB | 18.9 s |
| 6 | 12.54M | 1618.1 MiB | 488.6 MiB | 超過 1130 MiB | 2483.3 MiB | 34.4 s |

- **runtime**（Python + torch，還沒建模型時的 RSS）約 **211–245 MiB**，每次執行會浮動，記憶體公式要留餘裕。
- 凍結段前向（batch 128）的峰值約 139 MiB，三種 ℓ 都差不多。
- **公式會低估實際用量。** ℓ = 11 照公式總共約 990 MiB，但實際最高 RSS 是 1164 MiB，多出約 170 MiB。這是 glibc malloc 釋放後沒還給系統的部分、各執行緒的 arena 等。在 1 GB 的 cgroup 下，ℓ = 11 很可能被 OOM，記憶體公式要校正這個常數項。
- **時間只能當上限看。** 這輪量測時還沒有風扇，溫度從 46.7°C 升到 80.8°C，`throttled=0xe0000` 表示發生過降頻和軟性溫度限制。裝了風扇之後要重量（§7）。

## 7. 裝上風扇後的 remat 時間

日期：2026-12-12。§6 的時間是沒有風扇時量的，只能當上限看；從這一節開始的時間是正式數據。

**風扇效果**
- 四核滿載跑 5 分鐘（1024×1024 矩陣乘法）：溫度穩定在 56–58°C，時脈一直是 1800 MHz，`throttled=0x0`，沒有降頻。沒風扇時是 79–81°C，而且有降頻。
- 實際效能約 29.3 GFLOP/s（FP32 矩陣乘法），可以當「有效 GFLOPS」的參考值。

**Rockmate 的時間倍率**

`python -m utils.remat --budget-ratio 0.5`：4 個 DeiT-S 結構的 block（dim 384，6 heads），batch 128，65 tokens，預算是原本峰值的 50%（445.7 MiB）。全程沒有降頻。

| 做法 | 峰值 | 模擬峰值 | 每步時間 | 時間倍率 | 建構加求解（約） |
|---|---|---|---|---|---|
| 不做 remat | 891.3 MiB | — | 16.6 s | 1.00 | — |
| PureRotor | 443.5 MiB | 441.4 MiB | 19.6 s | 1.18 | 4.8 分鐘 |
| PureRockmate | 443.9 MiB | 441.9 MiB | 19.2 s | 1.16 | 8.4 分鐘 |

- **模擬和實測一致。** 換成 batch 128、dim 384 的大模型，實測峰值跟模擬值只差約 0.5%，`del_base` 修正（§4.2）在大模型上也有效。
- 求解時間是從總耗時扣掉前後量測時間估出來的；每次量測的基準時間浮動約 1%。

**時間花在哪裡**（逐個 op 計時，同一個模型，PureRotor）

| PureRotor 的 op（每步） | 個數 | 實測 | rkgb 預估 |
|---|---|---|---|
| 前向 | 59 | 5.26 s | 5.02 s |
| 反向 | 59 | 11.38 s | 11.15 s |
| 刪除張量 | 168 | 0.15 s | 0 |
| 預算 50% 時重算的前向 | 36 | 3.02 s | 2.96 s |

- **Rockmate 本身的開銷只有約 2%。** 預算夠大、不重算時，每步 16.82 s，PyTorch 是 16.46 s。
- **rkgb 預估的 op 時間很準**，整體差 2–5%，單一 op 也對得上（例如 `BWD linear` 預估 674 ms、實測 677 ms）。
- **多出的 18% 就是重算。** 預算 50% 時重算了 59 個前向 op 中的 36 個，花 3.02 s。Rockmate 在 CPU 上的行為符合它的模型。
- **page fault：** glibc 預設會把大張量用 mmap 配置、用完歸還，每一步都要重新清零分頁，約佔每步 3–6%，峰值越大越多。rkgb 的時間模型和 block 查找表都沒有算這一項，驗收成本模型的時間誤差時要留意。

## 8. Learn mode 加 Rockmate 壓進 1 GB

日期：2026-12-12。`uv run --extra remat python -m utils.learn_rockmate`：AutoFormer-S（隨機權重、隨機資料），Learn mode 照 NAS 的設定（batch 64、replay buffer 1500 筆 FP16、新舊 latent 不合併、SGD momentum）。每個 ℓ 分兩個 process：build 建排程並驗證，run 在新的 process 裡從快取載入排程、照 Learn mode 配置後訓練幾步，讀 VmHWM（整個 process 的峰值 RSS）。

**每步預算**：`src/measured_cost.step_budget`，用 `utils/memory.py` 的記憶體公式把 1 GiB 扣掉訓練步以外的常駐記憶體（runtime、權重、梯度和 momentum、buffer、Learn mode 資料、glibc fragmentation），再扣掉 Rockmate 自己的常駐記憶體（reserve）。

**遇到的問題**
- rkgb 追蹤不了 `vit_subnet.py` 的 `RelPos2D`：相對位置索引放在 Python dict 裡，被當成來路不明的常數。改成非 persistent 的 buffer，輸出和權重檔都不變。
- 計算圖太深，pickle 超過遞迴上限：改在 stack 512 MiB 的執行緒裡存讀快取。
- **第一次量：訓練步峰值壓進了預算（ℓ = 9：344 ≤ 345 MiB；ℓ = 6：304 ≤ 309 MiB），但整個 process 的 VmHWM 是 1103 / 1252 MiB。** 逐階段量 RSS，超出的是載入 Rockmate 增加的 127 / 183 MiB，記憶體公式沒算到：
  - 快取的計算圖帶著整個可訓練段（`original_mod`，28 / 49 MiB）和建圖用的輸入（6 MiB），載入後多一份權重。改成存快取時拿掉，載入時指回現有的模型。
  - 其餘是計算圖和排程的 Python 物件（約 14 萬 / 17.5 萬個），執行時要用，而且節點互相共用，丟不掉。改成算進 reserve。

**結果**（reserve 要排程建好、載入後才量得到，所以迭代到和量到的差 ≤ 8 MiB）

| | ℓ = 9 | ℓ = 6 |
|---|---|---|
| PyTorch 原生的訓練步峰值 | 489 MiB | 819 MiB |
| 只修快取（reserve 0）：VmHWM | 1025 MiB | 1100 MiB |
| Rockmate 常駐（reserve） | 62 MiB | 76–90 MiB（三輪浮動約 ±10） |
| 每步預算 | 290 MiB | 229 MiB（原生峰值的 28%） |
| Rockmate 實測峰值（模擬） | 289 MiB（287） | 222 MiB（220） |
| **整個 process 的 VmHWM** | **979 MiB** | **988 MiB** |
| 排程檢查、梯度、逐 op 比對 | 全過（逐 op 最多差 7.5 MiB） | 全過 |

- **AutoFormer-S 的 ℓ = 9、6 用 Rockmate 都壓進了 1 GiB**，餘裕 45 / 36 MiB。

**cgroup 1 GiB 實測**（換好電源、重開機後；5 分鐘四核滿載沒有電壓不足，`throttled=0x0`，31.5 GFLOP/s）

`systemd-run --user --scope -p MemoryMax=1G -p MemorySwapMax=0 .venv/bin/python -m utils.learn_rockmate --phase run ...`：使用者層級的 systemd 已經可以管 memory controller，不用 sudo。直接用 `.venv/bin/python`，uv 本身不算進 cgroup。

| | ℓ = 9（reserve 62 MiB） | ℓ = 6（reserve 90 MiB） |
|---|---|---|
| 結果 | 跑完，`memory.events` 的 max / oom / oom_kill 都是 0 | 同左 |
| **cgroup 的峰值（`memory.peak`）** | **962 MiB** | **896 MiB** |
| VmHWM | 993 MiB | 992 MiB |
| 每步時間 | 10.9 s | 20.6 s |
| 凍結段 | 101 ms／張 | 64 ms／張 |

- **在 cgroup 1 GiB、不准用 swap 的限制下跑得動**，從來沒碰到上限。
- cgroup 的峰值比 VmHWM 低：VmHWM 也算 torch 等共用函式庫的頁面，但它們先被別的 process 載入過，不算在這個 cgroup。剛開機第一次執行時會算進來，不過這些頁面可以回收，不會造成 OOM。
- VmHWM 比前一輪多約 14 MiB（979 → 993），是訓練步之間的浮動；以 VmHWM 算餘裕約 31 MiB。
- **時間（這次沒有降頻）：** 照 Learn mode 的 12 步加凍結段 60 張，學一個新物件 ℓ = 9 約 12 × 10.9 + 60 × 0.10 ≈ 137 s，ℓ = 6 約 12 × 20.6 + 60 × 0.064 ≈ 251 s，都超過 NAS 目前的 60 s 上限。沒有降頻下的時間倍率見 §11.1。
- **（迭代那幾輪的）時間不可信。** 量測期間樹莓派一直報電壓不足（`Undervoltage detected!`，官方電源），`throttled` 從開機起就是 `0x50000`，看不出每一輪有沒有降頻。目前的倍率：ℓ = 9 ×1.19–1.22，ℓ = 6 ×1.31–1.46（另一次 ×2.26 和電壓不足重疊）。後來換好電源，在 cgroup 實測時重量了 Learn mode 的時間（見下方）。
- 成本模型要加上這一項：Rockmate 的常駐記憶體（約 60–90 MiB，大致隨排程的 op 數增加）。

## 9. 成本模型：為什麼用查表、怎麼確保嚴謹

**和 base paper 的差異**
- 論文沒有查表。Algorithm 1 對每個候選都直接量：先用任意資料訓練（Train the subnet with arbitrary data），再記錄記憶體和訓練時間（Record memory usage / training time）。
- 論文的 remat 求解器是 Rockmate（§3：We employ Rockmate as our rematerialization solver），沒有用 `torch.utils.checkpoint`。
- 論文的量測都在目標硬體上：目標是 GPU 就在 RTX 3090 Ti 上量（§4.2），要模擬只有 CPU 的裝置就在 Xeon 上量（§4.4），樹莓派只用來微調選出的子網路（§4.5）。

**為什麼我們改用查表**
- 樹莓派太慢：每個候選直接量要 1–3 分鐘；需要 remat 的話，還要再加 Rockmate 求解的 5–8 分鐘。1000 個候選要好幾天，而且只有一台樹莓派。
- 時間不能改在 GPU 上量。GPU 和樹莓派的 CPU 特性差太多，候選之間的快慢排名都可能不同。remat 的時間倍率也不能搬，因為 Rockmate 依 op 時間排程，GPU 上選出的重算方案會不一樣。
- 記憶體可以在別的機器上算或量：用解析式，或在 Colab 的 CPU（x86 Linux，同樣的 torch 和 glibc）上量。但樹莓派特有的 runtime、malloc 額外用量要另外校正。

| 項目 | 在哪裡做 | 做法 |
|---|---|---|
| 記憶體 M | 主機（解析式），或 Colab CPU 實測 | 用約 10 個子網路在樹莓派上驗證，校正常數項 |
| 時間 T_train | 樹莓派 | block 時間查找表（或預測模型），數據都來自樹莓派實測 |
| remat 時間 | 樹莓派 | Rockmate 在樹莓派上量 op 時間並排程（op 時間預估誤差 2–5%，§7） |
| 準確率 Acc | Colab GPU | 代理準確率 |

**其他論文的做法**

以下是憑記憶整理的，寫進論文前要查證原文和數字：

| 論文 | 做法 | 跟我們的關係 |
|---|---|---|
| FBNet（Wu et al., CVPR 2019） | 在手機上量每種 block 的延遲做成查找表，候選延遲用加總估計 | 跟我們的 block 查找表幾乎一樣 |
| ProxylessNAS（Cai et al., ICLR 2019） | 每種 op 的延遲查找表，放進搜尋的損失函數 | 同類做法 |
| Once-for-All（Cai et al., ICLR 2020） | 延遲查找表加準確率預測模型 | 同樣是先訓練 supernet、再搜子網路 |
| HAT（Wang et al., ACL 2020） | Transformer 的 NAS，實測一批樣本後訓練延遲預測模型；目標硬體之一是 Raspberry Pi（Cortex-A72） | 最接近：Transformer、同一顆 CPU |
| HW-NAS-Bench（Li et al., ICLR 2021） | 在多種邊緣裝置（含 Raspberry Pi 4）上實測整個搜尋空間的延遲 | 可參考它的驗證方式 |
| nn-Meter（Zhang et al., MobiSys 2021） | 批評逐 op 查表加總會忽略 op 之間的交互作用（kernel 融合、快取），改成以 kernel 為單位預測 | 查表法的主要批評 |

**我們的查表和這些論文的差別**
- 我們估的是**訓練時間**（前向加反向），不是推論延遲。用查表估訓練時間的例子少很多，要另外驗證。
- 我們以 **block 為單位**查表，不是以 op 為單位。block 內部的交互作用已經包含在量到的時間裡，比逐 op 查表準；但 block 之間的效應（例如配置記憶體造成的 page fault，§7）還是看不到。

**怎麼做才算嚴謹**
1. **報告預測誤差：** 用沒拿來建表的子網路（例如 20 個）在樹莓派上實測，報告平均和最大誤差，目標 ≤ 15%。
2. **報告排名相關性：** NAS 需要的是排序正確，所以也要報告預測和實測的 Kendall τ。
3. **最終候選一定實測：** Pareto 前緣上的候選都在樹莓派上直接量，報告用實測值。
4. **說明跟論文的差異：** 論文每個候選都直接量，我們因為樹莓派太慢改用查表，並附上第 1、2 點的驗證結果。
5. **block 之間的效應：** 如果驗收時誤差主要來自 page fault（§7），查表要加上峰值記憶體的修正項，或改用預測模型（像 HAT）。

## 10. batch 64 的 block 時間查找表

日期：2026-12-12。換好電源後，在 cgroup `MemoryMax=1G`、不准用 swap 下量：

```
systemd-run --user --scope -p MemoryMax=1G -p MemorySwapMax=0 .venv/bin/python -m utils.perf --batch 64 --fwd-batch 60
```

- 可訓練段 batch 64，凍結段前向 batch 60（Learn mode 一次算 60 張新影像的 latent）。每種 block 暖身 3 次、計時 10 次取中位數。
- 搜尋空間的 57 種 block，加上官方 AutoFormer-T 用到的 tiny mlp 3.0（6 種，搜尋空間沒有），以及每種 embed 的 patch embedding 和分類頭，共 81 列。量之前先用 `--verify` 確認獨立 block 和 AutoFormer 的 block 輸出一致（誤差 0）。
- 81 列全部 `throttled=0x0`、時脈 1800 MHz、41–63°C，期間沒有電壓不足。
- 數據：`output/block_lut/caatlab_20261212-172306.csv`，環境紀錄在同名的 `.json`（補量 mlp 3.0 那次另存 `.resume-*.json`）。

**每種 block 的時間（中位數）**

| supernet | 訓練一步（前向 + 反向） | 凍結段前向（batch 60） | SGD | activation 峰值 |
|---|---|---|---|---|
| tiny | 0.91 s | 0.27 s | 7 ms | 78 MiB |
| small | 2.03 s | 0.60 s | 18 ms | 130 MiB |
| base | 4.16 s | 1.32 s | 37 ms | 198 MiB |

**和直接量的對照（AutoFormer-S，不做 remat）**：把官方子網路每個 block 的時間加起來，和 §8 的 Learn mode 實測比。

| | 查找表加總 | 實測 | 差 |
|---|---|---|---|
| ℓ = 9 每步 | 9.17 s | 8.87 s | +3% |
| ℓ = 6 每步 | 15.55 s | 15.25 s | +2% |
| ℓ = 9 凍結段 | 92 ms／張 | 99 ms／張 | −7% |
| ℓ = 6 凍結段 | 61 ms／張 | 64 ms／張 | −5% |

都在驗收標準 15% 以內；正式驗收還要在沒用來校正的子網路（約 20 個）上做（TODO）。

**官方子網路學一個新物件的時間**（不做 remat；12 步加 60 張凍結段。做 Rockmate 還要乘上時間倍率：S ℓ = 9 ×1.23、ℓ = 6 ×1.31，§11.1）

| | ℓ = 11 | ℓ = 9 | ℓ = 6 |
|---|---|---|---|
| AutoFormer-T | 20 s | 38 s | 64 s |
| AutoFormer-S | 60 s | 116 s | 190 s |
| AutoFormer-B | 165 s | 262 s | 408 s |

- 在 NAS 目前的 60 s 上限內的，只有 T 的 ℓ = 11、9，和剛好壓線的 S ℓ = 11。上限不改的話，NAS 幾乎只能選 T，或只訓練最後 1–2 層的 S。
- AutoFormer-T 的 mlp 3.0 補量前用 3.5、4.0 線性外插，和實測差不到 1%。

## 11. Rockmate 時間倍率和記憶體公式校正（樹莓派）

日期：2026-12-12，換好電源後；量測期間全程 `throttled=0x0`、沒有電壓不足、37–55°C。

### 11.1 Rockmate 時間倍率

`utils.learn_rockmate --phase build`：同一個 process 裡先量 PyTorch 原生，再量 Rockmate（載入 §8 收斂的排程），每步預算照 §8（reserve 62 / 90 MiB）。結果在 `output/learn_rockmate/ratio_l{9,6}.json`。

| AutoFormer-S | PyTorch 原生 | Rockmate | 倍率 | 每步預算 / 原生峰值 | 重算的 op |
|---|---|---|---|---|---|
| ℓ = 9 | 8.87 s，489 MiB | 10.90 s，289 MiB（模擬 287） | ×1.23 | 290 MiB（59%） | 49 / 577 |
| ℓ = 6 | 15.25 s，819 MiB | 20.05 s，222 MiB（模擬 220） | ×1.31 | 229 MiB（28%） | 147 / 1121 |

- 排程檢查、梯度和 PyTorch 一致都通過。
- 預算壓得越低，倍率越高：峰值壓到原生的 59% 慢 23%，壓到 28% 慢 31%。§7 在 DeiT-S 4 個 block、預算 50% 時是 ×1.16–1.18。
- 之前 ℓ = 6 量到 ×1.44–1.46、×2.26，是電壓不足造成的。

### 11.2 記憶體公式在樹莓派上校正

`uv run python -m utils.memory --calibrate`，再 `--fit-pi`：官方 T / S / B（ℓ = 6、9、11）和 6 個隨機子網路，每個都量「不做 checkpoint」和「可訓練段一半做 checkpoint」（製造不同大小的訓練步峰值），每次都在獨立的 process 裡讀 VmHWM，不限制記憶體。共 28 個點，結果在 `output/memory/pi_rss.json`，耗時 22 分鐘。

`utils/memory.py` 的 `MemoryModel` 預設值改成新擬合的係數：

| | runtime | fragmentation | 平均絕對誤差 | 最大低估 | 最大高估 |
|---|---|---|---|---|---|
| 舊（batch 128 時代的 5 個點） | 245 MiB | 130.3 MiB + 0.123 × 峰值 | 4.9% | −10.2% | +11.6% |
| **新（28 個點）** | **211 MiB** | **108.7 MiB + 0.357 × 峰值** | **2.9%** | **−7.9%** | **+5.8%** |

- 舊係數在大的子網路（B、S ℓ = 6）低估 7–10%，新係數在這些點都在 ±3% 以內。
- 剩下的誤差主要是子網路之間的差異，不是系統性的偏差：實測 800–1100 MiB（最接近 1 GiB 的範圍）的 8 個點，誤差 −7.9% 到 +5.8%。最大的低估是 tiny ℓ = 6（實測 840 / 1051 MiB，公式少 66 / 68 MiB）。所以用公式判斷能不能塞進 1 GiB 時要留餘裕：公式值 ≤ 約 940 MiB（1 GiB 的 92%）才算安全，最終候選再用 cgroup 實測確認。
- 訓練步峰值公式（Mac 上擬合的係數）和樹莓派實測只差 +2.7% / +1.2%（AutoFormer-S ℓ = 9 / 6，batch 64）。
- 用新係數預測 §8 的 Rockmate 實測：ℓ = 9 預測 1035、實測 993 MiB；ℓ = 6 預測 1012、實測 992 MiB，都偏保守 2–4%。新係數下的每步預算：ℓ = 9 從 290 變成 281 MiB，ℓ = 6 從 229 變成 231 MiB。
- `src.nas --selftest` 用新係數仍然全過。

## 12. 結論與後續

- **策略改成移植 Rockmate，對齊 base paper。** 作者在樹莓派上用的是自己改寫的 CPU 版 Rockmate，程式已遺失。`torch.utils.checkpoint` 只在 Rockmate 修不好時當備案。
- **Rockmate 在 CPU 上的記憶體問題已修正（§4.2）。** 主因是 `del_base` 刪錯對象，linear 輸出的 base 一直沒被釋放。修正後測試模型的峰值從 208.5 降到 114.0 MiB，跟模擬值差 2.5%，`test_cpu.py` 5 項全過；在 DeiT-S 大小的模型上也跟模擬值一致（§7）。
- **Rockmate 在 CPU 上的時間（§7）：** 預算 50% 時時間倍率 1.16–1.18。Rockmate 本身的開銷只有約 2%，op 時間預估誤差 2–5%，多出的時間就是重算。
- **Learn mode 加 Rockmate 壓進了 1 GiB（§8）：** AutoFormer-S ℓ = 9、6 在 cgroup `MemoryMax=1G`、不准用 swap 下跑得動，cgroup 峰值 962 / 896 MiB。每步預算要扣掉 Rockmate 自己的常駐記憶體（約 60–90 MiB）。
- **時間：** 學一個新物件 ℓ = 9 約 137 s、ℓ = 6 約 251 s，超過 NAS 目前的 60 s 上限，要和組員討論上限或 Learn mode 的設定。
- **block 時間查找表（§10）：** batch 64、81 列都沒有降頻。加總估計 AutoFormer-S 的每步時間只差 +3%，凍結段 −5 至 −7%。照查找表，三個官方子網路只有 T 的 ℓ = 11、9 和 S ℓ = 11 在 60 s 內。
- **Rockmate 時間倍率（§11.1）：** AutoFormer-S ℓ = 9 ×1.23（預算 = 原生峰值 59%）、ℓ = 6 ×1.31（28%）。
- **記憶體公式在樹莓派上校正（§11.2）：** 28 個點，整個 process 峰值 RSS 的平均誤差從 4.9% 降到 2.9%，最大低估 7.9%；判斷能不能塞進 1 GiB 要留約 8% 餘裕。
- **交給 NAS 的組員：** 查找表、記憶體公式、Rockmate 的常駐記憶體和時間倍率，見上面 §10、§11 和 `HANDOUT.md` §5。
- 樹莓派已經裝上風扇，從 §7 開始的時間是正式數據；§6 的時間要重量。
- 待辦清單見 `HANDOUT.md` §10。
