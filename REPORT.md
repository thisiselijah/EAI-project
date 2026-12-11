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

## 6. 測試模型：checkpoint 和 Rockmate 比較

block 層級的 `torch.utils.checkpoint`（`utils.remat.set_checkpoint`），batch 64，單步峰值以這一步開始前的記憶體為基準：

| 做法 | 單步峰值 | 步與步之間常駐 | 每步時間 |
|---|---|---|---|
| 不做 remat | 222.6 MiB | 7.3 MiB | 2690 ms |
| checkpoint 1/4 | 173.7 MiB | — | — |
| checkpoint 2/4 | 124.8 MiB | — | — |
| checkpoint 3/4、4/4 | 76.0 MiB | 20.3 MiB | 3105 ms（1.15 倍） |
| Rotor（`del_base` 修正前） | 200.9 MiB | 7.6 MiB | 3312 ms（1.23 倍） |

這張表是在 `del_base` 修正（§4.2）之前量的。修正後，Rotor 的峰值以常駐記憶體為基準約 106.4 MiB，也能壓在 110.2 MiB 的預算內；時間倍率還沒重新量。

## 7. Learn mode 的記憶體（不做 remat）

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

- **runtime**（Python + torch，還沒建模型時的 RSS）約 **211–213 MiB**，對應 TODO 的樹莓派測試第 4 項。
- 凍結段前向（batch 128）的峰值約 139 MiB，三種 ℓ 都差不多。
- **公式會低估實際用量。** ℓ = 11 照公式總共約 990 MiB，但實際最高 RSS 是 1164 MiB，多出約 170 MiB。這是 glibc malloc 釋放後沒還給系統的部分、各執行緒的 arena 等。在 1 GB 的 cgroup 下，ℓ = 11 很可能被 OOM，記憶體公式要校正這個常數項。
- **時間只能當上限看。** 這輪量測時還沒有風扇，溫度從 46.7°C 升到 80.8°C，`throttled=0xe0000` 表示發生過降頻和軟性溫度限制。裝了風扇之後要重量（§9）。

## 8. Learn mode 加上 checkpoint（量測中斷，只完成部分）

設定同 §7，把可訓練段的前 k 個 block 用 `torch.utils.checkpoint` 包起來。每組開跑前等溫度降到 55°C 以下，但量完時仍到 79–81°C。

| ℓ | checkpoint | 訓練步峰值 | 每步預算 | 結果 | 整個 process 最高 RSS | 每步時間 |
|---|---|---|---|---|---|---|
| 9 | 0 / 4 | 964.8 MiB | 494.3 MiB | 超過 | 1754.3 MiB | 18.0 s |
| 9 | 1 / 4 | 743.0 MiB | 494.3 MiB | 超過 | 1502.5 MiB | 19.7 s（1.09 倍） |

- checkpoint 一個 block 省約 222 MiB，時間多約 9%。
- 這次 runtime 量到 245.5 MiB（§7 是 211–213 MiB），每步預算因此從 528.6 降到 494.3 MiB。runtime 會浮動，公式要留餘裕。
- 還沒量：ℓ = 9 的 k = 2–4，ℓ = 6 的 k = 0–7。

## 9. 裝上風扇後的 remat 時間

日期：2026-12-12。§7、§8 的時間是沒有風扇時量的，只能當上限看；從這一節開始的時間是正式數據。

**風扇效果**
- 四核滿載跑 5 分鐘（1024×1024 矩陣乘法）：溫度 30 秒內升到約 55°C，之後穩定在 56–58°C。
- 時脈一直是 1800 MHz，`throttled=0x0`，沒有降頻。沒風扇時是 79–81°C，而且有降頻。
- 實際效能約 29.3 GFLOP/s（FP32 矩陣乘法），可以當「有效 GFLOPS」的參考值。

**remat 的時間倍率**

`python -m utils.remat --budget-ratio 0.5`：4 個 DeiT-S 結構的 block（dim 384，6 heads），batch 128，65 tokens，預算是原本峰值的 50%（445.7 MiB）。全程 38.9–55.0°C，沒有降頻。

| 做法 | 峰值 | 模擬峰值 | 每步時間 | 時間倍率 | 建構加求解（約） |
|---|---|---|---|---|---|
| 不做 remat | 891.3 MiB | — | 16.6 s | 1.00 | — |
| PureRotor | 443.5 MiB | 441.4 MiB | 19.6 s | 1.18 | 4.8 分鐘 |
| PureRockmate | 443.9 MiB | 441.9 MiB | 19.2 s | 1.16 | 8.4 分鐘 |
| checkpoint 3/4 個 block | 305.3 MiB | — | 19.0 s | 1.16 | 不用 |

- **模擬和實測一致。** 換成 batch 128、dim 384 的大模型，Rockmate 的實測峰值跟模擬值只差約 0.5%，`del_base` 修正（§4.2）在大模型上也有效。
- **Rockmate 沒有比 checkpoint 快。** checkpoint 用更少的記憶體（305 MiB），時間倍率卻差不多（1.16）。照理說 Rockmate 只需要壓到 445.7 MiB，重算應該更少、更快。

**時間花在哪裡**（`diag_overhead.py`，逐個 op 計時，同一個模型）

| 做法 | 每步時間 | 倍率 |
|---|---|---|
| PyTorch | 16.46 s | 1.00 |
| PureRotor，預算 64 GiB（不重算） | 16.82 s | 1.02 |
| PureRotor，預算 50% | 19.38 s | 1.18 |

| PureRotor 的 op（每步） | 個數 | 實測 | rkgb 預估 |
|---|---|---|---|
| 前向 | 59 | 5.26 s | 5.02 s |
| 反向 | 59 | 11.38 s | 11.15 s |
| 刪除張量 | 168 | 0.15 s | 0 |
| 預算 50% 時重算的前向 | 36 | 3.02 s | 2.96 s |

- **Rockmate 本身的開銷只有約 2%。** op 之外的 Python 和 autograd 銜接每步只有 0.02 s。
- **rkgb 預估的 op 時間很準**，整體差 2–5%，單一 op 也對得上（例如 `BWD linear` 預估 674 ms、實測 677 ms）。
- **18% 就是重算本身。** 預算 50% 時重算了 59 個前向 op 中的 36 個，花 3.02 s，等於多出來的時間。Rockmate 的行為符合它的模型。
- **反而是 checkpoint 比預期便宜。** 3/4 個 block 重算約 3/4 的前向，照計算量應多約 3.8 s，實際只多 2.6 s。推測（未驗證）：
  - CPU 上配置記憶體有成本：大張量由 glibc 用 mmap 配置，每一步都要重新觸發 page fault、把新分頁清零，峰值越大成本越高。rkgb 的時間模型沒有算這部分。
  - checkpoint 第一次前向在 `no_grad` 下跑，可能比較快。

  下一步：量每種做法每步的 page fault 次數（`getrusage` 的 `ru_minflt`），以及 `no_grad` 前向的時間。
- 求解時間是從總耗時扣掉前後量測時間估出來的；每次量測的基準時間浮動約 1%（16.4–16.7 s）。
- checkpoint 只能以 block 為單位：2 個 block 超過預算，3 個又低於預算很多。

## 10. 結論與後續

- **策略改成移植 Rockmate，對齊 base paper。** 作者在樹莓派上用的是自己改寫的 CPU 版 Rockmate，程式已遺失。checkpoint 只當比較基準（§8），Rockmate 修不好才當備案。
- **Rockmate 在 CPU 上的記憶體問題已修正（§4.2）。** 主因是 `del_base` 刪錯對象，linear 輸出的 base 一直沒被釋放。修正後測試模型的峰值從 208.5 降到 114.0 MiB，跟模擬值差 2.5%，`test_cpu.py` 5 項全過；在 DeiT-S 大小的模型上也跟模擬值一致（§9）。
- **Rockmate 在 CPU 上的時間（§9）：** 時間倍率 1.16–1.18，沒有比 checkpoint 好。Rockmate 本身的開銷只有約 2%，op 時間預估也準，多出的時間就是重算；反而是 checkpoint 比照計算量預期的便宜，推測和配置記憶體的成本有關。
- **Rockmate 接下來要做的：**
  - 驗證配置記憶體（page fault）和 `no_grad` 前向對時間的影響。如果記憶體成本確實顯著，rkgb 的時間模型要加上這一項。
  - 套到 Learn mode（AutoFormer-S，ℓ = 9、6），看能不能壓進 1 GB 的每步預算。
- 樹莓派已經裝上風扇，從 §9 開始的時間是正式數據；§7、§8 的時間要重量。
- 待辦清單見 `TODO.md`。
