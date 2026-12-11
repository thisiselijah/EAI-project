在 Raspberry Pi 4 上的持續物件學習

**目標**
在 Raspberry Pi 4（64 位元 OS）上，以 1 GB 訓練記憶體預算，對 CORe50 NICv2-391 串流做持續學習：每個新物件約 1 分鐘內學會、不遺忘舊物件。方法是 latent replay；backbone 和切層 $\ell$ 用 base paper（GECCO'25）的 **NAS + remat** 框架搜出來：從 AutoFormer supernet 做演化搜尋，每個候選照 Algorithm 1 評估。

**系統組成**
- **Backbone：NAS 從 AutoFormer supernet 搜出的子網路**
  - supernet：`weights/supernet-{tiny,small,base}.pth`（官方權重，不重新訓練，也不使用 FLORA），用 `Cream/AutoFormer` 的模型程式碼載入。
  - 選定的子網路匯出成獨立的 ViT，才部署到 Pi。不帶著整個 supernet，否則記憶體會把用不到的權重也算進去。
  - 參考點（也放進初始族群）：官方 AutoFormer-T / -S / -B 子網路（`Cream/AutoFormer/experiments/subnet/AutoFormer-*.yaml`；224 輸入下 75.3% / 81.7% / 82.4%，5.8M / 22.9M / 53.7M 參數）。
  - 對照組：DeiT-S、DeiT-B（timm），不參與搜尋。
  - 一律 128×128 輸入，65 tokens（絕對位置編碼從 14×14 內插成 8×8）。
- **切層：** 第 $1..\ell$ 層凍結，只做推論（`no_grad`）；第 $\ell+1..L$ 層加分類頭可訓練，FP32、SGD。$\ell$ 是 NAS 搜尋的變數之一。
  - **決定（2026-12-08）：** NICv2 的第 0 批（初始批次）也只訓練第 $\ell+1..L$ 層，凍結層從頭到尾都是 ImageNet 權重。選這個是因為做得最快：凍結段的輸出固定，latent 可以快取，代理準確率和 Learn mode 用同一套程式。代價是凍結層沒有適應 CORe50 和 128×128，準確率可能較低（用特徵品質檢查確認）。
- **Learn mode（每個新物件一次）：**
  1. 影格以 20 fps 進來，縮到 128×128，時間降採樣只留 20%。
  2. 留下的影格過凍結層，得到 latent。
  3. 新 latent 加上從 buffer 抽的 300 筆舊 latent，一起訓練上層：mini-batch 64、2 epochs；不合併成一個大張量，每個 mini-batch 才從新、舊兩段取。
  4. buffer 用 reservoir sampling 更新，容量 1500 筆，存 FP16（S 約 71 MB），訓練時才轉回 FP32。
  - **決定（2026-12-10，第 12 項）：** 原本是 batch 128、FP32 buffer、合併成大張量；照第 9 項公式 S 放不進 1 GB。改成上面的設定後 S 的三個切點都放得下，完整實驗準確率不變（`REPORT-nas.md` §7）。第 6–9 項的結果和 `REPORT.md` 的 Pi 實測是舊設定。
- **remat：** 用 block 層級的 `torch.utils.checkpoint`，只在超出預算時才開：可訓練段的前 k 個 block 只存輸入、反向時重算，取最小的 k 讓記憶體壓進預算（`SubnetViT.set_checkpoint(k)`、`utils.remat`）。
  - **決定（2026-12-08，2026-12-10 確認）：** NAS 用 checkpoint。Rockmate 在 CPU 上的記憶體問題 12-08 已修好（測試模型峰值 208.5 → 114.0 MiB，和模擬差 2.5%），但還沒在 Learn mode（AutoFormer-S）上驗證、時間倍率也還沒量；NAS 需要可預測的成本，所以先不換。理由見「remat：Rockmate 對 checkpoint」。
  - 和 base paper 的差異：論文用作者自己改寫的 CPU 版 Rockmate（程式已遺失）。NAS 用 checkpoint 這點報告要說明理由。
  - Rockmate 在 Learn mode 驗證完之後，拿最終模型和 checkpoint 比較（記憶體、時間），不放進搜尋流程。
- **省電模式：** 只更新 SLDA 分類頭，不做 backprop。
- **Recognize mode：** 凍結層的前向結果可以和 Learn mode 共用。

**NAS：整合 remat 的演化搜尋（base paper 式 3 + Algorithm 1）**
- **搜尋空間：** tiny、small、base 三個 supernet 合併成一個候選池（embed 192–624，接近 base paper Table 3 的範圍）。
  - genome = (哪個 supernet, embed, depth, 每層的 mlp ratio 和 heads, $\ell$)，$\ell \in \{6, 9, 11\}$。
  - 交配和突變只在同一個 supernet 內做。
- **目標：** $\max \text{Acc} / T_{train}$，限制 $M \le 1$ GB。
  - $M$、$T_{train}$ 都是 Learn mode 的情境：只訓練第 $\ell+1..L$ 層，batch 64（第 12 項）。
- **時間限制（決定 2026-12-08，取代 base paper 的 $T_{limit}$）：** 學一個新物件的時間 $T_{learn}$ ≤ 60 s。
  - $T_{learn}$ = 凍結段前向（300 張 × 20% = 60 張新影格）+ 訓練步數 × $T_{train}$；60 張新 latent + 300 筆舊 latent、mini-batch 64、2 epochs → 12 步（第 12 項之前是 batch 128、6 步）。
  - 原本的 $T_{limit}$（同一個 $\ell$ 下 DeiT-S 加 remat 的每批時間）對較深的候選不公平：候選有 12–16 層，DeiT-S 只有 12 層，例如 $\ell$ = 11 時 DeiT-S 只剩 1 層可訓練。改用專案本身的 1 分鐘需求，對所有候選一致，也不用另外量 DeiT-S。
  - 和論文不同，報告要註明；DeiT-S 加 remat 仍保留為對照組（Remat-only）。
- **每個候選的評估（Algorithm 1）：** 用成本模型估計，不上 Pi。
  1. 估 $M$。
  2. $M$ > 1 GB 就套用 remat，重新估 $M$ 和 $T_{train}$。
  3. $T_{learn}$ > 60 s 就淘汰。
  4. 剩下的量代理準確率。
- **成本模型：** 照 base paper 的分工，在主機上搜尋、在 Pi 上部署。base paper 是在 Xeon 上搜尋、在 Pi 4 上微調（§4.3–4.4）；這裡更進一步，讓成本反映 Pi 4 的實況。
  - 記憶體：由子網路設定解析式計算權重、梯度、optimizer 狀態、activation，再用 Pi 實測的 peak RSS 校正常數項。
  - 時間：在 Pi 4 上量每種 block（embed × mlp ratio × heads）的前向和反向時間，做成查找表，候選的時間用加總估計。
  - remat 的額外時間：在 Pi 上對每個 k（checkpoint 幾個 block）實測時間倍率來校正。
- **代理準確率：** 每個候選都在 CORe50 上完整跑 3 個 seed 不可能，改用短版 CORe50（少數 NICv2 batch、1 個 seed），在 Colab 或主機上跑。
  - 先用約 10 個候選驗證代理和完整結果的排名相關性（Kendall τ）。
- **流程：**
  1. 初始族群 = 官方 AutoFormer-T / -S / -B + 隨機子網路。
  2. 跑 N 代，每代取 top-k 交配、突變。
  3. 得到 Pareto 前緣。
- **最終驗證：** Pareto 前緣上前幾名（約 5 個）匯出成獨立模型，在 Pi 4 上用 cgroup 實測（含 checkpoint），並在 Colab 完整跑 NICv2-391 的 3 個 seed，選出最終設定。
- **對照組（證明 NAS 有用）：** 依 base paper 的定義：
  - Remat-only：DeiT-S 加 remat。
  - Compressed-only：搜尋空間裡最小的子網路。
  - 固定 backbone 列舉：DeiT-S / -B、AutoFormer-T / -S / -B，每個都搭配 $\ell$ = 6, 9, 11。

**量測規範**
- **1 GB 預算要真的限制住，不能只是量：** 用 `systemd-run --scope -p MemoryMax=1G` 包住訓練程序，同時記錄 peak RSS。
  - Raspberry Pi OS 可能預設沒開 memory cgroup：檢查 `/sys/fs/cgroup/cgroup.controllers`，沒有 `memory` 就在 `/boot/firmware/cmdline.txt` 加上 `cgroup_enable=memory cgroup_memory=1`。
- **時間：** 每批 wall-clock 時間，扣掉前 3 步的 warm-up。
- **散熱：** Pi 4 要裝散熱片和風扇，並記錄 `vcgencmd measure_temp` 和 `measure_clock arm`，有降頻的數據要標記出來。
- **評估指標：**
  - 準確度：final acc、avg acc。
  - 遺忘：每類的歷史最佳準確率減去最終準確率，再取平均。
  - 成本：每批時間、Learn mode 一次的總時間、peak RSS、buffer 大小。
  - 推論：inference fps。
  - NAS：成本模型的預測誤差、代理準確率的排名相關性。
  - stretch：能耗，用 USB 功率計量。
- **持續學習 baselines：** naive fine-tune、完整 latent replay、SLDA、FSA + SLDA。

**時程與交付物**

| 週 | 交付物 | 驗收標準 |
|---|---|---|
| W1–2（M1） | Pi 4 環境（64 位元 OS、PyTorch CPU、memory cgroup、remat 實測）；任意子網路匯出成獨立 ViT；成本模型（block 時間查找表、記憶體公式，用約 10 個子網路在 Pi 上校正）；校正有效 GFLOPS；CIFAR-100 per-step 時間比例重現 [2] | checkpoint 在 Pi 上的實測峰值壓在預算內（NAS 用 checkpoint，原本的「Rockmate 和模擬峰值誤差 ≤ 15%」不再是 M1 的驗收條件；Rockmate 在測試模型上已做到 2.5%）；成本模型在沒用來校正的子網路上，記憶體和時間誤差 ≤ 15% |
| W3–4（M2） | 代理準確率流程和排名相關性驗證；跑完演化 NAS、產出 Pareto 前緣；前幾名在 Pi 上實測並在 Colab 跑 3 個 seed；在 Pi 上端到端跑通 latent replay + remat | 選出的設定在 cgroup 1 GB 下跑得動，Learn mode 一次 ≤ 1 分鐘；Acc/T 優於固定 backbone 列舉的最佳者；比 SLDA 的差距 > 2σ |
| W5–6（M3） | Demo（Recognize → 新物件 → Learn → 再辨識，介面顯示時間和記憶體）；NICv2 的準確度和遺忘曲線；NAS 對照組的取捨圖（仿 base paper Fig. 4） | Demo 能現場跑；曲線和 Colab 的結果一致 |
| W7–8（stretch） | $\ell$ 的範圍擴大；INT8 buffer 和凍結層、latent 壓縮、能耗量測 | MVP 完成後才開始 |

**報告**：樹莓派上的記憶體與 remat 量測見 `REPORT.md`（teenSpirit）；NAS 這條線（資料、持續學習、代理、記憶體公式、遇到的問題和結論）見 `REPORT-nas.md`。

**目前策略（2026-12-08 更新）**

已做的決定：
- **第 0 批只訓練第 $\ell+1..L$ 層**：凍結層一律是 ImageNet 權重，latent 可以快取，做得最快（見「切層」）。
- **時間限制改成 $T_{learn}$ ≤ 60 s**，取代 base paper 的 $T_{limit}$（見「NAS」）。
- **NAS 的 remat 用 checkpoint**：NAS 成本模型、remat 倍率、Pi 實測都以 checkpoint 為準；Rockmate 由 teenSpirit 繼續驗證，之後用最終模型比較（見下方「remat：Rockmate 對 checkpoint」）。
  - **2026-12-10 確認：NAS 這邊繼續用 checkpoint。** teenSpirit 的 `REPORT.md`（12-08）已修好 Rockmate 在 CPU 上的記憶體問題（`del_base` 刪錯對象；測試模型峰值 208.5 → 114.0 MiB，和模擬差 2.5%，`test_cpu.py` 5 項全過），他那邊的方向是「移植 Rockmate、對齊 base paper，checkpoint 當比較基準」。兩者不衝突：NAS 的成本模型和第 11 項用 checkpoint；Rockmate 在 Learn mode 上驗證完後，拿最終模型比較。要和 teenSpirit 同步這個分工。
- **分工**：Rockmate CPU 移植由 teenSpirit 負責（分支 `feature/training-on-pi`）；NAS 相關（下表第 2–9 項、M2 / M3 的第 12 項起）由 brain 負責（分支 `feature/nas-search`）。**第 10、11 項（Pi 上的時間量測）交給其他組員（2026-12-09 決定，人選待定）**，第 9 項的 Pi 校正建議一起交接。
- **在哪裡跑**：寫程式和 NAS 搜尋在 Mac；代理準確率和完整 NICv2 準確率在 GPU（Mac MPS 先試，正式用 Nano5，見下方「Nano5」）；時間和記憶體只在 Pi 上量。準確率和硬體無關，不用在 Pi 上量。
- **Mac（M1、8 GB）的限制（2026-12-09）**：T / S 可以跑，B-l6 放不進記憶體、一直換頁（代理 7.5 小時、完整實驗 5.5 小時沒跑完）；跑實驗時電腦會變慢。B 和大量完整實驗（多 seed、lr 掃描）放到 Nano5。

**近期工作順序（M1）**

| 順序 | 工作 | 在哪做 | 狀態 / 前置條件 |
|---|---|---|---|
| 1 | **Rockmate 移植到 CPU**：現況與待辦見下方「Rockmate CPU 移植」 | Mac + Pi | 🔧 teenSpirit 進行中（分支 `feature/training-on-pi`）：記憶體問題 12-08 已修好；剩 Learn mode 驗證和時間量測。NAS 不等它，用 checkpoint |
| 2 | **NAS 骨架**（`utils/nas.py`）：genome、交配和突變、Algorithm 1、fitness = Acc / T、Pareto 前緣；成本模型和代理準確率是可替換的介面 | Mac | ✅ 完成，時間限制已改成 $T_{learn}$ ≤ 60 s；成本模型仍是佔位的 `AnalyticCost`；準確率預設改用第 7 項的 CORe50 代理（`--accuracy fake` 保留假的，只測流程） |
| 3 | **CORe50 下載和資料讀取**（`src/core50.py`）：NICv2 批次清單、讀 PNG、normalize、時間降採樣 | Mac | ✅ 程式完成、批次清單已驗證；影像（5.9 GB）下載中，還沒用實際影像測試 |
| 4 | **特徵品質檢查**：AutoFormer-S 在 128×128 下取 latent，用第 0 批訓練 SLDA 或線性分類器，看測試準確率。確認 224 → 128 的做法可行、「第 0 批不訓練凍結層」的影響 | Mac | ✅ 完成（2026-12-08），結果見下方「特徵品質檢查結果」 |
| 5 | **通用的子網路建構和匯出**（`autoformer_cl/export_subnet.py`）：吃任意 genome（三個 supernet、官方、NAS 輸出），匯出成獨立的 ViT，驗證匯出前後輸出一致；DeiT-S / -B 用同樣的 Frozen / Plastic 切法 | Mac | ✅ 三個 supernet 都驗證過（官方 T / S / B + 每個 3 個隨機 genome，輸出誤差 0、參數量和 `utils.nas` 一致）；NAS top-1 可直接匯出。DeiT 還沒做 |
| 6 | **持續學習核心**：reservoir buffer（1500 筆）、latent replay 訓練迴圈（60 張新 + 300 筆舊、batch 128、2 epochs；第 12 項後改成 batch 64、FP16 buffer、不合併）、SLDA、評估指標（final / avg acc、遺忘） | Mac（MPS） | ✅ 程式完成（`src/cl.py`）；結果見下方「持續學習第一輪結果」。修正 MPS bug 後 S ℓ=6 的 replay 達 85.7%，比 SLDA（78.9%）高約 7 個百分點（1 個 seed） |
| 7 | **代理準確率**：latent 快取（key = supernet、embed、前 $\ell$ 層設定），縮小版 NICv2（第 0 批 + 10–20 批、精簡測試集 2249 張、1 個 seed），取代 `FakeAccuracy` | Mac → GPU | ✅ `src/proxy.py`（`CORe50Proxy`），`utils.nas` 預設使用；設定與初步結果見下方「代理準確率」。Mac 上每個候選 15–143 s；第 8 項確認可用（τ = 0.71） |
| 8 | **驗證代理**：約 10 個候選，比較代理和完整實驗的排名（Kendall τ） | GPU | ✅ T / S 共 8 個候選：Kendall τ = 0.71、Spearman ρ = 0.88、top-3 重疊 2/3，代理可用；第 12 項的新 Learn mode 下 τ = 0.79、ρ = 0.90；**Nano5 上 11 個候選全部重跑（含 B，2026-12-11，job 524916）：τ = 0.75（avg 0.93）、ρ = 0.90、top-3 2/3**，代理仍可用；排錯最多的是 B-l9（代理第 5、完整第 2）。見下方「驗證代理」和 `REPORT-nas.md` §5 |
| 9 | **記憶體公式**：取代 `AnalyticCost` 的記憶體部分，用 Pi 實測校正常數（runtime 約 211–245 MiB，glibc 額外約 170 MiB，`REPORT.md` §7） | Mac + Pi | ✅ Mac 部分完成（`utils/memory.py`，已接進 `AnalyticCost`），結果見下方「記憶體公式」；**剩下在 Pi 上跑 `--calibrate` 多量幾個子網路再擬合一次**（Pi 部分建議和第 10、11 項一起交接） |
| 10 | **block 時間查找表**：`uv run python -m utils.perf`（程式已在 `perf.py`），接進成本模型取代 FLOPs 估計 | **Pi** | 🔁 **交給其他組員**（人選待定）；先裝風扇。交接見下方「第 9–11 項交接」 |
| 11 | **remat 倍率**：在 Pi 上量 checkpoint k 個 block（k = 0…L−ℓ）的時間倍率和峰值，接進成本模型。程式已有：`SubnetViT.set_checkpoint(k)`、`utils.remat` | Pi | 🔁 **交給其他組員**（人選待定）；先裝風扇，不用等第 1 項。交接見下方「第 9–11 項交接」 |

建議順序：第 3 → 4 項先做（結果會影響後面的設計）；同時進行第 5 項（Mac）和裝風扇（Pi）；接著第 6 → 7 → 8 項；第 9–11 項穿插在等待時做。M1 結束時，第 7–11 項要全部換掉佔位版本，NAS 才能正式跑。

**第 9–11 項交接（Pi 上的量測，2026-12-09）**
- 為什麼要做：NAS 的時間 T 目前是佔位的解析式（常數取自 `REPORT.md`）。T 決定 fitness = Acc / T 的分母，以及「學一個新物件 ≤ 60 s」會淘汰哪些候選；不換成 Pi 實測，NAS 選出來的網路可能不對。
- 前置：Pi 先裝散熱片和風扇（目前會到 79–81°C 並降頻，時間數據不準）；記錄 `vcgencmd measure_temp`、`measure_clock arm`，有降頻要標記。
- 要量的設定：**Learn mode 已定為 batch 64、buffer FP16、不合併（第 12 項，2026-12-10）**；第 10 項的訓練步要量 batch 64，第 9 項 `--calibrate` 預設就是新設定（`REPORT.md` 的舊數字是 batch 128）。
- 第 9 項（Pi 部分）：`uv run python -m utils.memory --calibrate`，再 `--fit-pi`，檢查沒用來校正的子網路誤差 ≤ 15%。
- 第 10 項：`uv run python -m utils.perf` 量每種 block（embed × mlp ratio × heads）的前向和反向時間，做成查找表。
- 第 11 項：每個 k（checkpoint 前 k 個可訓練 block）的時間倍率和峰值；`SubnetViT.set_checkpoint(k)`、`utils/remat.py`，定義和 `AnalyticCost.remat()` 的「前 k 個 block」相同。
- 交付：查找表和倍率的檔案（JSON / CSV），接進 `utils/nas.py` 的 `AnalyticCost.cost()` 時間部分（可以由 brain 接）；附上溫度、時脈紀錄。

> **MPS LayerNorm bug（2026-12-09 發現）：** PyTorch 2.7.1 在 MPS 上，LayerNorm 的輸入不需要梯度時，weight / bias 的梯度是錯的（相對誤差約 1）。latent replay 的第一個可訓練 block 正好是這種情況，所以**下面第 6、7 項和 ℓ／lr 掃描的 replay 數字都是修正前的結果**。已在 `LatentReplay._train` 修正（MPS 上讓 latent 需要梯度），結果檔記錄 `train_fix`，快取不再重用舊結果。修正後 S 的 lr 0.01 重跑：ℓ 6 / 9 / 11 = 85.7 / 82.2 / 79.6%，和修正前差不到 1 個百分點，所以官方子網路的結論不變；lr 0.003 / 0.03 已在 Nano5 重跑（第 13 項，lr 維持 0.01）。被這個 bug 弄崩的是隨機 genome（rand1-S-l11 修正前 1.8%，修正後 80.2%）。

**持續學習第一輪結果（第 6 項，2026-12-08，AutoFormer-S、128×128、NICv2-391 run0、精簡測試集、1 個 seed、Mac MPS）**

| 方法 | ℓ | final acc | avg acc | forgetting | 每批 Learn（Mac） | 結果檔 |
|---|---|---|---|---|---|---|
| latent replay（lr 0.01，buffer 1500） | 11 | 79.7% | 50.6% | 12.7 | 約 2 s | `output/cl/20261208-164234_replay.json` |
| SLDA（整個網路凍結） | — | 78.9% | 50.1% | 4.5 | 約 0.3 s | `output/cl/20261208-165018_slda.json` |
| naive fine-tune | 11 | 12.5% | 7.4% | 49.6 | 約 0.5 s | `output/cl/20261208-164736_naive.json` |

- avg acc 是 14 個評估點（每 30 批一次）在全部 50 個物件上的平均，前面沒看過的物件一定錯，所以偏低；看過的物件準確率一直在 74–90%。
- naive 幾乎全忘（看過的物件只剩約 10%），replay 確實有效。
- **問題：replay 只比 SLDA 高 0.8 個百分點，遺忘還比較多。** M2 要求「比 SLDA 的差距 > 2σ」，目前達不到。可能原因：
  - ℓ = 11 只剩 2 個可訓練 block，能學的不多（特徵品質檢查裡 ℓ = 11 的凍結特徵已經接近最後一層）。
  - 學習率等超參數還沒調（lr 0.01、第 0 批 4 epochs 都是先隨便選的）。
- 下一步見下方「ℓ 與學習率掃描」。

**ℓ 與學習率掃描（2026-12-09，latent replay，其餘設定同上，結果在 `output/cl/sweep/`）**

| ℓ | lr | final acc | avg acc | forgetting | Mac 總時間 |
|---|---|---|---|---|---|
| **6** | 0.01 | **84.7%** | 53.3% | 13.1 | 32 分 |
| 9 | 0.01 | 82.8% | 52.4% | 14.3 | 25 分 |
| 11 | 0.01 | 79.7% | 50.6% | 12.7 | 約 15 分 |
| 11 | 0.003 | 78.0% | 49.8% | 16.0 | 11 分 |
| 11 | 0.03 | 81.2% | 50.4% | 14.9 | 13 分 |

- **切層越前面準確率越高**：ℓ 11 → 9 → 6 是 79.7 → 82.8 → 84.7%。ℓ = 6 比 SLDA 高約 6 個百分點，差距明顯；但只有 1 個 seed，要說「> 2σ」還要 3 個 seed。
- 代價是時間：ℓ = 6 每步訓練 7 個 block，第 0 批 90 s、總時間是 ℓ = 11 的兩倍多（記憶體也更多），正是 NAS 要在 60 s／1 GB 限制下取捨的。
- ~~lr 0.03 比 0.01 好~~：這是 MPS bug 修正前的結果，修正後在 Nano5 重跑（第 13 項）**不成立**，預設 lr 維持 0.01。
- 還沒做：3 個 seed。T 的完整結果已在第 8 項補上，B 還沒有。
- 上表 lr ≠ 0.01 的兩列是修正前的結果，已由第 13 項取代（`REPORT-nas.md` §3）。

**代理準確率（第 7 項，2026-12-09，`src/proxy.py`）**

- 設定（`ProxyConfig` 預設）：第 0 批降採樣 25%（750 張）、4 epochs；從整個串流**平均取 20 批**（每 19 批取 1，依原順序跑 Learn mode）；精簡測試集；1 個 seed。代理分數 = 第 5、10、15、20 次評估時「看過物件」準確率的平均。
- 為什麼平均取樣：只跑前 20 批時 NICv2-391 只會出現 11 個物件（第 0 批就有 10 個），候選之間只差約 2 個百分點；平均取樣看到 24 個物件，差距拉大，也比較像完整實驗的遺忘情況。
- 省時間：影像只讀一次；latent 依（supernet、embed、前 ℓ 層）快取成 FP16，前綴相同的候選從快取接著算（例如已有 ℓ=6，ℓ=9 只算第 7–9 層，相對誤差 3e-4）；評估只預測看過物件的測試影像；結果寫到 `output/proxy/results.jsonl` 跨次重用。
- AutoFormer-S 初步結果（Mac MPS，每個候選的時間）：

| ℓ | 前 20 批（連續） | 平均取 20 批（預設） | 完整 NICv2-391 final acc |
|---|---|---|---|
| 11 | 88.3%（59 s） | 56.6%（49 s） | 79.7% |
| 9 | 88.9%（88 s） | 68.7%（77 s） | 82.8% |
| 6 | 90.3%（181 s） | 67.8%（124 s） | 84.7% |

- ℓ = 11 明顯最低，排名大致對；但 ℓ = 9 和 6 只差 0.9（完整實驗差 1.9），在 1 個 seed 的雜訊內，順序對調了。（上表是修正 MPS bug 前的數字；修正後的代理和第 8 項驗證見下方「驗證代理」。）
- 時間：Mac 上每個候選約 50–125 s（ℓ 越小越慢），NAS 若有 300 個可行候選約 6–10 小時；正式搜尋建議在 GPU（Colab / Nano5）跑，或先用 `--proxy-batches 10`。
- 用法：`uv run python -m src.proxy --official S T B --cuts 6 9 11`；NAS：`uv run python -m utils.nas`（預設 `--accuracy core50`）。

**驗證代理（第 8 項，2026-12-09，`src/validate_proxy.py`，Mac MPS，修正 LayerNorm bug 後）**

| 候選 | 代理 | 完整 final | 完整 avg | 代理排名 | 完整排名 |
|---|---|---|---|---|---|
| S-l6 | 68.0% | 85.7% | 53.0% | 2 | 1 |
| S-l9 | 68.5% | 82.2% | 52.6% | 1 | 2 |
| rand1-S-l11 | 62.8% | 80.2% | 50.1% | 4 | 3 |
| S-l11 | 61.8% | 79.6% | 50.8% | 5 | 4 |
| T-l9 | 64.6% | 78.8% | 49.7% | 3 | 5 |
| T-l6 | 61.3% | 77.8% | 48.2% | 7 | 6 |
| T-l11 | 61.5% | 77.5% | 48.7% | 6 | 7 |
| rand0-T-l11 | 58.6% | 77.1% | 48.6% | 8 | 8 |

- **Kendall τ-b = 0.71**（對 avg acc 0.64）、**Spearman ρ = 0.88**、top-3 重疊 2/3（代理把 T-l9 排進前 3，完整實驗是 rand1-S-l11）。τ ≥ 0.6 一般算可靠，**代理可以直接用在 NAS**。
- 代理分不太開完整實驗差 1 個百分點以內的候選（例如 S-l6 / S-l9 互換、T 的三個 ℓ 只差 0.3–1.3 個百分點）；這些差距本來也在 1 個 seed 的雜訊內。
- 修正前（MPS bug）同樣 6 個官方候選只有 τ = 0.33，主要是 S-l11 的代理分數被 bug 打亂（46.9% / 56.6%，修正後 61.8%）。
- 時間（Mac M1 8 GB）：代理每個 15–143 s；完整實驗 T 5–14 分、S 11–48 分。B 放不進 8 GB（B-l6 換頁跑了 5.5 小時沒跑完），B 已在 Nano5 補跑（下一點）。
- **Nano5（H100，2026-12-11，job 524916）11 個候選**：代理每個 2–13 s；完整實驗 T、S、B 都 0–3 分，11 個共 13 分（約 0.22 GPU 小時）。結果：B-l6 86.0 / B-l9 84.7 / S-l6 84.3 / B-l11 84.2 / S-l9 83.1 / rand1-S-l11 80.8 / S-l11 80.4 / T-l11 77.1 / rand0-T-l11 76.7 / T-l9 76.7 / T-l6 75.1%（final）。**τ = 0.75（avg 0.93）、ρ = 0.90、top-3 2/3。** 代理低估 B-l9（代理 65.9 < B-l11 66.9，完整 84.7 > 84.2）；其餘排錯的差距都在 1 個百分點內。T-l9 在 Mac 78.2%、Nano5 76.7%：1 個 seed 加上換硬體就可能差 1.5 個百分點，最終驗證要 3 個 seed。B 準確率最高但放不進 1 GB（B-l11 不 checkpoint 1443 MiB）；B-l11 若凍結層和 buffer 改 INT8 約省 175 MiB，加 checkpoint 可能接近 1 GB（估算，未驗證，見 stretch 的 INT8）。
- 影響時間的因素（由大到小）：記憶體夠不夠（換頁會慢幾十倍）> 網路寬度（T < S < B，計算量約和寬度平方成正比）> ℓ（越小可訓練層越多）> 批數（代理 20 批、完整 391 批）> 子網路內部設定；另有讀約 12 萬張 PNG 的固定成本（每個完整實驗幾分鐘）。
- **代理設定的比較（第 15 項，2026-12-11，Nano5，11 個候選）**：2 / 3 個 seed、第 0 批 100%、30 / 40 批都沒有比目前的設定好，**維持 20 批、第 0 批 25%、1 個 seed**（τ 0.75）。換批數 τ 從 0.75 掉到 0.42–0.60，代表代理主要的雜訊來自「抽到哪幾批」而不是 seed。11 個候選共 55 對，一對排錯 τ 就變約 0.036，差 0.04 以內不算差別。還沒試：不同起始批取平均、只看最後一個評估點。
  - 代理設定是 NAS 的「效能評估」，要在 NAS 開始前決定好；NAS 執行中不能改，否則前後分數不能比。

**Nano5（晶創25）（2026-12-09）**

**操作流程（一次實驗）**（`<主機帳號>` 換成自己的；密碼和 OTP 自己輸入）

| 步驟 | 在哪裡 | 指令 |
|---|---|---|
| 1. 登入 | Mac | `ssh -o ServerAliveInterval=60 <主機帳號>@nano5.nchc.org.tw` |
| 2. 更新程式 | Nano5 | `cd ~/EAI-project && git pull`（程式或腳本有改才需要；第一次用先跑 `bash scripts/nano5/setup.sh`） |
| 3. 送出 | Nano5 | `mkdir -p logs && DATA_DIR=data/core50 sbatch scripts/nano5/<腳本>.sbatch [參數]`，記下 job ID |
| 4. 看狀態 | Nano5 | `squeue -u $USER`（看一次就好；列表空了就是跑完了，GPU 也已釋放、停止計費） |
| 5. 看輸出 | Nano5 | `tail -n 30 logs/<job 名稱>-<jobid>.out`；跑的時候看即時輸出用 `tail -f`（`Ctrl+C` 離開，不影響 job） |
| 6. 確認結束 | Nano5 | `sacct -j <jobid> --format=JobID,JobName,State,Elapsed`（`COMPLETED` 正常；`FAILED` / `TIMEOUT` 看 log 找錯：`grep -n -i "error\|traceback" logs/<...>.out`） |
| 7. 傳回 Mac | Mac | `scp -r -P 2222 <主機帳號>@nano5.nchc.org.tw:EAI-project/output/proxy output/proxy_nano5`（`logs`、`output/cl/...` 同理；port 2222 只能 sftp / scp，不能 rsync） |

- 其他：取消 `scancel <jobid>`；今天的所有 job `sacct -u $USER -S today`；看某個節點的 GPU `srun --jobid=<jobid> --overlap nvidia-smi`（看一次就好）。
- 現有腳本：`validate_proxy.sbatch`（代理驗證，`--only B-l6 ...` 只跑部分候選）、`lr_sweep.sbatch`（lr 掃描）。job 名稱：`eai-validate-proxy`、`eai-lr-sweep`。
- 被自動登出不影響已送出的 job；重新登入後從第 4 步繼續。

**細節和紀錄**

- 帳號：用 iService「主機帳號資訊」裡的主機帳號（不是 iService 的 email）；計畫 `ACD115221`，含晶創25（Nano5）和晶創26（Nano4），到 2027-09-27；計畫錢包是實驗室共用，大量使用前先確認上限。
- 登入：`ssh <主機帳號>@nano5.nchc.org.tw`（密碼 + OTP）；資料傳輸 `sftp -P 2222 <主機帳號>@nano5.nchc.org.tw`。帳號打錯多次會被暫時擋 IP（出現 `Connection refused`），等一段時間再試，或打客服 0809-091-365。
- partition（[官方清單](https://man.twcc.ai/aPiCU8VXS7SZgFJBOoSqBQ)，2026/07/01）：`dev`（H100，最長 2 h）、`normal`（H100，48 h）、`normal2`（H200，48 h）、`4nodes`（跨節點）。我們只用 1 張 GPU，用 `normal`；第一次先用 `dev` 試跑：`sbatch -p dev -t 1:00:00 scripts/nano5/validate_proxy.sbatch --only T-l11`。
- 規定：不要在登入節點跑計算、不要用 `watch` / 迴圈查 `squeue`（會被砍 job 或鎖帳號）；用 `#SBATCH --mail-type=END,FAIL` 收通知。
- 實測（2026-12-11，第 13 項，H100、3 個實驗共用一張 GPU、各 4 執行緒）：完整實驗 S-l6 6.0 分、S-l9 3.7 分、S-l11 2.1 分（Mac 上 S-l6 約 32 分）；CORe50 解壓到節點本機 38 秒；沒有排隊。9 個實驗共約 15 分、約 0.25 GPU 小時。B 還沒實測。
- CORe50 不要在 Nano5 上 `curl` 下載：從義大利的伺服器只有約 95 KB/s（5.6 GB 要 17 小時）。改從 Mac 上傳：`sftp -P 2222 <主機帳號>@nano5.nchc.org.tw` → `cd EAI-project/data/core50` → `reput <本機路徑>/core50_128x128.zip`（斷線重連後 `reput` 會續傳）；傳完確認大小 5892103007 再跑 `setup.sh`。port 2222 只接受 sftp。
- `sbatch` 要在 `~/EAI-project` 裡送（`--output=logs/...` 是相對路徑，送出前 `mkdir -p logs`）。登入節點閒置會被自動登出，不影響已送出的 job。`wallet` 指令目前會壞掉（印亂碼），餘額到 iService 網站看。
- 腳本：`setup.sh`（登入節點建環境）、`common.sh`（job 共用：CORe50 解壓到節點本機、檢查 CUDA）、`validate_proxy.sbatch`（第 8 項）、`lr_sweep.sbatch`（第 13 項，一張 GPU 同時跑 3 個實驗）。
- 待辦：[x] 登入成功；[x] `setup.sh`（環境、CORe50、supernet 權重，2026-12-11）；[x] 第一個 job（第 13 項，直接用 `normal`，沒先 `dev` 試跑）；[x] 11 個候選全部在 Nano5 重跑（含 B，job 524916；第一次 524885 因 `/tmp` 清理失敗，已修）。

**M2（W3–4）：NAS 和 Pi 端到端**（2026-12-09 規劃；第 10、11 項交給其他組員，下面不等它們的先做）

| 順序 | 工作 | 在哪做 | 前置條件 / 狀態 |
|---|---|---|---|
| 12 | **決定讓 S 可行的做法**：照第 9 項公式，batch 128 下 S 任何 ℓ 都超過 1 GB，NAS 等於只在 tiny 裡搜。比較 batch 64、buffer FP16 或 750 筆、Learn mode 不合併成一個大張量、`MALLOC_ARENA_MAX=2`；用 `utils/memory.py` 算各選項的 M，必要時在 Mac 上驗證準確率影響 | Mac | ✅ 完成（2026-12-10，`REPORT-nas.md` §7）：**Learn mode 改成 batch 64 + buffer FP16 + 不合併，已設為預設**（`LearnConfig`、`MemoryModel`、`AnalyticCost`、`LearnMode`）。S-l6 / 9 / 11 都放進 1 GB（1012 k=5 / 951 k=2 / 909 MiB）；完整實驗準確率不變（T-l11 77.1、S-l11 80.3、S-l9 82.7%，batch 128 是 77.5 / 79.6 / 82.2%）。完整結果檔依設定分開存（`output/proxy/full/<hash>-b64-fp16-nc.json`）。**新設定下重驗代理：τ = 0.79（avg 0.86）、ρ = 0.90**，比 batch 128 好；8 個候選完整 final 平均 −0.35 個百分點，T-l6 掉 2.3（77.8 → 75.5%），其餘在 ±0.8 內 |
| 13 | **修正 MPS bug 後重跑 lr**：S × ℓ 6 / 9 / 11 × lr 0.003 / 0.01 / 0.03，決定預設 lr（NAS 不搜 lr） | Nano5（或 Mac） | ✅ 完成（2026-12-11，Nano5 job 524865，`REPORT-nas.md` §3）：**預設 lr 維持 0.01**。3 個 ℓ 平均 final / avg：lr 0.003 81.6 / 52.7、**0.01 82.6 / 53.2**、0.03 78.4 / 50.2%；0.03 在 ℓ = 6 掉到 75.0%。lr 沒變，代理不用重驗。結果在 `logs/item13/`（同一秒結束的 JSON 互相覆蓋，只剩 4 個；`src/cl.py` 已改成檔名帶 ℓ、lr、seed、pid） |
| 14 | **Nano5 上線**：登入、`setup.sh`、量實際速度；補 B 的 3 個驗證點（或 11 個全部在 Nano5 重跑，避免和 Mac 結果混用） | Nano5 | ✅ 完成（2026-12-11）：登入、`setup.sh`、量速度；11 個候選（含 B）在 Nano5 重驗代理，τ = 0.75、ρ = 0.90（第 8 項） |
| 15 | （可選）**改進代理**：2 個 seed、第 0 批 100%、30 / 40 批，用現有完整結果比 τ；決定正式的代理設定 | Mac / Nano5 | ✅ 完成（2026-12-11，Nano5 job 525285，`scripts/nano5/proxy_sweep.sbatch`，`REPORT-nas.md` §5）：**正式代理維持 base（20 批、第 0 批 25%、1 個 seed）**，τ 0.75 最高也最便宜（5 s／候選）。2 / 3 個 seed 0.71（時間 2 / 3 倍）、第 0 批 100% 0.53、30 批 0.42、40 批 0.60、全部合併 0.71。批數一換 τ 就大變：代理很受「抽到哪幾批」影響，seed 消不掉；之後可試不同起始批取平均。NAS 前幾名要用完整實驗 × 3 seed 驗證（第 18 項） |
| 16 | **NAS 試跑**（佔位時間模型）：確認流程從頭跑到尾，並累積代理快取（`output/proxy/results.jsonl`，換時間模型後重跑可以直接重用） | Nano5（或 Mac） | 第 12、13、15 項 |
| 17 | **NAS 正式跑**：換上第 10、11 項的時間模型和第 9 項的 Pi 校正，得到 Pareto 前緣 | Mac / Nano5 | **等第 9（Pi）、10、11 項** |
| 18 | **前幾名的最終驗證**：Pareto 前緣上約 5 個用 `split_subnet` 匯出；在 Pi 上用 cgroup 1 GB 實測時間和記憶體（含 checkpoint）；在 Nano5 跑完整 NICv2-391 × 3 seed | Pi + Nano5 | 第 17 項 |
| 19 | **對照組 × 3 seed**：SLDA、naive、FSA + SLDA；固定 backbone 列舉（AutoFormer-T / -S / -B、DeiT-S / -B × ℓ 6 / 9 / 11）；Remat-only（DeiT-S + remat）、Compressed-only（搜尋空間最小的子網路）。DeiT 的 Frozen / Plastic 切法還沒做 | Nano5（準確率）+ Pi（時間、記憶體） | 準確率部分不用等 NAS，可以和第 16、17 項同時做 |
| 20 | **Pi 上的端到端 Learn mode**：把 cached latent 換成即時的凍結段前向，latent replay + checkpoint 在 cgroup 1 GB 下跑完一個新物件，量時間和峰值 | Pi | 可以先用 T 做；最後換成第 18 項選出的模型 |

- **M2 驗收**（照時程表）：選出的設定在 cgroup 1 GB 下跑得動、Learn mode 一次 ≤ 1 分鐘；Acc / T 優於固定 backbone 列舉的最佳者；比 SLDA 的差距 > 2σ（3 個 seed）。
- 完整實驗只用在驗證、選 lr 和最終報告（約 20–25 個，放 Nano5）；NAS 搜尋只用代理。

**M3（W5–6）：Demo、曲線和報告**

| 順序 | 工作 | 在哪做 | 前置條件 |
|---|---|---|---|
| 21 | **NICv2 的準確度和遺忘曲線**：最終設定對各對照組，3 個 seed 的平均和標準差（final / avg acc、forgetting、看過物件的準確率隨批次變化） | Nano5 + Mac（畫圖） | 第 18、19 項 |
| 22 | **NAS 取捨圖**（仿 base paper Fig. 4）：Pareto 前緣對 Remat-only、Compressed-only、固定 backbone；再加 checkpoint k = 0…全部的記憶體對時間圖（Pi 實測） | Mac（畫圖）+ Pi | 第 17–19 項 |
| 23 | **Demo**：Recognize → 新物件 → Learn → 再辨識，介面顯示時間和記憶體；CORe50 標籤模擬有標籤的 session | Pi | 第 20 項 |
| 24 | **報告**：和 base paper 的差異和理由（$T_{learn}$ ≤ 60 s、checkpoint 取代 Rockmate、只訓練第 ℓ+1 層以後）；成本模型的預測誤差、代理的排名相關（τ）；MPS LayerNorm bug 的說明（Mac 數字以 `TRAIN_FIX` 後為準） | — | 全部 |

- **M3 驗收**：Demo 能現場跑；曲線和 Nano5 的結果一致。

**記憶體公式（第 9 項，2026-12-09，`utils/memory.py`）**

- 整個 process 的峰值 = runtime（245 MiB）+ 凍結段權重 + 可訓練段 ×3（參數、梯度、momentum）+ buffer + Learn mode 資料（新影格、新 latent、抽出的舊 latent、合併的訓練集）+ 訓練步峰值 + glibc fragmentation。
- 訓練步峰值：每個 block 存的 activation 是 (D, I, H, h·N) 的線性式，用 autograd hook 精確量 63 種 block 擬合（誤差 ≤ 1.3 MiB；MLP 係數正好 2，對應 fc1 和 GELU 的輸出）；backward 暫存只用 H 一項（量測雜訊大，最大誤差 26 MiB）。
- **修正舊公式的 checkpoint 錯誤**：重算 checkpoint block 時，後面 block 的 activation 已經釋放，峰值要取「forward 結束」和「重算」兩者的最大值，不是相加。舊公式在 ℓ=9、k=1 算出 916 MiB（比不做 remat 還多），Pi 實測 743 MiB；新公式 782 MiB。
- **Mac 也能量記憶體了**：`perf.malloc_bytes()` 在 macOS 用 `malloc_zone_statistics`，量 AutoFormer-S 的訓練步峰值比 Pi 高 1.5–2.2%。所以訓練步峰值可以在 Mac 上驗證。
- fragmentation = 148 MiB + 0.115 × 訓練步峰值（用 `REPORT.md` §7–8 的 5 個 Pi 點擬合；舊公式用固定 170 MiB）。

| 驗證 | 結果 |
|---|---|
| Pi 實測（S，ℓ 11 / 9 / 6，k 0 / 1，5 個點）：整個 process RSS | 公式高估 +1.3–3.1% |
| 同上：訓練步峰值 | 公式高估 +2.4–8.0%（約 +39 MiB，偏保守） |
| Mac 實測：15 個 genome（官方 + 12 個隨機）× k，共 37 組訓練步峰值 | 平均絕對誤差 4.5%、最大 16%（小模型；絕對誤差都在 ±60 MiB 內） |

- **重要發現：照新公式，AutoFormer-S 在 1 GB、batch 128 下任何 ℓ 都放不下**，連 ℓ = 11 全部 checkpoint 也要 1081 MiB（runtime 245、buffer 143、Learn mode 資料 83、訓練步 327、fragmentation 171 MiB）。這和 `REPORT.md` §7「ℓ = 11 在 1 GB cgroup 下很可能被 OOM」一致。官方子網路只有 T 放得下（ℓ=11 不用 remat 813 MiB；ℓ=9 要 checkpoint 1 個 block；ℓ=6 要 4 個）。
  - **已處理（第 12 項，2026-12-10）**：Learn mode 改成 batch 64 + buffer FP16 + 不合併後，S-l6 / 9 / 11 = 1012（k=5）/ 951（k=2）/ 909 MiB，都放得進；B 還是放不下（最小 1100 MiB）。`MALLOC_ARENA_MAX=2` / `malloc_trim` 沒試，留給 Pi 校正時順便看。
- 還要做：在 Pi 上跑 `uv run python -m utils.memory --calibrate`（官方 T / S / B × ℓ 6 / 9 / 11 + 6 個隨機 genome，各 k = 0 和一半，每個在獨立 process 裡讀 VmHWM），再用 `--fit-pi` 重新擬合 fragmentation 和 runtime，並檢查 M1 的「沒用來校正的子網路誤差 ≤ 15%」。

**特徵品質檢查結果（第 4 項，2026-12-08，`output/feature_check/20261208-161634.json`）**

凍結的官方子網路（ImageNet 權重，完全不訓練），取第 ℓ 層 patch token 平均，只訓練線性分類器。下表是 128 輸入的 LDA（SLDA 的封閉解）/ logistic regression 準確率：

| 模型 | 設定 | ℓ=6 | ℓ=9 | ℓ=11 | 最後一層 |
|---|---|---|---|---|---|
| AutoFormer-T | batch0（10 物件） | 34 / 40 | 56 / 51 | 76 / 82 | 84 / 87 |
| AutoFormer-T | all50（50 物件） | 33 / 30 | 61 / 54 | 73 / 71 | 74 / 74 |
| AutoFormer-S | batch0 | 44 / 44 | 60 / 58 | 84 / 86 | 82 / 88 |
| AutoFormer-S | all50 | 45 / 37 | 71 / 66 | 79 / 78 | 78 / 77 |
| AutoFormer-B | batch0 | 39 / 41 | 53 / 55 | 70 / 82 | 74 / 87 |
| AutoFormer-B | all50 | 47 / 39 | 65 / 61 | 79 / 75 | 78 / 77 |

- batch0：第 0 批訓練（2999 張），在精簡測試集裡這 10 個物件的 450 張上測（樣本少，約 ±2 個百分點的雜訊）。all50：全部訓練資料每 20 張取 1 張（5995 張），在精簡測試集 2249 張上測。
- 結論：
  - **128×128 可行**：比放大到 224 低約 3–9 個百分點（all50 最後一層：T −4.9、S −6.5、B −8.6）。224 的 token 數是 3 倍（197 對 65），在 Pi 上不划算，維持 128。
  - **ℓ = 11 的凍結 latent 已經接近最後一層**（all50 約 73–79%），「第 0 批不訓練凍結層」在 ℓ = 11 幾乎沒有損失。ℓ = 9 的 latent 線性可分程度低 8–13 個百分點，ℓ = 6 只有 30–50%，要靠後段的可訓練層補，實際效果要看第 6、7 項真的訓練後段的結果。
  - **128 下 B 沒有比 S 好**（all50 最後一層都約 78%），T 只低約 4 個百分點、參數只有 1/4。對 Pi 來說小模型比較划算，NAS 應該會偏向 T / S。
  - **要贏的基準**：凍結最後一層 + SLDA 在 all50 約 74–78%（128）。latent replay 至少要明顯高於這個數字，才證明訓練後段有用（對應 M2 的「比 SLDA 的差距 > 2σ」）。

**remat：Rockmate 對 checkpoint（2026-12-08 決定、2026-12-10 確認：NAS 用 checkpoint；Rockmate 驗證完後用最終模型比較）**

| | Rockmate（CPU 移植） | `torch.utils.checkpoint`（以 block 為單位） |
|---|---|---|
| 現況 | 梯度正確；**記憶體問題 12-08 已修好**：測試模型峰值 211.5 → 114.0 MiB（PyTorch 229.9），和模擬 103.8 MiB 差 2.5%。主因是 `del_base` 刪錯對象（CPU 上 linear 的輸出是 view，base 沒釋放），不是原本推測的 softmax / view 被 autograd 留住。**還沒做**：Learn mode（AutoFormer-S）上的驗證、修正後的時間倍率 | 已可用：每步峰值 222.6 → 76 MiB，時間約 1.15 倍（`REPORT.md` §8） |
| 粒度 | 逐個 op 決定要存還是重算，同一預算下時間最省（修好的話） | 只能選要 checkpoint 幾個 block（k = 0…L−ℓ），比較粗 |
| 成本可預測性 | 要先解 ILP；測試模型上實測和模擬差 2.5%，Learn mode 的大模型還沒驗證；每個候選都要解 ILP，不適合放進 NAS 迴圈 | 記憶體 ≈ 各 block 的輸入 + 一個 block 重算時的 activation（第 9 項公式，Pi 實測驗證過）；時間 ≈ 1 + 重算的前向，可直接在 Pi 上校正 |
| 相依性 | CBC solver、`torch.export`、patch 過的 Rockmate；PureRockmate 在 Pi 上求解約 260–300 s | PyTorch 內建（`use_reentrant=False`），獨立 ViT 直接能用 |
| 和 base paper 的一致性 | 一致（論文用 CPU 版 Rockmate） | 不一致，報告要說明 |
| 時程風險 | 中：記憶體已修好，Learn mode 上能不能壓進 1 GB、時間多少還不確定 | 低 |

改成 checkpoint 的影響：
- **影響不大**
  - 記憶體一樣省得下來（checkpoint 已在 Pi 的 Learn mode 上實測）。Rockmate 修好後，同一預算下時間可能比較省，這要等它在 Learn mode 上量完才知道。
  - 只訓練 ℓ 以後的 2–7 個 block，remat 的選擇空間本來就小，block 粒度和 Rockmate 最佳解的差距有限。
  - 佔位成本模型裡，AutoFormer-B 在所有切層都超出記憶體，看起來卡在權重、optimizer 狀態和 runtime 這些固定開銷，Rockmate 應該也救不了（等第 9、10 項在 Pi 上量完確認）。所以 NAS 選出的結果可能差不多。
  - NAS 程式不用改介面：`CostModel.remat()` 本來就回傳要 checkpoint 幾個 block。
- **變好**
  - 成本模型更準，第 11 項只要對每個 k 量一次倍率。
  - 不用 CBC 和 `torch.export`。
  - teenSpirit 可以把時間放在查找表、記憶體公式和 Pi 實測。
- **變差**
  - NAS 的 remat 和 base paper 不一致；Rockmate 改用在最終模型的比較上，仍然是報告的技術亮點（CPU 移植、`del_base` 的修正）。
  - 卡在預算邊緣的候選要多 checkpoint 一整個 block，T 稍微變大、fitness 稍微變低，估計影響在個位數百分比。

做法：
1. **NAS 現在就以 checkpoint 為準，不再等 Rockmate**：成本模型、第 11 項倍率、Pi 實測都用 checkpoint 做。
2. **Rockmate 由 teenSpirit 繼續**：記憶體問題已修好（12-08），接著在 Learn mode（AutoFormer-S，ℓ = 9、6）上驗證、量時間倍率。驗證完後拿最終選出的模型做「Rockmate 對 checkpoint」的比較，不放進搜尋流程。
3. **報告的權衡圖**：在 Pi 上用最終模型量一組數字：不做 remat、checkpoint k = 1…全部、Rockmate，畫成記憶體對時間的權衡圖。
4. **報告寫清楚和論文的差異和理由**：
   - NAS 用 checkpoint：成本可預測、不用每個候選解 ILP；
   - Rockmate CPU 移植遇到的問題和修正（`del_base`，見 `REPORT.md` §4.2）；
   - 只訓練後段時 remat 的選擇空間本來就小；
   - 附上 checkpoint 和 Rockmate 在最終模型上的實測對照。

**Rockmate CPU 移植**（teenSpirit，分支 `feature/training-on-pi`；最新狀況以那邊的 `REPORT.md` 為準，下面是 12-10 依 12-08 版整理的摘要）

- 已完成：
  - CUDA 專用的部分（裝置、stream、event、synchronize、RNG）改成 CPU 版或不做事。
  - ILP 改用系統 CBC（pulp 內建的只有 x86-64 版）。
  - 修正步與步之間留住 activation 的問題（backward 後把 `storage.ld` 的張量 detach）。
  - 在 Pi 上梯度和 PyTorch 一致，PureRotor 和 PureRockmate 都是。
  - **單步峰值的問題已修正（12-08，`REPORT.md` §4.2）**：逐個 op 比對模擬和 mallinfo2，發現主因是 `del_base` 刪錯對象（torch 2.7.1 在 CPU 上，3D 輸入的 linear 輸出是 2D 結果的 view，`del_base` 作用在沒有 base 的別名上，2D 結果一直沒釋放）。修正後測試模型峰值 208.5 / 211.5 → 114.0 MiB（PyTorch 229.9），和模擬 103.8 MiB 差 2.5%，`test_cpu.py` 5 項全過；修正已更新到 `patches/rockmate-cpu.patch`。
- 修正前的紀錄（已過時）：峰值只降約 9%，當時推測是 softmax 輸出和 q/k/v view 被 autograd 留住、rkgb 的 op 記憶體量不準；逐 op 比對後確認都不是主因。原本 Mac 上「實測 104 MiB」是用 profiler 量單一步得到的，不可靠，作廢。
- 待辦（依序）：
  - [x] **診斷**：逐個 op 比對 rkgb 預測和 mallinfo2 實測 → 主因是 `del_base` 刪錯對象（12-08）。
  - [x] ~~rkgb 的 CPU 記憶體量測改用 mallinfo2~~、~~釋放 autograd 存的張量~~：修正後模擬和實測已一致，目前看來不需要；大模型上又出現差距再處理。
  - [x] **驗證（記憶體）**：測試模型峰值壓在預算內、和模擬差 2.5%，`test_cpu.py` 5 項全過。
  - [ ] **驗證（時間）**：修正後的時間倍率和求解時間（裝了風扇再正式量）。
  - [ ] **Learn mode 實測**：AutoFormer-S 在 $\ell$ = 9、6 時，用 Rockmate 壓進 1 GB 預算，和 checkpoint 的結果比較（`REPORT.md` §8）。

**Pi 4 上的第一輪測試（M1：環境和 Rockmate 驗證）**

目前只能測環境和 Rockmate；Learn mode 要等訓練迴圈、AutoFormer 匯出和量測腳本寫好。結果記在這份 TODO（或貼回來整理）。

- [ ] **0. 準備**
  - [x] 確認 Pi 4 的記憶體大小（2 / 4 / 8 GB）。
  - [x] 裝 64 位元 Raspberry Pi OS：`uname -m` 要是 `aarch64`。
  - [ ] 散熱片和風扇裝好。目前沒有風扇：量測時溫度到 79–81°C，`throttled=0xe0000`（發生過降頻）。在裝上風扇之前，時間數據（每步時間、block 時間查找表、remat 時間倍率）都只能算暫定；記憶體數據不受影響。
  - [x] 在 Mac 上把分支 push 上去：`git push -u origin feature/training-on-pi`。
- [ ] **1. 環境**
  - [x] memory cgroup：`cat /sys/fs/cgroup/cgroup.controllers` 要有 `memory`。沒有的話在 `/boot/firmware/cmdline.txt` 加上 `cgroup_enable=memory cgroup_memory=1`，然後重開機。
  - [x] `sudo apt install -y build-essential`（rotor 的 C 擴充要編譯）。
  - [x] `git clone --recurse-submodules -b feature/training-on-pi <repo> && cd EAI-project`
  - [x] 套用 Rockmate CPU patch：`git -C rockmate apply ../patches/rockmate-cpu.patch`。這一步會產生 `rockmate/test/test_cpu.py`；沒套用的話，後面的測試檔不存在，Rockmate 也還是原本只支援 CUDA 的版本。
  - [x] `uv sync --extra remat`
  - [x] PyTorch 能跑：`uv run python -c "import torch; x=torch.randn(512,512); print(torch.__version__, (x@x).sum())"`。出現 `Illegal instruction` 就要換較舊的 torch（Pi 4 是 ARMv8.0）。
  - [ ] 從 Mac 傳權重：`scp weights/*.pth <pi>:~/EAI-project/weights/`
- [ ] **2. Rockmate 正確性**：`uv run python -m pytest rockmate/test/test_cpu.py -s`
  - [x] 5 項測試全過（梯度和 PyTorch 一致、峰值壓在預算內）：`del_base` 修正後全過（teenSpirit，12-08，`REPORT.md` §3、§4.2）。
  - [x] 記下每項測試的時間（主要是求解時間）：PureRotor 約 41 秒，PureRockmate 約 260–300 秒（`REPORT.md` §3）。
  - [x] PureRockmate 需要 CBC 求解器；pulp 內建的版本不一定有 ARM 版，缺的話 `sudo apt install coinor-cbc`。預設的 PureRotor 不需要。（pulp 內建的確實只有 x86-64 版，已裝系統 CBC。）
- [ ] **3. remat 實測**：`uv run python -m utils.remat --budget-ratio 0.5`
  - [ ] 記下：原本的峰值和每步時間、remat 後的峰值和每步時間、時間倍率、求解時間。
  - [ ] 加上 1 GB 限制再跑一次，必須關掉 swap，否則超出的部分會被換到 swap，等於沒限制：
    `sudo systemd-run --scope -p MemoryMax=1G -p MemorySwapMax=0 --uid=$USER uv run python -m utils.remat --budget-ratio 0.5`
  - [ ] 跑的時候另開終端機記錄溫度和時脈：`watch -n 2 'vcgencmd measure_temp; vcgencmd measure_clock arm'`，有降頻要標記。
- [x] **4. Python + PyTorch 本身的記憶體**（`perf.step_budget()` 的 `runtime_bytes`）：約 211–245 MiB，會浮動。
  `uv run python -c "import torch, psutil; print(psutil.Process().memory_info().rss/2**20, 'MiB')"`
- [ ] **5. AutoFormer-S 實測**：`uv run python -m utils.subnet_split --official S -l 9 --bench --no-save`，再試 `-l 6`、`-l 11`。
  - [ ] 記下凍結層的推論時間、後段一次訓練步的時間。
  - [ ] 和 Mac 的數字比較，得到 Pi 4 的速度倍率，用來修正「Pi 4 的速度」那項風險的粗估。

**現有程式碼**
- `utils/subnet_split.py`：`split_subnet(genome)` 依 genome 從 tiny / small / base supernet 切出子網路，在 ℓ 切成兩個獨立的 nn.Module（`FrozenNet`、`PlasticNet`，各自擁有權重）；`save_split` 輸出 `full / frozen / plastic.pth` + `genome.json`；`--bench` 量測推論與訓練步時間。三個 supernet 驗證誤差皆為 0。
- `utils/memory.py`：Learn mode 記憶體公式（第 9 項），`AnalyticCost` 用它算記憶體；`--pi-check`、`--validate`（Mac / Pi）、`--fit-blocks`、`--calibrate` + `--fit-pi`（Pi）。
- `src/validate_proxy.py`：第 8 項，代理對完整 NICv2-391 的排名相關（Kendall τ-b、Spearman、top-k）；完整結果存 `output/proxy/full/<genome hash>.json`、可中斷續跑；`--only` 只跑指定候選。
- `scripts/nano5/`：Nano5 用的 `setup.sh`（登入節點建環境、下載 CORe50、檢查權重）和 `validate_proxy.sbatch`（1 張 H100，CORe50 解壓到節點本機）。`src/core50.py` 可用環境變數 `CORE50_ROOT` 改資料位置。
- `src/proxy.py`：NAS 用的 CORe50 代理準確率（`CORe50Proxy`，AccuracyProxy 介面）；latent 依前綴快取、結果寫 JSONL 跨次重用；`--selftest` 檢查快取與可重現性。
- `src/cl.py`：持續學習核心。`ReservoirBuffer`（1500 筆）、`LatentReplay`（Learn mode：60 張新 + 300 筆舊、batch 64、2 epochs、SGD momentum、buffer FP16、不合併；`--batch 128 --no-buffer-fp16 --concat` 是第 12 項之前的做法；replay=0 是 naive）、`SLDA`（逐類別 Welford 更新，結果和一次計算完全相同）、`run_stream`（第 0 批 → 逐批學習 → 定期評估；測試集 latent 只算一次）。指標：final / avg acc（全部 50 個物件）、看過物件的準確率、forgetting（只算看過之後的評估點）。`TRAIN_FIX` 記錄訓練程式版本（1 = 修正 MPS LayerNorm bug 後），結果檔和代理快取都帶這個值。
- `utils/feature_check.py`：特徵品質檢查。凍結的官方子網路取第 ℓ 層 latent（patch token 平均），訓練 LDA（SLDA 封閉解）和 logistic regression；比較 128 對 224、ℓ = 6 / 9 / 11 / L；batch0（只看第 0 批）和 all50（降採樣全部訓練資料）兩種設定。
- `autoformer_cl/export_subnet.py` + `vit_subnet.py`：任意 genome 匯出成獨立 ViT（`--official`、`--nas --rank`、`--genome`、`--config`、`--selftest`），輸出到 `output/subnets/`。
- `utils/nas.py`：演化搜尋骨架（分支 `feature/nas-search`）。genome、突變和交配（照 `Cream/AutoFormer/evolution.py`）、Algorithm 1、Pareto 前緣都寫好了，`--selftest` 會檢查參數量公式和搜尋流程。
  - 成本模型和代理準確率是可替換的介面：記憶體已換成 `utils/memory.py` 的公式（第 9 項），準確率預設用 CORe50 代理（第 7 項，`--accuracy fake` 保留假的）；時間部分仍是佔位的解析式（常數取自 `REPORT.md`）。
  - 待換成：block 時間查找表（第 10 項）、Pi 實測的 checkpoint 倍率（第 11 項）。
  - 評估順序：先用公式估 M（超過 1 GB 試 checkpoint，仍放不下就淘汰）、再估 $T_{learn}$（> 60 s 淘汰），通過的才跑代理。所以放不進 1 GB 的候選（目前 B 全部、S 全部）不會在 Mac 上訓練，Mac 跑 NAS 的瓶頸是時間不是記憶體。
  - 官方 AutoFormer-T 有幾層 mlp ratio 是 3.0，不在 tiny 的搜尋空間裡，只當初始族群，子代要完全符合搜尋空間。
  - 時間限制已改成 $T_{learn}$ ≤ 60 s（`LearnMode`，`--learn-limit` 可調），不再用 DeiT-S 的 $T_{limit}$。
  - remat 用 checkpoint（2026-12-08 決定、12-10 確認；Rockmate 之後只用在最終模型的比較）；`AnalyticCost.remat()` 的「前 k 個 block」和 `SubnetViT.set_checkpoint(k)` 同一個定義。
- `src/core50.py`：CORe50（128×128）和 NICv2 批次清單的讀取（分支 `feature/nas-search`）。`--check` 檢查檔案並列出統計。
  - NICv2-391 run0 實測：第 0 批 2999 張（10 個物件，每類 1 個）；第 1–390 批每批 293–300 張，都是「一個物件在一個 session」的連續影格，其中 40 批帶來新物件，其餘是看過的物件換 session；測試集是 session 3、7、10 共 44972 張，另有精簡版 2249 張。
  - 標籤是物件 0–49（50 類），不是 10 個大類。
- 要新增的部分：
  - baselines：FSA + SLDA；DeiT-S / -B 的 Frozen / Plastic 切法。
  - 成本模型的時間部分：block 時間查找表、remat 倍率（Pi）。
  - Pi 端的訓練迴圈：把 cached latent 換成即時的前向計算。
  - Demo 介面。

**已知風險與未決事項**
- **Pi 4 的速度：** 比 Pi 5 慢約 2–3 倍。base paper Table 4 換算，Pi 4 完整微調 DeiT-S 約每秒 1 張；粗估 Learn mode 在 $\ell$ = 6 要約 2 分鐘，$\ell$ = 9 約 1 分鐘。1 分鐘的目標可能要靠較大的 $\ell$ 或較小的子網路才達得到，這也是 NAS 要解決的事。
- **Pi 4 的記憶體大小：** 待確認。2 GB 版本和 base paper 相同；4 或 8 GB 版本要靠 cgroup 硬性限制。
- **成本模型的準確度：** block 加總會忽略 runtime 開銷和快取效應，所以最終候選一定要上 Pi 實測。
- **代理準確率的可靠度：** 第 8 項 τ = 0.71（8 個候選，T / S），新的 Learn mode 下 0.79，Nano5 上含 B 的 11 個候選 0.75，可以用；但分不開完整實驗差 1 個百分點內的候選。第 15 項試過多 seed、第 0 批 100%、更多批都沒有更好；代理受「抽到哪幾批」影響最大（見「驗證代理」），前幾名要用完整實驗 × 3 seed 確認。
- **MPS 的數值問題：** PyTorch 2.7.1 MPS 的 LayerNorm 梯度 bug 已繞過（`TRAIN_FIX`），但 Mac 的 MPS 可能還有別的問題；正式的準確率數字以 Nano5（CUDA）為準，同一份比較不要混用 Mac 和 Nano5 的結果。
- **Rockmate 的 CPU 版：** 在 Pi 上能跑、梯度正確，記憶體問題 12-08 已修好（測試模型和模擬差 2.5%）；還沒在 Learn mode 的大模型上驗證，時間倍率也還沒量（見「Rockmate CPU 移植」）。base paper 作者的 CPU 版已經遺失，只能自己修。NAS 用 checkpoint（2026-12-08 決定、12-10 確認），和論文的設定不一致，報告要說明。
  - 修改只在子模組的工作目錄裡（分支 `cpu-support`，未 commit）。別人 clone 或在 Pi 上要先 `git -C rockmate apply ../patches/rockmate-cpu.patch`，或改用 fork。
  - 只支援不做 offload 的 solver（`PureRockmate`、`PureCheckmate`、`Hiremate`）；`Offmate` 在 CPU 上沒有意義，會直接報錯。
  - 求解時間（Mac，2 個 DeiT-S block、batch 64）：`PureRotor` 約 20 秒、`PureRockmate`（ILP）約 4 分鐘，Pi 4 會更久。`utils/remat.py` 預設用 `PureRotor`。只對最終模型跑 Rockmate；必要時用 `save_sched_to_local` 把排程存起來重複使用。
- **AutoFormer 不能直接交給 Rockmate（已確認）：** super 模組在 `set_sample_config` 時把切好的權重存成一般屬性，`torch.export` 把它們當成常數抽出去，梯度也不會流回參數。必須先匯出成獨立的 ViT（近期工作第 2 項）。
- **AutoFormer 在 128×128 的準確率：** 官方數字是 224 輸入。CORe50 上的特徵品質檢查（2026-12-08）顯示 128 比 224 平均低約 5 個百分點（all50，最後一層），可以接受，不另外驗 ImageNet val。
- **supernet 的搜尋範圍：** 官方 supernet 的範圍比 base paper 窄（論文 Table 3 是自己擴大範圍、訓練 700 epochs），取捨曲線會比較短，用三個 supernet 合併補救。
- **和 base paper 的數字無法直接比：** 論文的 Pi 實驗（Table 4、5）用的是 FLORA DeiT-S 和 CIFAR-100 / CUB-200。所有對照組都要在同一台 Pi、同一套設定下自己重跑。
- **記憶體數字：** 解析式估算會低估。Pi 上 runtime 約 211–245 MiB（會浮動），glibc malloc 釋放後不還給系統的部分約 170 MiB；照公式剛好放得下的 $\ell$ = 11，在 1 GB 的 cgroup 下很可能被 OOM。公式要用實測校正，並留餘裕。
- **標籤來源：** 假設是有標籤的 session，demo 用 CORe50 的標籤模擬。
