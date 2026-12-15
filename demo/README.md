# Demo 網頁介面

樹莓派上的持續學習 demo 用的畫面：目前影格和預測、學一個新物件花多久（60 秒上限）、用多少記憶體（1 GiB 上限）、學前學後的準確率、認得哪些物件。

只用 Python 標準函式庫，樹莓派上不用另外裝套件；網頁不連外部資源，離線也能用。

```
demo/
├── server.py     網頁 server：讀狀態、讀 cgroup 記憶體、讀樹莓派溫度和頻率
├── status.py     狀態格式 + StatusWriter（學習程式用它寫狀態）
├── fake.py       假資料模式：模擬整個 demo 流程
└── static/       網頁（index.html、style.css、app.js）
```

## 假資料模式（現在就能用）

不需要模型和樹莓派，用來開發、排練介面。在專案根目錄：

```bash
python3 -m demo.server --fake
```

瀏覽器開 http://localhost:8050 。`--speed 4` 可以快轉 4 倍。

- 流程：1 辨識 → 2 新物件（一段連拍）→ 3 在 Pi 上學 → 4 評估、再辨識，學滿 40 個新物件後重來。
- 物件順序照 NICv2-391 run 0（`splits/core50/train_batches.tsv`）；辨識用的影格來自精簡測試集（session 3、7、10）。
- 學習時間和記憶體照 nas-p12 的**估計值**（約 43 s、峰值約 780 MiB）模擬；準確率是亂數。**畫面右上角會標「假資料」。**
- 有 CORe50 影像（`data/core50/core50_128x128/`）時顯示真的影像；沒有時顯示物件名稱和路徑。

## 接上真的學習程式

學習程式只要寫狀態，介面就會顯示：

```python
from demo.status import StatusWriter

st = StatusWriter("output/demo/status.json")
st.update(mode="learning", stage=3, new=22,
          learn={"object": 22, "phase": "train", "elapsed_s": 31.2, "limit_s": 60,
                 "frozen_done": 60, "frozen_total": 60, "step": 7, "steps": 12})
```

- 每次 `update` 只要給有變的欄位，會和之前的合併；檔案是原子寫入，網頁不會讀到寫一半的內容。
- 所有欄位的意思寫在 [`status.py`](status.py) 開頭；`fake.py` 是完整的寫法範例。
- 建議每秒寫 4–10 次就好（例如每張影格、每個訓練步各寫一次）。

在樹莓派上啟動介面：

```bash
python3 -m demo.server --status output/demo/status.json --cgroup <學習程式的 cgroup 目錄>
```

### 記憶體：直接讀 cgroup

學習程式在 `MemoryMax=1G` 的 cgroup 裡跑（和 `utils/pi_learn` 量測時相同），介面在 cgroup **外面**跑，用 `--cgroup` 直接讀 `memory.current`、`memory.peak`、`memory.max`。這樣畫面上的數字就是報告裡的那個 1 GiB 限制，不是學習程式自己回報的。

例如用 systemd-run 開學習程式：

```bash
systemd-run --user --scope --unit demo-learn -p MemoryMax=1G -p MemorySwapMax=0 python3 <學習程式>
```

cgroup 目錄會是 `/sys/fs/cgroup/user.slice/user-<uid>.slice/user@<uid>.service/app.slice/demo-learn.scope`（可以用 `systemctl --user status demo-learn.scope` 查）。

讀不到 cgroup 時，畫面的記憶體欄會顯示錯誤，並改用學習程式自己回報的 `memory` 欄位。`memory.peak` 需要 Linux 5.19 以上；Raspberry Pi OS（Bookworm）的核心有。

### 樹莓派的溫度、頻率

server 在樹莓派上會自己讀 `/sys/class/thermal`、`cpufreq` 和 `vcgencmd get_throttled`，畫面最下面會顯示；有降頻或電壓不足時會標警告。

## 現場顯示

| 做法 | 指令 |
|---|---|
| 樹莓派接螢幕，全螢幕開 | `chromium-browser --kiosk http://localhost:8050` |
| 筆電連過去顯示（樹莓派不開瀏覽器，CPU 全給學習） | 樹莓派的 server 加 `--host 0.0.0.0`，筆電開 `http://<pi 的 IP>:8050`（只在信任的網路這樣做） |

- 網頁每 0.25 秒更新一次，很輕。
- 寬 1500 px 以上的螢幕（1080p 螢幕、投影）整頁會放大 1.5 倍，台下比較看得清楚。
- 狀態超過 5 秒沒更新時，右上角會顯示「學習程式 N 秒沒更新」。

## 還沒做

- 真的 demo 程式（Recognize → Learn → 再辨識，寫狀態）：等樹莓派實測 nas-p12 之後再做。
- 現場用按鍵控制流程（暫停、下一個物件）。
