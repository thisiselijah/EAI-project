# 交接：樹莓派量測結果

日期：2026-12-12。樹莓派 4B（8 GB，torch 2.7.1，4 threads），Learn mode 照 `src/nas.py` 的 `LearnMode`（batch 64、12 步）。量測細節見 `REPORT.md` §8、§10、§11。

## 數據

| 項目 | 檔案 | 重點 |
|---|---|---|
| block 時間查找表 | `output/block_lut/caatlab_20261212-172306.csv` | 81 列（搜尋空間 57 種 block + tiny mlp 3.0 + patch embedding、分類頭）；加總和直接量測差 +2–3% |
| 記憶體公式校正 | `output/memory/pi_rss.json` | 28 個子網路；`MemoryModel` 預設值已更新，平均誤差 2.9%、最大低估 7.9% |
| Rockmate 時間倍率 | `output/learn_rockmate/ratio_l{9,6}.json` | AutoFormer-S ℓ = 9 ×1.23、ℓ = 6 ×1.31 |

## 結論

- **AutoFormer-S ℓ = 9、6 加 Rockmate 可以在 1 GB 內跑 Learn mode：** cgroup `MemoryMax=1G`、不准用 swap，沒有 OOM，峰值 962 / 896 MiB。Rockmate 本身常駐約 60–90 MiB，記憶體公式沒算到。
- **時間超過 60 s 上限：** 照查找表，官方子網路只有 T 的 ℓ = 11、9（20 / 38 s）和 S ℓ = 11（60 s）在上限內，S ℓ = 9 不做 remat 也要 116 s。上限要討論。
- **`AnalyticCost` 還沒用到這些數據：** 時間還是用 FLOPs 估，remat 還是 checkpoint 模型，建議修改！

## 改到的共用程式

- `autoformer_cl/vit_subnet.py`：`RelPos2D` 的索引改成 buffer（Rockmate 才追蹤得到），權重和輸出都不變。
- `utils/memory.py`：`MemoryModel` 的 runtime 和 fragmentation 係數。
