"""
utils：供 src/ 和實驗腳本共用的工具（在 repo 根目錄用 `python -m utils.<模組>` 執行）。

  perf          訓練的記憶體與時間量測、記憶體預算換算
  memory        Learn mode 的記憶體公式（activation 係數在 Mac 擬合、fragmentation 用 Pi 實測），NAS 成本模型用
  remat         依記憶體預算做 rematerialization（Rockmate CPU 版，對齊 base paper；checkpoint 當備案）
  sched_check   檢查 Rockmate 排程（張量依賴、預算、洩漏、反向 op 次數）和逐 op 的實測記憶體
  subnet_split  依 genome 從 tiny / small / base supernet 切出子網路，在 ℓ 分成 FrozenNet / PlasticNet 並存成 .pth
  feature_check 凍結特徵在 CORe50 上的品質（線性分類器、128 對 224、各切層）
"""
