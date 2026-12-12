"""
src：在 Raspberry Pi 上執行的主程式（在 repo 根目錄用 `python -m src.<模組>` 執行）。

  core50     CORe50（128×128）和 NICv2 批次清單的讀取
  cl         持續學習核心：reservoir buffer、latent replay、SLDA、評估指標
  nas        整合 remat 的演化搜尋（base paper 式 3 + Algorithm 1）
  proxy      NAS 用的 CORe50 代理準確率
"""
