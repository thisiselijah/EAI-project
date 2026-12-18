# Rockmate 是在做什麼

分成四個階段，前三個只在建構時做一次：

1. 建圖（rkgb）： 追蹤模型，得到 op 層級的計算圖（linear、softmax、gelu…）。
2. 實測每個 op（rkgb）： 在樹莓派上逐個執行 op，量時間和記憶體。這是建構時最慢的一步，測試模型約 1–4 分鐘。CPU 版的記憶體用 profiler 量，時間用牆鐘計時。
3. 求解： 給定記憶體預算，找出最省時間的排程，也就是哪些 activation 要保留、哪些要刪掉之後重算。PureRotor 用動態規劃（C 寫的），PureRockmate 用 ILP（系統 CBC）。結果是一串 op：Compute(FWD)、Compute(BWD)、Delete(data / grad / base)。
4. 執行： 每個 op 編譯成一小段 Python 程式碼。
   - 前向時用 exec 依序執行，Delete 就是把張量的 .data 換成空張量。
   - autograd 要存的張量用 saved_tensors_hooks 攔截，交給 Rockmate 管理。
   - 反向時照排程重算、算梯度。

CPU 移植改了什麼： CUDA 的 stream、event、同步都改成不做事；RNG 改用 CPU 版；ILP 改用系統 CBC。另外修了兩個 bug：detach，和 del_base 刪錯對象。

patch 在 [`patches/rockmate-cpu.patch`](../patches/rockmate-cpu.patch)；量測結果見 [REPORT.md](../REPORT.md) §3、§4、§7、§8、§11.1。
