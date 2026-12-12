"""
measured_cost.py：論文式的成本模型：每個候選都在目標裝置上直接訓練、量測，不查表。

對應 base paper Algorithm 1：
  "Train the subnet with arbitrary data; Record memory usage; Record training time"
  記憶體超過預算就用 Rockmate 求 remat 排程（"We employ Rockmate as our rematerialization solver"），
  再重新記錄記憶體和時間。

和 src/nas.py 的 AnalyticCost（查表 + 記憶體公式）實作同一個 CostModel 介面，
可以直接換進 Evaluator：

  from src.nas import Evaluator
  from src.measured_cost import MeasuredCost
  ev = Evaluator(MeasuredCost(), accuracy, budget_bytes=1 * GiB)

用途：
  - 驗收查表版成本模型：同一批子網路用兩種方式算，報告誤差和 Kendall τ（REPORT.md §9）。
  - 最終候選（Pareto 前緣上的前幾名）一律用這個量，報告用實測值。
  - 樹莓派上每個候選要幾分鐘（需要 remat 時再加 Rockmate 建構和求解），
    不適合搜尋時評估上千個候選；搜尋用 AnalyticCost。

目前只有介面：cost() / remat() 還沒實作。step_budget() 已實作，learn_rockmate.py 會用到。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.nas import Cost, Genome, LearnMode

MiB = 2**20
GiB = 2**30


def step_budget(g: Genome, total_bytes: int, memory=None, reserve_bytes: int = 0) -> int:
    """
    整個 process 的預算（例如 1 GiB）扣掉訓練步以外的常駐記憶體之後，一次訓練步能用的峰值（bytes）。
    這就是交給 Rockmate 的預算。

    用 utils.memory.MemoryModel 的分項（runtime、凍結段權重、可訓練段參數 / 梯度 / momentum、
    buffer、Learn mode 資料），fragmentation = frag_a + frag_b × 訓練步峰值，所以
      total = 其他 + reserve + 峰值 + frag_a + frag_b × 峰值
      →  峰值 = (total − 其他 − reserve − frag_a) / (1 + frag_b)
    reserve_bytes：記憶體公式沒算到的常駐記憶體，主要是 Rockmate 載入後的計算圖和排程
    （Python 物件，AutoFormer-S ℓ=9 約 62 MiB、ℓ=6 約 76–90 MiB；REPORT.md §8）。
    回傳負值或很小的值代表不做 remat 以外的事就放不下。
    """
    if memory is None:
        from utils.memory import MemoryModel

        memory = MemoryModel()
    bd = memory.breakdown(g, 0)
    rest = sum(v for k, v in bd.items() if k not in ("step_peak", "fragmentation"))
    return int((total_bytes - rest - reserve_bytes - memory.frag_a) / (1 + memory.frag_b))


@dataclass
class MeasuredCost:
    """
    每個候選在目標裝置上直接量（CostModel 介面）。

    每次量測都在獨立的子 process 裡做，量完讀 /proc/self/status 的 VmHWM，
    才是整個 process 的峰值 RSS（和 1 GB cgroup 看的是同一個量）。
    子 process 照 Learn mode 配置（和 utils.memory._child 相同）：
      凍結段權重、可訓練段 + SGD（momentum）、replay buffer、一次 Learn mode 的資料，
      跑 steps 步訓練，權重和資料都用隨機值（"arbitrary data"）。
    """

    learn: LearnMode = LearnMode()
    steps: int = 3  # 計時的訓練步數（另外先跑 warmup 步）
    warmup: int = 1
    solver: str = "rotor"  # Rockmate 的求解器："rotor"（PureRotor）或 "rockmate"（PureRockmate）
    cache_dir: Optional[str] = "outputs/remat_cache"  # Rockmate 排程快取（見 utils.remat._rockmate）
    threads: int = 4
    memory: object = None  # utils.memory.MemoryModel，只用來把整個 process 的預算換算成每步預算

    def cost(self, g: Genome) -> Cost:
        """
        不做 remat，直接量：
          memory_bytes        子 process 的 VmHWM
          train_s             每個訓練步（batch = learn.batch）的平均時間
          frozen_s_per_image  凍結段前向（Learn mode 的新影格）每張影像的時間
        """
        raise NotImplementedError("MeasuredCost.cost：論文式直接量測，介面已定，還沒實作")

    def remat(self, g: Genome, budget_bytes: int) -> Optional[Cost]:
        """
        用 Rockmate 壓進 budget_bytes（整個 process 的預算）之後再量：
          1. 每步預算 = step_budget(g, budget_bytes, self.memory, reserve_bytes=Rockmate 的常駐記憶體)；
             Rockmate 的常駐記憶體要排程建好、載入後才量得到，作法見 utils/learn_rockmate.py 的迭代
          2. 在子 process 裡建 Rockmate 排程（utils.remat._rockmate，靜態檢查排程、存快取）；
             找不到排程就回傳 None
          3. 用排程跑 Learn mode，量 VmHWM 和每步時間；VmHWM 超過 budget_bytes 也回傳 None
        Cost.remat 記錄：{"method": "rockmate", "solver", "step_budget", "simulated_peak", "n_recomputed"}
        """
        raise NotImplementedError("MeasuredCost.remat：論文式直接量測（Rockmate），介面已定，還沒實作")
