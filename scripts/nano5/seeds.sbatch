#!/usr/bin/env bash
# 國網 nano5：多個 seed 的完整 NICv2-391 實驗（src.seeds），確認 NAS 選出的子網路比官方 / 隨機好多少
#
# 送出（在專案根目錄）：
#   mkdir -p logs && DATA_DIR=data/core50 sbatch scripts/nano5/seeds.sbatch
#     預設：nas-p0、nas-p2、nas-p12、T-l11、rand1-S-l11 × seed 0 1 2（seed 0 沿用 output/proxy/full/ 的結果）
#   改候選或 seed：額外參數直接傳給 src.seeds，例如
#     DATA_DIR=data/core50 sbatch scripts/nano5/seeds.sbatch --names nas-p12 T-l11 --seeds 0 1 2 3 4
#   完整測試集重算（44972 張，所有 seed 都重跑）+ SLDA 對照組：
#     DATA_DIR=data/core50 sbatch scripts/nano5/seeds.sbatch --full-test --slda S
#     15 個完整實驗 + 1 個 SLDA；每次多讀約 4.5 萬張測試影像，估計 1–2 小時
# 看狀態：squeue -u $USER      看輸出：tail -n 30 logs/eai-seeds-<jobid>.out
# 結果：output/seeds/（每個 seed 一個 JSON、summary_<時間>.json）；中斷後重新送出會跳過做完的
#
# 預設 10 個完整實驗（5 個候選 × 2 個新 seed），H100 上 tiny 約 1–2 分、small 約 2–4 分，估計 20–40 分。
#
#SBATCH --account=ACD115221
#SBATCH --partition=normal
#SBATCH --job-name=eai-seeds
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=4:00:00                   # 估計 20–40 分，保守設定
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/nano5/common.sh

echo "== $(date '+%F %T') 多 seed 完整實驗（device=cuda）：$* =="
uv run python -u -m src.seeds --device cuda "$@" 2>&1 | grep --line-buffered -v load_state_dict

echo "== $(date '+%F %T') 完成 =="
echo "結果在 output/seeds/，傳回 Mac（在 Mac 上執行）："
echo "  scp -r -P 2222 <主機帳號>@nano5.nchc.org.tw:EAI-project/output/seeds output/seeds_nano5"
