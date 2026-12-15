#!/usr/bin/env bash
# 國網 nano5：NAS——演化搜尋 + CORe50 代理準確率（時間用樹莓派 block 查找表；--remat-time rockmate 用 Pi 實測的 Rockmate 倍率）
#
# 送出（在專案根目錄）：
#   mkdir -p logs && DATA_DIR=data/core50 sbatch scripts/nano5/nas.sbatch
#   改搜尋設定：額外參數直接傳給 src.nas，例如
#     DATA_DIR=data/core50 sbatch scripts/nano5/nas.sbatch --generations 3 --population 20
# 看狀態：squeue -u $USER      看輸出：tail -n 40 logs/eai-nas-<jobid>.out（每一代印一行）
# 結果：output/nas/<時間>.json（top-k、Pareto 前緣、所有評估過的候選）；給 --out-dir 就存到那裡
#
# 預設 20 代 × 50 個，約 1050 個可行候選要跑代理（H100 上平均約 5 s／個），估計 1–2 小時。
# 每個代理結果算完就寫進 output/proxy/results.jsonl；工作中斷後重新送出，算過的候選直接讀快取。
#
#SBATCH --account=ACD115221
#SBATCH --partition=normal
#SBATCH --job-name=eai-nas
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=6:00:00                   # 估計 1–2 小時，保守設定
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/nano5/common.sh

echo "== $(date '+%F %T') NAS 試跑（device=cuda）：$* =="
uv run python -u -m src.nas --device cuda "$@" 2>&1 | grep --line-buffered -v load_state_dict

# 結果目錄：跟著 --out-dir（沒給就是 src.nas 的預設 output/nas）
OUT=output/nas
set -- "$@" ""                            # 尾端墊一個空字串，--out-dir 在最後也不會出錯
while [ $# -gt 1 ]; do
  case "$1" in
    --out-dir=*) OUT="${1#--out-dir=}" ;;
    --out-dir) OUT="${2:-$OUT}" ;;
  esac
  shift
done
OUT="${OUT%/}"
DEST=output/                              # Mac 上的目的地；預設的 output/nas 改名，免得和 Mac 本機的結果混在一起
[ "$OUT" = output/nas ] && DEST=output/nas_nano5

echo "== $(date '+%F %T') 完成 =="
echo "結果在 $OUT/，傳回 Mac（在 Mac 上執行）："
echo "  scp -r -P 2222 <主機帳號>@nano5.nchc.org.tw:EAI-project/$OUT $DEST"
