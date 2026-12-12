#!/usr/bin/env bash
# 國網 nano5：M2 第 15 項「改進代理」——換幾種代理設定，各算一次和完整實驗的排名相關（τ）
#
# 前提：output/proxy/full/ 已有 11 個候選的完整結果（validate_proxy.sbatch 跑過；這裡不跑完整實驗）
# 送出（在專案根目錄）：
#   mkdir -p logs && DATA_DIR=data/core50 sbatch scripts/nano5/proxy_sweep.sbatch
#   只跑部分設定：CONFIGS="seed2 init100" DATA_DIR=data/core50 sbatch scripts/nano5/proxy_sweep.sbatch
# 看狀態：squeue -u $USER      看輸出：tail -n 40 logs/eai-proxy-sweep-<jobid>.out
# 結果：每個設定一個 output/proxy/validation_<時間>.json（args 裡有設定）；最後印一張摘要表
#
#SBATCH --account=ACD115221
#SBATCH --partition=normal
#SBATCH --job-name=eai-proxy-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00                   # 估計 15–30 分
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source scripts/nano5/common.sh

# 設定名稱 → validate_proxy 的參數（base 是目前的代理：20 批、第 0 批 25%、1 個 seed）
declare -A ARGS=(
    [base]="--proxy-batches 20"
    [seed2]="--proxy-batches 20 --proxy-seeds 0 1"
    [seed3]="--proxy-batches 20 --proxy-seeds 0 1 2"
    [init100]="--proxy-batches 20 --proxy-init-keep 1.0"
    [b30]="--proxy-batches 30"
    [b40]="--proxy-batches 40"
    [combo]="--proxy-batches 40 --proxy-init-keep 1.0 --proxy-seeds 0 1"
)
CONFIGS=${CONFIGS:-"base seed2 seed3 init100 b30 b40 combo"}
SUMMARY=logs/proxy-sweep-${SLURM_JOB_ID:-local}.txt
: > "$SUMMARY"

for c in $CONFIGS; do
    echo "== $(date '+%F %T') 代理設定 $c：${ARGS[$c]} =="
    # shellcheck disable=SC2086
    uv run python -u -m src.validate_proxy --stage proxy --device cuda ${ARGS[$c]} 2>&1 \
        | grep --line-buffered -v load_state_dict | tee "logs/proxy-sweep-$c-${SLURM_JOB_ID:-local}.log"
    {
        echo "[$c] ${ARGS[$c]}"
        grep -E "Kendall|代理總時間" "logs/proxy-sweep-$c-${SLURM_JOB_ID:-local}.log" | sed 's/^/    /' || true
    } >> "$SUMMARY"
done

echo
echo "== $(date '+%F %T') 摘要（也存在 $SUMMARY）=="
cat "$SUMMARY"
