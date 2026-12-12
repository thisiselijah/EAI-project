#!/usr/bin/env bash
# 國網 nano5：M2 第 13 項「修正 MPS bug 後重跑 lr」
#   AutoFormer-S × ℓ 6 / 9 / 11 × lr 0.003 / 0.01 / 0.03，共 9 個完整 NICv2-391 實驗（src.cl，latent replay）。
#   Learn mode 用目前的預設（batch 64、buffer FP16、不合併；第 12 項）。lr 0.01 在 Mac 上跑過，
#   這裡也重跑，三個 lr 都在同一台機器上比較。
#
# 送出（在專案根目錄）：
#   sbatch scripts/nano5/lr_sweep.sbatch
#   CUTS="9 11" LRS="0.03" sbatch scripts/nano5/lr_sweep.sbatch      # 只跑部分組合
#   PARALLEL=1 sbatch scripts/nano5/lr_sweep.sbatch                  # 一次只跑一個
# 看狀態：squeue -u $USER      看輸出：tail -f logs/eai-lr-sweep-<jobid>.out
# 結果：output/cl/item13/<時間>_replay-l<ℓ>-lr<lr>-s<seed>-<pid>.json（每個實驗一個），各實驗的完整輸出在 logs/item13/
#
#SBATCH --account=ACD115221              # 計畫系統代號
#SBATCH --partition=normal               # H100，最長 48 h；試跑可以用 -p dev -t 2:00:00
#SBATCH --job-name=eai-lr-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1                # 幾個實驗共用一張 GPU（模型小，一張 H100 綽綽有餘）
#SBATCH --cpus-per-task=12               # 讀 PNG 靠 CPU；PARALLEL 個實驗平分
#SBATCH --mem=96G
#SBATCH --time=6:00:00                   # 估計 1 小時內，保守設定
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"   # 要在專案根目錄送出

CUTS=${CUTS:-"6 9 11"}
LRS=${LRS:-"0.003 0.01 0.03"}
PARALLEL=${PARALLEL:-3}       # 同時跑幾個實驗
SEED=${SEED:-0}
OUT=output/cl/item13
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-12} / PARALLEL > 0 ? ${SLURM_CPUS_PER_TASK:-12} / PARALLEL : 1 ))

# 共用準備：專案根目錄、CORe50 解壓到節點本機、檢查 CUDA（scripts/nano5/common.sh）
source scripts/nano5/common.sh
mkdir -p "$OUT" logs/item13

run_one() {  # $1 = ℓ、$2 = lr
    local log="logs/item13/S-l$1-lr$2-${SLURM_JOB_ID:-local}.log"
    echo "[$(date '+%T')] 開始 S-l$1 lr=$2（$log）"
    if uv run python -u -m src.cl --official S --cut "$1" --lr "$2" --seed "$SEED" --eval-every 30 \
            --device cuda --out-dir "$OUT" >"$log" 2>&1; then
        echo "[$(date '+%T')] 完成 S-l$1 lr=$2：$(grep -E '^final acc' "$log" | tail -1)"
    else
        echo "[$(date '+%T')] ✗ 失敗 S-l$1 lr=$2，看 $log"
    fi
}

echo "== $(date '+%F %T') 第 13 項：ℓ ∈ {$CUTS} × lr ∈ {$LRS}，同時 $PARALLEL 個，每個 $OMP_NUM_THREADS 執行緒 =="
for cut in $CUTS; do
    for lr in $LRS; do
        while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do sleep 10; done   # 等到有空位（不用 wait -n：舊版 bash 沒有）
        run_one "$cut" "$lr" &
    done
done
wait

echo "== $(date '+%F %T') 全部完成 =="
echo "結果在 $OUT/，傳回自己電腦："
echo "  rsync -av -e 'ssh' <主機帳號>@nano5.nchc.org.tw:$(pwd)/$OUT/ output/cl/item13_nano5/"
