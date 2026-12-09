#!/usr/bin/env bash
# 國網 nano5：第 8 項「驗證代理準確率」（代理分數 + 完整 NICv2-391 實驗 + 排名相關報告）
#
# 送出（在專案根目錄）：
#   sbatch scripts/nano5/validate_proxy.sbatch                       # 11 個候選全部
#   sbatch scripts/nano5/validate_proxy.sbatch --only B-l6 B-l9      # 額外參數直接傳給 src.validate_proxy
#   DATA_DIR=/path/to/core50 sbatch scripts/nano5/validate_proxy.sbatch
# 看狀態：squeue -u $USER      看輸出：tail -f logs/validate_proxy-<jobid>.out
#
# 已經完成的候選會存在 output/proxy/，工作被中斷或超時，重新送出會自動跳過做完的部分。
#
# ---- 依照你們的國網計畫修改 ----
#SBATCH --account=CHANGE_ME              # 計畫代號（iService 上的計畫 ID）
#SBATCH --partition=CHANGE_ME            # GPU partition 名稱（sinfo 查）
# --------------------------------
#SBATCH --job-name=eai-validate-proxy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1                # 一張 GPU 就夠；程式只用一張
#SBATCH --cpus-per-task=8                # 讀 PNG 和解碼主要吃 CPU
#SBATCH --mem=64G
#SBATCH --time=12:00:00                  # 11 個候選估計遠低於這個時間，保守設定
#SBATCH --output=logs/%x-%j.out
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
mkdir -p logs
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTHONUNBUFFERED=1

DATA_DIR=${DATA_DIR:-data/core50}
DATA_DIR=$(cd "$DATA_DIR" && pwd)

# CORe50 影像解壓到節點本機磁碟（十幾萬個小 PNG，從共享檔案系統讀會拖慢整個實驗）
LOCAL=${TMPDIR:-/tmp}/core50-$SLURM_JOB_ID
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
echo "== $(date '+%F %T') 解壓 CORe50 到 $LOCAL =="
if [ -d "$DATA_DIR/core50_128x128" ] && [ ! -f "$DATA_DIR/core50_128x128.zip" ]; then
    cp -r "$DATA_DIR/core50_128x128" "$LOCAL/"          # 只有解壓後的資料夾
else
    unzip -q "$DATA_DIR/core50_128x128.zip" -d "$LOCAL"
fi
ln -s "$DATA_DIR/filelists_NICv2" "$LOCAL/filelists_NICv2"
ln -s "$DATA_DIR/test_filelist_reduced.txt" "$LOCAL/test_filelist_reduced.txt"
export CORE50_ROOT=$LOCAL
df -h "$LOCAL" | tail -1

echo "== $(date '+%F %T') 環境 =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA 不可用'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

echo "== $(date '+%F %T') 驗證代理（device=cuda）=="
uv run python -u -m src.validate_proxy --stage all --device cuda "$@" 2>&1 | grep --line-buffered -v load_state_dict

echo "== $(date '+%F %T') 完成 =="
echo "結果在 output/proxy/（results.jsonl、full/*.json、validation_*.json），傳回自己電腦："
echo "  rsync -av <帳號>@<nano5 登入節點>:$(pwd)/output/proxy/ output/proxy_nano5/"
