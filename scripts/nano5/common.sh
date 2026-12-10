# 國網 nano5：Slurm 工作共用的準備步驟（由 *.sbatch 用 source 載入，不要直接執行）
#   - 切到專案根目錄、設定 PATH / 執行緒數
#   - 把 CORe50 影像解壓到計算節點本機磁碟（十幾萬個小 PNG，從共享檔案系統讀會拖慢實驗），CORE50_ROOT 指過去
#   - 確認 GPU 和 CUDA 可用
# 可用環境變數：DATA_DIR（CORe50 位置，預設 data/core50）

cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/../..}"
mkdir -p logs
export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-8}}
export PYTHONUNBUFFERED=1

DATA_DIR=${DATA_DIR:-data/core50}
DATA_DIR=$(cd "$DATA_DIR" && pwd)

LOCAL=${TMPDIR:-/tmp}/core50-${SLURM_JOB_ID:-$$}
mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
echo "== $(date '+%F %T') 解壓 CORe50 到 $LOCAL =="
if [ -d "$DATA_DIR/core50_128x128" ] && [ ! -f "$DATA_DIR/core50_128x128.zip" ]; then
    cp -r "$DATA_DIR/core50_128x128" "$LOCAL/"          # 只有解壓後的資料夾
else
    # -DD：檔案時間設成現在。zip 裡的時間是 2017 年，保留的話節點的 /tmp 清理程式會把它們當成舊檔，
    # 在 job 跑到一半時刪掉（job 524885 在 03:0x 讀到一半 FileNotFoundError）
    unzip -q -DD "$DATA_DIR/core50_128x128.zip" -d "$LOCAL"
fi
ln -s "$DATA_DIR/filelists_NICv2" "$LOCAL/filelists_NICv2"
ln -s "$DATA_DIR/test_filelist_reduced.txt" "$LOCAL/test_filelist_reduced.txt"
export CORE50_ROOT=$LOCAL
df -h "$LOCAL" | tail -1

echo "== $(date '+%F %T') 環境 =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
uv run python -c "import torch; assert torch.cuda.is_available(), 'CUDA 不可用'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
