#!/usr/bin/env bash
# 國網 nano5：第 8 項「驗證代理準確率」（代理分數 + 完整 NICv2-391 實驗 + 排名相關報告）
#
# 送出（在專案根目錄）：
#   sbatch scripts/nano5/validate_proxy.sbatch                       # 11 個候選全部
#   sbatch scripts/nano5/validate_proxy.sbatch --only B-l6 B-l9      # 額外參數直接傳給 src.validate_proxy
#   sbatch scripts/nano5/validate_proxy.sbatch --from-nas output/nas/<時間>.json [--nas-top 15]   # 加上 NAS 的 Pareto 前緣（nas-p0…）和前 N 名（nas-t0…）
#   DATA_DIR=/path/to/core50 sbatch scripts/nano5/validate_proxy.sbatch
# 看狀態：squeue -u $USER      看輸出：tail -f logs/validate_proxy-<jobid>.out
#
# 已經完成的候選會存在 output/proxy/，工作被中斷或超時，重新送出會自動跳過做完的部分。
#
# ---- 依照你們的國網計畫修改 ----
#SBATCH --account=ACD115221              # 計畫系統代號（iService 我的計畫：AI 運算服務，含晶創25、26）
#SBATCH --partition=normal               # H100，單一 job 最長 48 h（官方工作區清單，2026/07/01）
#   其他選擇：dev（H100，最長 2 h，適合先試跑）、normal2（H200，48 h）、4nodes（跨節點，不需要）
#   試跑：sbatch -p dev -t 1:00:00 scripts/nano5/validate_proxy.sbatch --only T-l11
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
cd "${SLURM_SUBMIT_DIR:-.}"   # 要在專案根目錄送出

# 共用準備：專案根目錄、CORe50 解壓到節點本機、檢查 CUDA（scripts/nano5/common.sh）
source scripts/nano5/common.sh

echo "== $(date '+%F %T') 驗證代理（device=cuda）=="
uv run python -u -m src.validate_proxy --stage all --device cuda "$@" 2>&1 | grep --line-buffered -v load_state_dict

echo "== $(date '+%F %T') 完成 =="
echo "結果在 output/proxy/（results.jsonl、full/*.json、validation_*.json），傳回自己電腦："
echo "  在 Mac 上：scp -r -P 2222 <主機帳號>@nano5.nchc.org.tw:EAI-project/output/proxy output/proxy_nano5（port 2222 只能 sftp / scp）"
