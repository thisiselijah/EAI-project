#!/usr/bin/env bash
# 國網 nano5：在「登入節點」建好環境、資料和權重（只需要跑一次）
#   cd EAI-project && bash scripts/nano5/setup.sh
#
# 會做的事：
#   1. 安裝 uv（如果還沒有），uv sync 建 .venv（torch 2.7.1，Linux x86_64 從 PyPI 拿到的是 CUDA 版）
#   2. 下載 CORe50 到 $DATA_DIR（預設 data/core50）；zip 保留，計算節點會把它解壓到本機磁碟
#   3. 檢查 weights/ 裡三個 supernet 的權重
#
# 可用環境變數：
#   DATA_DIR       CORe50 放哪裡（建議放專案空間，不要放家目錄，家目錄通常有容量限制）
#   UV_CACHE_DIR   uv 的下載快取（同上，預設 ~/.cache/uv）
#   SKIP_DOWNLOAD=1  資料已經用 scp / rsync 傳上來了，不要重新下載
set -euo pipefail

cd "$(dirname "$0")/../.."
DATA_DIR=${DATA_DIR:-data/core50}
mkdir -p logs  # sbatch 的 --output=logs/... 需要資料夾事先存在

echo "== 1/3 Python 環境 =="
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
# pyproject 的 [tool.uv.sources] 指向 rockmate 子模組；沒拉下來的話 uv 解析時可能會找不到路徑
git submodule update --init rockmate || echo "（rockmate 子模組拉不下來，uv sync 若報錯再處理）"
uv sync
uv run python -c "import torch; print('torch', torch.__version__, '| CUDA build', torch.version.cuda)"
# 登入節點通常沒有 GPU，這裡看到 cuda.is_available() = False 是正常的；GPU 在 sbatch 的工作裡才看得到

echo "== 2/3 CORe50 → $DATA_DIR =="
mkdir -p "$DATA_DIR"
if [ "${SKIP_DOWNLOAD:-0}" != 1 ]; then
    (
        cd "$DATA_DIR"
        # 影像 zip 約 5.5 GB：計算節點會解壓到本機磁碟，這裡不解壓（共享檔案系統放十幾萬個小檔很慢）
        [ -f core50_128x128.zip ] || curl -LO http://bias.csr.unibo.it/maltoni/download/core50/core50_128x128.zip
        [ -f batches_filelists_NICv2.zip ] || curl -LO https://vlomonaco.github.io/core50/data/batches_filelists_NICv2.zip
        [ -d filelists_NICv2 ] || unzip -q batches_filelists_NICv2.zip -d filelists_NICv2
        [ -f test_filelist_reduced.txt ] || curl -LO https://vlomonaco.github.io/core50/data/test_filelist_reduced.txt
    )
fi
for f in core50_128x128.zip filelists_NICv2/NIC_v2_391/run0 test_filelist_reduced.txt; do
    [ -e "$DATA_DIR/$f" ] || { echo "✗ 缺 $DATA_DIR/$f"; exit 1; }
done
echo "✓ CORe50 齊全"

echo "== 3/3 supernet 權重 =="
missing=0
for n in tiny small base; do
    if [ -f "weights/supernet-$n.pth" ] || [ -f "../weights/supernet-$n.pth" ]; then
        echo "✓ supernet-$n.pth"
    else
        echo "✗ 缺 weights/supernet-$n.pth"; missing=1
    fi
done
if [ "$missing" = 1 ]; then
    echo "  權重不在 git 裡，從自己電腦傳上來，例如："
    echo "  scp ~/Desktop/EAI/weights/supernet-*.pth <帳號>@<nano5 登入節點>:$(pwd)/weights/"
    exit 1
fi

echo
echo "環境完成。送出工作（先改好 scripts/nano5/validate_proxy.sbatch 裡的 --account / --partition）："
echo "  DATA_DIR=$DATA_DIR sbatch scripts/nano5/validate_proxy.sbatch"
