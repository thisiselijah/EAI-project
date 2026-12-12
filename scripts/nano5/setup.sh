#!/usr/bin/env bash
# 國網 nano5：在「登入節點」建好環境、資料和權重（只需要跑一次）
#   cd EAI-project && bash scripts/nano5/setup.sh
#
# 會做的事：
#   1. 安裝 uv（如果還沒有），uv sync 建 .venv（torch 2.7.1，Linux x86_64 從 PyPI 拿到的是 CUDA 版）
#   2. 下載 CORe50 到 $DATA_DIR（預設 data/core50）；zip 保留，計算節點會把它解壓到本機磁碟
#   3. 三個 supernet 權重：weights/ 沒有就從 AutoFormer 官方 model zoo 下載，並用 sha256 檢查（和 Mac 上用的檔案相同）
#
# 可用環境變數：
#   DATA_DIR       CORe50 放哪裡（預設 data/core50；/home 和 /work 各有 100 GB，放家目錄就夠）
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
# Cream：utils/subnet_split.py 用 Cream/AutoFormer 的模型程式碼載入 supernet（必要）
git submodule update --init Cream
# rockmate：pyproject 的 [tool.uv.sources] 指向它；沒拉下來的話 uv 解析時可能會找不到路徑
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
mkdir -p weights
ZOO=https://github.com/silent-chen/AutoFormer-model-zoo/releases/download/v1.0
declare -A SHA=(
    [tiny]=e138012c6dcd66c41d179979762da6f20954e45a048cff707564cd61c3687425
    [small]=3489796ec5ec067627f8b3b8dc09e3aa1cfd49ee64c4f4f6c541e858b2b6596e
    [base]=2247f7872316166ffe260dbba67154dc06fb422256366b90953c71876caad0ac
)
for n in tiny small base; do
    f=weights/supernet-$n.pth
    [ -f "$f" ] || [ -f "../$f" ] || curl -L --fail -o "$f" "$ZOO/supernet-$n.pth"
    [ -f "$f" ] || f="../$f"
    if [ "$(sha256sum "$f" | cut -d' ' -f1)" = "${SHA[$n]}" ]; then
        echo "✓ $f"
    else
        echo "✗ $f 的 sha256 和 Mac 上用的不同（下載不完整？刪掉再跑一次）"; exit 1
    fi
done

echo
echo "環境完成。送出工作（在專案根目錄；account / partition 已寫在 .sbatch 裡）："
echo "  DATA_DIR=$DATA_DIR sbatch scripts/nano5/lr_sweep.sbatch        # 第 13 項"
echo "  DATA_DIR=$DATA_DIR sbatch scripts/nano5/validate_proxy.sbatch  # 第 8 項"
