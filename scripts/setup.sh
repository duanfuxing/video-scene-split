#!/usr/bin/env bash
# 一键部署（源码 + venv，不需要 Docker）。
#
#   bash scripts/setup.sh            # 自动判断 CPU / GPU
#   MODE=cpu bash scripts/setup.sh   # 强制 CPU 版依赖
#   MODE=gpu bash scripts/setup.sh   # 强制 GPU 版依赖
#
# 可选环境变量：
#   PYTHON=python3.12        用哪个 Python 建 venv（3.10 ~ 3.12）
#   VENV_DIR=.venv           venv 目录
#   WITH_TORCH=0|1           是否安装 PyTorch 后端（默认 0；GPU 机器上若系统已有 torch 可设 SYSTEM_SITE=1 复用）
#   SYSTEM_SITE=0|1          venv 是否继承系统 site-packages（AutoDL 镜像自带 torch 时可复用，省去下载）
#   PIP_INDEX_URL=...        pip 镜像源（AutoDL 默认已配置阿里云镜像）
#   SKIP_FFMPEG=1            不自动安装 ffmpeg
#   FFMPEG_TARBALL=...       服务器访问不了 GitHub 时，用本地上传的 ffmpeg 静态包安装
#   GPU_REQ=gpu-cuda12       强制使用面向 CUDA 12 的依赖（默认按驱动版本自动选择）
#   NO_CONSTRAINTS=1         不使用 requirements/constraints.txt 的版本锁定
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

# locale 无效时（例如 SSH 客户端带来系统里不存在的 LC_ALL=en_US.UTF-8），conda Python 加载 readline 会段错误
# （pip 新版本和 pytest 都会加载）。改用所有系统都有的 C.UTF-8。
if ! locale >/dev/null 2>&1 || locale 2>&1 | grep -q "Cannot set"; then
  export LC_ALL=C.UTF-8 LANG=C.UTF-8
fi

PY=${PYTHON:-}
if [[ -z "$PY" ]]; then
  for c in python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1; then PY=$c; break; fi
  done
fi
[[ -z "$PY" ]] && { echo "找不到 python3" >&2; exit 1; }
PYV=$($PY -c 'import sys; print("%d.%d" % sys.version_info[:2])')
case "$PYV" in 3.10|3.11|3.12) ;; *) echo "需要 Python 3.10 ~ 3.12，当前 $PY 是 $PYV" >&2; exit 1;; esac

MODE=${MODE:-auto}
if [[ "$MODE" == "auto" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then MODE=gpu; else MODE=cpu; fi
fi
echo "[setup] Python $PYV ($PY)，依赖模式：$MODE"
if [[ "$MODE" == "gpu" ]]; then
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
fi

VENV=${VENV_DIR:-.venv}
if [[ ! -x "$VENV/bin/python" ]]; then
  ARGS=()
  [[ "${SYSTEM_SITE:-0}" == "1" ]] && ARGS+=(--system-site-packages)
  $PY -m venv "${ARGS[@]}" "$VENV"
fi
PIP="$VENV/bin/python -m pip"
# 使用 Python 自带的 pip（3.12 为 24.0）即可安装全部依赖，不升级 pip。
REQ=$MODE
[[ "$MODE" == "gpu" && -n "${GPU_REQ:-}" ]] && REQ=$GPU_REQ
if [[ "$MODE" == "gpu" && -z "${GPU_REQ:-}" ]]; then
  # 驱动 < 580 不支持 CUDA 13，自动改用面向 CUDA 12 的 onnxruntime-gpu
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | cut -d. -f1)
  if [[ -n "$DRV" && "$DRV" -lt 580 ]]; then REQ=gpu-cuda12; echo "[setup] 驱动 $DRV < 580，使用 requirements/gpu-cuda12.txt"; fi
fi
# 驱动 < 580 时不能用锁定的 onnxruntime-gpu 1.32（CUDA 13），不带版本锁定
CONS=(-c requirements/constraints.txt)
[[ "$REQ" == "gpu-cuda12" || "${NO_CONSTRAINTS:-0}" == "1" ]] && CONS=()
$PIP install -r "requirements/$REQ.txt" "${CONS[@]}"

if [[ "${WITH_TORCH:-0}" == "1" ]]; then
  if [[ "$MODE" == "gpu" ]]; then
    $PIP install "torch>=2.1"
  else
    $PIP install "torch>=2.1" --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
  fi
fi

# ffmpeg：需要 >= 4.4；GPU 模式下希望支持 -hwaccel cuda（NVDEC）和 h264_nvenc
need_ff=0
FF=$(command -v ffmpeg || true)
[[ -x bin/ffmpeg ]] && FF=bin/ffmpeg
if [[ -z "$FF" ]]; then
  need_ff=1
elif [[ "$MODE" == "gpu" ]] && ! "$FF" -hide_banner -hwaccels 2>/dev/null | grep -qw cuda; then
  need_ff=1
fi
if [[ "$need_ff" == "1" && "${SKIP_FFMPEG:-0}" != "1" ]]; then
  bash scripts/install_ffmpeg.sh || {
    echo "[setup] 静态 ffmpeg 下载失败，尝试 apt-get 安装" >&2
    if command -v apt-get >/dev/null 2>&1; then
      (apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg) || true
    fi
  }
fi

[[ -f .env ]] || cp deploy/env.example .env
echo "[setup] 自检（加载模型、选择设备）..."
[[ -x bin/ffmpeg ]] && export TRANSNET_FFMPEG="$ROOT/bin/ffmpeg"
"$VENV/bin/python" -m transnet_shots.selfcheck
echo "[setup] 完成。启动服务：bash scripts/start.sh"
