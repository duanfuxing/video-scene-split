#!/usr/bin/env bash
# 安装带 NVDEC/NVENC 的静态 ffmpeg 到 ./bin（不需要 root，不影响系统 ffmpeg）。
# 来源：BtbN/FFmpeg-Builds（GPL 静态版，Linux x86_64，含 cuda/nvdec/nvenc/libx264）。
# 下载顺序：FFMPEG_URL（若设置）→ 附加服务桶 miaobi-videos-services 里的同一份构建 → GitHub。
# 都下载不了时：在本机下载 tar.xz 上传，再用 FFMPEG_TARBALL=/path/to/ffmpeg.tar.xz 安装；
# 或用系统包管理器安装（apt-get install ffmpeg，版本 >= 4.4，但没有 NVENC）。
set -euo pipefail
cd "$(dirname "$0")/.."

ARCH=$(uname -m)
if [[ "$(uname -s)" != "Linux" || "$ARCH" != "x86_64" ]]; then
  echo "[ffmpeg] 静态版只提供 Linux x86_64，请用系统包管理器安装 ffmpeg（macOS: brew install ffmpeg）" >&2
  exit 1
fi

BASE=https://github.com/BtbN/FFmpeg-Builds/releases/download/latest
# 两份部署（GPU/CPU）请使用同一个构建，保证缩放结果完全一致。BtbN 只保留最近两个版本线，旧版本会下架。
# 桶里的包：GPU 机器上实际在用的构建（N-129746，2026-12-09），压缩包内为 ffmpeg-linux64-gpl/bin/{ffmpeg,ffprobe}
PACK=https://miaobi-videos-services.tos-cn-beijing.volces.com/transnet/packs/ffmpeg-N-129746-20261209-linux64-gpl.tar.xz
CANDIDATES=("${FFMPEG_URL:-}" "$PACK" "$BASE/ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz" "$BASE/ffmpeg-master-latest-linux64-gpl.tar.xz")
mkdir -p bin
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
ok=0
if [[ -n "${FFMPEG_TARBALL:-}" ]]; then
  # 离线安装：先在能访问 GitHub 的机器上下载 tar.xz，再上传到服务器
  cp "$FFMPEG_TARBALL" "$TMP/ffmpeg.tar.xz"; ok=1; CANDIDATES=()
fi
for URL in "${CANDIDATES[@]}"; do
  [[ -z "$URL" ]] && continue
  echo "[ffmpeg] 下载 $URL"
  if curl -fsSL --retry 2 --connect-timeout 20 --max-time 600 -o "$TMP/ffmpeg.tar.xz" "$URL"; then ok=1; break; fi
done
[[ "$ok" == "1" ]] || { echo "[ffmpeg] 下载失败" >&2; exit 1; }
tar -xJf "$TMP/ffmpeg.tar.xz" -C "$TMP"
DIR=$(find "$TMP" -maxdepth 2 -type d -name bin | head -1)
cp "$DIR/ffmpeg" "$DIR/ffprobe" bin/
chmod +x bin/ffmpeg bin/ffprobe
./bin/ffmpeg -hide_banner -version | head -1
echo "[ffmpeg] hwaccels: $(./bin/ffmpeg -hide_banner -hwaccels | tail -n +2 | tr '\n' ' ')"
echo "[ffmpeg] 已安装到 $(pwd)/bin"
