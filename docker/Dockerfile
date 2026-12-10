# 镜头检测服务镜像（可选部署方式；主方式是源码 + venv，见 README）
#
#   docker build -f docker/Dockerfile --build-arg VARIANT=cpu -t video-scene-split:cpu .
#   docker build -f docker/Dockerfile --build-arg VARIANT=gpu -t video-scene-split:gpu .
#
# GPU 镜像不需要 CUDA 基础镜像：onnxruntime-gpu[cuda,cudnn] 通过 pip 自带 CUDA/cuDNN 运行库，
# 显卡驱动由宿主机的 NVIDIA Container Toolkit 注入（需驱动 >= 580，支持 CUDA 13）。
# 构建机访问不了 GitHub 时，把 ffmpeg 静态包放到 docker/ffmpeg.tar.xz 再构建（与源码部署用同一个包）。
FROM python:3.12-slim

ARG VARIANT=cpu
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG FFMPEG_URL=https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-n8.1-latest-linux64-gpl-8.1.tar.xz

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends curl xz-utils ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY docker/ /tmp/docker/
RUN set -eux; \
    if [ -f /tmp/docker/ffmpeg.tar.xz ]; then cp /tmp/docker/ffmpeg.tar.xz /tmp/ff.tar.xz; \
    else curl -fsSL --retry 3 -o /tmp/ff.tar.xz "$FFMPEG_URL"; fi; \
    mkdir /tmp/ff && tar -xJf /tmp/ff.tar.xz -C /tmp/ff --strip-components=1; \
    cp /tmp/ff/bin/ffmpeg /tmp/ff/bin/ffprobe /usr/local/bin/; \
    rm -rf /tmp/ff /tmp/ff.tar.xz /tmp/docker; \
    ffmpeg -hide_banner -version | head -1

COPY requirements/ requirements/
RUN pip install -i "$PIP_INDEX_URL" -r requirements/${VARIANT}.txt

COPY transnet_shots/ transnet_shots/
COPY service/ service/
COPY models/transnetv2.onnx models/transnetv2.pth models/

ENV TRANSNET_HOST=0.0.0.0 \
    TRANSNET_PORT=6006 \
    TRANSNET_WORK_DIR=/data/work \
    TRANSNET_LOG_DIR=/data/logs \
    NVIDIA_DRIVER_CAPABILITIES=compute,video,utility
VOLUME ["/data"]
EXPOSE 6006
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD curl -fs http://127.0.0.1:6006/healthz || exit 1
CMD ["python", "-m", "service.app"]
