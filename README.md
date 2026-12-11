# video-scene-split：TransNet V2 镜头切换检测服务

基于 [TransNet V2](https://arxiv.org/abs/2008.04838) 的镜头切换检测。输出**精确到帧、以毫秒表示**的镜头边界和转场范围（硬切 / 渐变），可选按镜头抽帧、按镜头切出视频文件。

- 检测核心 `transnet_shots` 是独立的 Python 包，不依赖 Web 框架，可以直接 `import` 使用；
- HTTP 服务 `service`（FastAPI + uvicorn）：启动时加载一次模型并自动选择设备，限制并发、其余排队，超时真正生效；
- 同时支持 CPU 和 NVIDIA GPU：有 GPU 时启动阶段实测 CPU/GPU 速度，自动选更快的；
- 推理用 ONNX Runtime（默认）或 PyTorch，逐帧概率与原 TF 版误差 < 1e-6；
- 视频只解码一次，每帧时间取实际显示时间戳（pts），可变帧率视频的边界也准确。

> 原 Flask 接口 `/api/v1/scene-detection/process` 已删除，由下文的 `/v1/shots`、`/v1/split` 等接口替代。

## 目录

```
transnet_shots/      检测核心（decode 解码 / backends 推理 / postprocess 切点与转场 / frames 抽帧 / split 切文件）
service/             HTTP 服务
models/              transnetv2.onnx、transnetv2.pth（由 TF 权重转换）；tf-saved-model/（原 TF 权重，仅转换与对比用）
scripts/             setup.sh（一键部署）、start.sh / stop.sh、install_ffmpeg.sh
deploy/              env.example（GPU 实例配置）、env.cpu-server.example（CPU 机器配置）、supervisor.conf
docker/              Dockerfile（CPU / GPU 两种镜像）；docker-compose.yml 在根目录
tools/               权重转换、TF 一致性对比、测速、测试视频生成与评估、两种部署输出对比
tests/               pytest
training/、configs/  原论文训练代码（未改动）
```

## 输出说明

```json
{
  "duration_ms": 48900, "frame_count": 1467, "fps_mode": "cfr", "avg_fps": 30.0, "width": 720, "height": 1280,
  "shots": [
    {"index": 0, "start_ms": 0,    "end_ms": 3067, "start_frame": 0,  "end_frame": 91},
    {"index": 1, "start_ms": 3067, "end_ms": 5500, "start_frame": 92, "end_frame": 164}
  ],
  "transitions": [
    {"index": 0, "kind": "gradual", "start_ms": 2900, "end_ms": 3333, "start_frame": 87, "end_frame": 99, "score": 0.9671},
    {"index": 1, "kind": "cut",     "start_ms": 5500, "end_ms": 5500, "start_frame": 165, "end_frame": 165, "score": 0.9898}
  ],
  "device": {"inference": "cuda", "decode": "cpu"}, "backend": "onnxruntime", "model": "transnetv2",
  "timing_ms": {"download": 75.8, "queue": 0.0, "detect": 2262, "decode": 2007.8, "inference": 244.1},
  "elapsed_ms": 990, "request_id": "..."
}
```

约定：

| 项 | 说明 |
|---|---|
| 帧号 | 从 0 开始，按解码顺序（不补帧、不丢帧）；`end_frame` 包含该帧 |
| 时间 | 帧 k 的开始时间 = 该帧实际 pts（毫秒，以文件起点为 0，与播放器和 `ffmpeg -ss` 一致）；结束时间 = 下一帧 pts（最后一帧为视频结束时间） |
| 区间 | 镜头和转场都是 `[start_ms, end_ms)` 左闭右开 |
| 镜头 | **首尾相接**，每一帧都属于某个镜头；分界在模型给出的转场中点（硬切即新镜头第一帧） |
| 硬切 `cut` | `start_frame = end_frame = 新镜头第一帧`，`start_ms = end_ms = 该帧时间` |
| 渐变 `gradual` | `start_frame..end_frame` 为混合画面所在的帧（叠化、淡入淡出、黑场过渡等），时间为其覆盖范围 |
| `score` | 模型单帧输出在切点处的概率 |
| `fps_mode` | `cfr` 恒定帧率 / `vfr` 可变帧率（帧间隔波动超过 2%） |
| `width`/`height` | 显示尺寸（已考虑旋转） |

判定规则：模型单帧输出 > `threshold`（默认 0.5，与官方一致）的连续帧视为一次转场；在其峰值附近取 many_hot 输出 > `many_threshold`（默认 0.5）的连续帧作为转场范围，其中混合帧数 ≥ `min_gradual_frames`（默认 3）判为渐变，否则为硬切。

## Python 库用法

```python
from transnet_shots import detect, detect_with_frames, ShotDetector, FrameOptions

r = detect("video.mp4")                  # 首次调用时加载模型并自动选择设备
print(r.shots, r.transitions)
d = r.to_dict()                           # 与 /v1/shots 返回的字段相同

det = ShotDetector(backend="auto", device="auto", decoder="auto", threads=None)  # 复用模型
r = det.detect("a.mp4", threshold=0.5, timeout=600)
r, frames = det.detect_with_frames("a.mp4", FrameOptions(fps=3, max_side=854))
for f in frames:                          # f.index / f.file / f.shot_index / f.time_ms / f.kind / f.width / f.height / f.data（JPEG 字节）
    ...
```

命令行：

```bash
python -m transnet_shots video.mp4 [--threshold 0.5] [--scores] [--split out_dir --encoder auto]
python -m transnet_shots.selfcheck        # 自检：加载模型、设备测速、检测一段测试视频
```

## HTTP 接口

### 通用约定

- **输入**（所有 POST 接口相同，二选一）：
  - `multipart/form-data`：字段 `file` 上传视频，其余参数作为表单字段；
  - `multipart/form-data` 或 `application/json`：字段 `video_url`（http/https）由服务下载视频（兼容旧字段名 `url`）。
- **鉴权**：配置了 `TRANSNET_API_KEYS` 时，请求头带 `X-API-Key: <key>` 或 `Authorization: Bearer <key>`。`/healthz` 不需要鉴权。
- **超时**：参数 `timeout_s`（默认 `TRANSNET_TIMEOUT`），从收到请求开始计算，包含下载、排队和处理；到时会终止 ffmpeg 并停止推理，返回 504。
- **排队**：同时处理 `TRANSNET_MAX_CONCURRENCY` 个，其余排队；排队数超过 `TRANSNET_MAX_QUEUE` 返回 503。
- **错误**：统一为 `{"error": {"code", "message", "request_id"}}`：

| HTTP | code | 场景 |
|---|---|---|
| 400 | `INVALID_VIDEO` / `INVALID_JSON` | 文件无法解析、没有视频流、JSON 不合法 |
| 401 | `UNAUTHORIZED` | 缺少或错误的访问密钥 |
| 404 | `NOT_FOUND` | 结果不存在或已过期 |
| 413 | `FILE_TOO_LARGE` | 超过 `TRANSNET_MAX_UPLOAD_MB` |
| 415 | `UNSUPPORTED_MEDIA_TYPE` | Content-Type 不支持 |
| 422 | `INVALID_PARAMS` | 参数缺失或超出范围（message 写明哪个参数） |
| 502 | `DOWNLOAD_FAILED` / `UPLOAD_FAILED` | URL 下载失败（含对方返回的 HTTP 状态码）/ 结果上传 TOS 失败 |
| 503 | `QUEUE_FULL` / `NOT_READY` / `BACKEND_UNAVAILABLE` | 排队已满 / 正在启动 / 推理后端不可用 |
| 504 | `TIMEOUT` / `DOWNLOAD_TIMEOUT` | 处理或下载超时 |
| 500 | `INTERNAL_ERROR` | 未预期的错误（message 含异常类型） |

### GET /healthz

返回状态、版本、推理后端与设备、线程数、队列情况和启动时的测速结果：

```json
{"status": "ok", "version": "2.0.0", "model": "transnetv2", "backend": "onnxruntime",
 "device": {"inference": "cuda", "decode": "cpu"}, "threads": 8, "available_cpus": 16,
 "queue": {"running": 0, "waiting": 0, "max_concurrency": 1, "max_queue": 16},
 "selection": {"reason": "自动测速选择 onnxruntime:cuda（4.1 ms/窗口）",
               "inference_benchmark": {"onnxruntime:cpu": {"ms_per_window": 358.6}, "onnxruntime:cuda": {"ms_per_window": 4.2}},
               "decode_benchmark": {"cpu": {"ms_per_1080p_sec": 105.4}, "nvdec": {"ms_per_1080p_sec": 162.7}}, "...": "..."},
 "ffmpeg": "ffmpeg version n8.1.4 ...", "auth": true, "processed": 12, "failed": 0}
```

### POST /v1/shots — 镜头检测

| 参数 | 默认 | 说明 |
|---|---|---|
| `video_url` / `file` | | 视频（二选一） |
| `threshold` | 0.5 | 切点阈值（0.01~0.99），越低越敏感 |
| `many_threshold` | 0.5 | 转场覆盖帧阈值 |
| `min_gradual_frames` | 3 | 混合帧数达到该值判为渐变 |
| `include_scores` | false | 返回逐帧概率 `scores: {single, many, pts_ms}`（调试用） |
| `timeout_s` | 600 | 超时（秒） |

```bash
curl -X POST http://127.0.0.1:6006/v1/shots -H "X-API-Key: $KEY" -F file=@video.mp4
curl -X POST http://127.0.0.1:6006/v1/shots -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"video_url": "https://example.com/video.mp4", "threshold": 0.5}'
```

返回见上文"输出说明"。

### POST /v1/shots-with-frames — 镜头检测 + 按镜头抽帧

供大模型分析画面：按方舟视频理解的"多图请求等效"格式，每张图前加一行 `[镜头N · t second]`。

**抽帧规则**（每个镜头独立计算；镜头范围 `[start_ms, end_ms)`，若以渐变转场开始或结束，先把转场范围排除）：

| # | 规则 |
|---|---|
| 1 | 首帧：目标时间 `start_ms + head_offset_ms`（50），避开切点处可能残留的上一镜头画面 |
| 2 | 中间帧：`start_ms + k × interval`（interval = 1000/fps，k = 1, 2, …），小于 `end_ms - tail_offset_ms` 的都取 |
| 3 | 尾帧：`end_ms - tail_offset_ms`（100），必取；最后一张中间帧与尾帧相距不到 `min_gap_ms`（150）时去掉这张中间帧 |
| 4 | 镜头短于 interval：只取首帧和尾帧；首尾目标时间相距不到 min_gap 时只取镜头中点一帧（kind 为 `middle`） |
| 5 | 每个目标时间取 pts 最接近、且落在本镜头范围内的那一帧；`time_ms` 是该帧的实际 pts，不是目标时间 |
| 6 | 去重：中间帧缩到 32×18 灰度，与同镜头上一张保留帧的平均绝对差 < `dedupe_threshold`（2.0）时丢弃；首帧和尾帧不去重 |
| 7 | 渐变转场范围内的帧一律不取（`skip_transitions=true`） |

**实现**：第一遍解码 48×27 小图做检测（与推理流式重叠）；第二遍顺序解码一次（有 GPU 时可用 NVDEC），只保留目标帧缩放、去重、编码 JPEG，多线程并行，不逐帧 seek。缩放和去重固定在 CPU 上做，保证 CPU/GPU 两份部署抽出的帧完全相同。

| 参数 | 默认 | 说明 |
|---|---|---|
| `video_url` / `file` | | 视频（二选一） |
| `fps` | 3 | 镜头内每秒几帧 |
| `max_side` | 854 | 等比缩放到长边（不放大，宽高取偶数；竖屏为 480×854）；也可改用 `short_side` |
| `jpeg_quality` | 85 | JPEG 质量（10~100） |
| `dedupe` | true | 去掉重复的中间帧 |
| `dedupe_threshold` | 2.0 | 32×18 灰度平均绝对差（0~255） |
| `skip_transitions` | true | 不取渐变转场范围内的帧 |
| `head_offset_ms` / `tail_offset_ms` / `min_gap_ms` | 50 / 100 / 150 | 见规则 |
| `storage` | `TRANSNET_STORAGE` | 结果存储：`local`（服务器地址，返回 `archive_url`）/ `tos`（上传火山引擎 TOS，返回每帧 `key` 和签名 `url`） |
| 检测参数、`timeout_s` | | 与 `/v1/shots` 相同 |

```bash
curl -X POST http://127.0.0.1:6006/v1/shots-with-frames -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"video_url": "https://example.com/video.mp4", "fps": 3, "max_side": 854}'
```

返回：

```json
{
  "duration_ms": 48900, "frame_count": 1467, "fps_mode": "cfr", "device": {"inference": "cuda", "decode": "cpu"},
  "elapsed_ms": 3950,
  "timing_ms": {"download": 80.1, "queue": 0.0, "detect": 2300.5, "extract": 1450.2, "encode": 35.0, "encode_cpu": 2100.3},
  "shots": [{"index": 0, "start_ms": 0, "end_ms": 3067, "start_frame": 0, "end_frame": 91}],
  "transitions": [{"index": 0, "kind": "gradual", "start_ms": 2900, "end_ms": 3333, "start_frame": 87, "end_frame": 99, "score": 0.9671}],
  "frames": [
    {"index": 1, "file": "00001.jpg", "shot_index": 0, "time_ms": 33, "kind": "head", "width": 480, "height": 854, "bytes": 51234, "frame_index": 1},
    {"index": 2, "file": "00002.jpg", "shot_index": 0, "time_ms": 333, "kind": "middle", "width": 480, "height": 854, "bytes": 50876, "frame_index": 10}
  ],
  "archive_url": "/v1/results/<request_id>/frames.zip",
  "expires_at": 1796877493,
  "request_id": "..."
}
```

- `frames` 按时间升序，`index` 从 1 开始全局编号，`file` 为压缩包内文件名；
- `timing_ms`：`download` 上传接收或 URL 下载；`queue` 排队；`detect` 第一遍解码 + 推理；`extract` 第二遍顺序解码 + 缩放；`encode` 第二遍结束后等待 JPEG 编码完成 + 打包（编码与抽帧并行进行）；`encode_cpu` JPEG 编码累计 CPU 时间；
- 压缩包：所有 JPEG + `manifest.json`（内容同 `frames`），通过 `archive_url` 下载（需要鉴权），保留 `TRANSNET_RESULT_TTL` 秒（默认 1 小时）后自动删除；下载地址默认是相对路径，设置 `TRANSNET_PUBLIC_BASE_URL` 后返回完整地址；
- 除上表外还返回 `frame_count, fps_mode, avg_fps, width, height, backend, model, frame_options, storage` 等字段。

**结果存储为 TOS 时**（`storage=tos`）：帧在抽帧过程中逐张上传（与第二遍解码并行，实测抽帧结束后只需再等 0.04~0.08 秒），返回中：

```json
{
  "storage": {"type": "tos", "bucket": "autodl-transnet", "region": "cn-beijing",
              "prefix": "transnet/20261210/<request_id>/",
              "manifest_key": "transnet/20261210/<request_id>/manifest.json",
              "result_key": "transnet/20261210/<request_id>/result.json",
              "internal_endpoint": "tos-cn-beijing.ivolces.com", "url_expires_at": 1796961600},
  "frames": [{"index": 1, "file": "00001.jpg", "...": "...",
              "key": "transnet/20261210/<request_id>/frames/00001.jpg",
              "url": "https://autodl-transnet.tos-cn-beijing.ivolces.com/transnet/...?X-Tos-Signature=..."}],
  "timing_ms": {"...": "...", "upload": 80.9}
}
```

- 没有 `archive_url`；`manifest.json`（内容同 `frames`）与 `result.json`（完整返回结果）也上传到同一目录；
- `url` 为签名 URL（默认用内网域名签名、有效期 24 小时），调用方在火山引擎内网直接 GET；也可以用自己的凭证按 `key` 读取；
- 上传失败返回 502 `UPLOAD_FAILED`；TOS 上的对象由桶的生命周期规则清理（服务不删除）。

**实测耗时**（AutoDL：RTX 4090D，容器 16 核；线程数 8；每秒 3 帧、长边 854；单位：每分钟视频耗时，秒）：

| 部署 | 视频 | 检测（第一遍） | 抽帧（第二遍解码 + 缩放） | 编码等待 | **合计** | 每分钟抽帧数 |
|---|---|---|---|---|---|---|
| GPU（ONNX CUDA + CPU 解码，自动选择） | 720×1280 | 1.9 | 2.1 | 0.01 | **4.0** | 156 |
| | 1080×1920 | 3.6 | 3.2 | 0.01 | **7.5** | 156 |
| CPU（ONNX，8 线程，模拟业务 CPU 机器） | 720×1280 | 16.2 | 2.0 | 0.01 | **17.9** | 156 |
| | 1080×1920 | 17.8 | 3.0 | 0.01 | **20.9** | 156 |

JPEG 编码与第二遍解码并行（累计约 2 秒 CPU/分钟），几乎不增加总耗时。只要切点（`/v1/shots`）时去掉"抽帧"一列。详见 [docs/test-report.md](docs/test-report.md)。

### POST /v1/split — 按镜头切出视频文件

ffmpeg 一次运行输出全部片段。

| 参数 | 默认 | 说明 |
|---|---|---|
| `video_url` / `file` | | 视频（二选一） |
| `shots` | | 可选。直接传 `/v1/shots` 返回的 `shots`（JSON 数组），不再重新检测 |
| `encoder` | auto | `auto`（有可用 NVENC 用 `h264_nvenc`，否则 `libx264`）/ `libx264` / `h264_nvenc` / `copy` |
| `crf` | 20 | 质量（libx264 为 CRF，NVENC 为 CQ；越小越好） |
| `audio` | true | 是否保留音频（AAC 192k） |
| `delivery` | url | `url`：返回 JSON + `segments_zip_url`；`zip`：直接返回压缩包 |
| 检测参数 | | 未传 `shots` 时与 `/v1/shots` 相同 |

重新编码模式在每个切点强制关键帧，切点精确到帧；`copy` 模式不重新编码、速度最快，但片段只能从关键帧开始。返回 `segments: [{file, shot_index, start_ms, end_ms, encoder}]` 和 `segments_zip_url`。

### GET /v1/results/{request_id}/{frames.zip|segments.zip}

下载结果压缩包（需要鉴权）。

## 配置（环境变量，写在 `.env`）

| 变量 | 默认 | 说明 |
|---|---|---|
| `TRANSNET_HOST` / `TRANSNET_PORT` | 0.0.0.0 / 6006 | 监听地址和端口（AutoDL 自定义服务映射 6006） |
| `TRANSNET_API_KEYS` | 空 | 访问密钥，逗号分隔；为空不鉴权 |
| `TRANSNET_BACKEND` | auto | `auto` / `onnxruntime` / `torch` |
| `TRANSNET_DEVICE` | auto | `auto` / `cpu` / `cuda` |
| `TRANSNET_DECODE` | auto | `auto` / `cpu` / `nvdec` |
| `TRANSNET_THREADS` | 可用核数的一半 | 解码、推理、JPEG 编码的线程数（按容器 CPU 配额计算核数） |
| `TRANSNET_DECODE_THREADS` | 同 `TRANSNET_THREADS` | ffmpeg 解码线程数（单独调整时用） |
| `TRANSNET_ORT_SPINNING` | 0 | ONNX Runtime 线程自旋等待；0 = 关闭（空闲不占 CPU，适合与业务服务共用机器） |
| `TRANSNET_MAX_CONCURRENCY` | 1 | 同时处理的视频数 |
| `TRANSNET_MAX_QUEUE` | 16 | 最多排队数 |
| `TRANSNET_BATCH_SIZE` | CPU 4 / GPU 16 | 每批推理窗口数 |
| `TRANSNET_TIMEOUT` | 600 | 默认超时（秒） |
| `TRANSNET_MAX_UPLOAD_MB` | 2048 | 上传/下载大小上限 |
| `TRANSNET_WORK_DIR` | ./work | 上传文件与结果目录 |
| `TRANSNET_RESULT_TTL` | 3600 | 结果压缩包保留时长（秒） |
| `TRANSNET_PUBLIC_BASE_URL` | 空 | 结果下载地址前缀 |
| `TRANSNET_DOWNLOAD_USE_PROXY` | 1 | 下载 URL 时是否使用环境变量代理 |
| `TRANSNET_DOWNLOAD_CONNECT_TIMEOUT` | 15 | 下载 URL 的连接超时（秒） |
| `TRANSNET_STORAGE` | local | 结果存储默认方式：`local` / `tos`（请求参数 `storage` 可单独指定） |
| `TRANSNET_TOS_ENDPOINT` / `TRANSNET_TOS_REGION` | tos-cn-beijing.volces.com / cn-beijing | TOS 上传域名与地域（火山引擎外用外网域名，内可用 `.ivolces.com` 内网域名） |
| `TRANSNET_TOS_BUCKET` / `TRANSNET_TOS_AK` / `TRANSNET_TOS_SK` | 空 | 桶与凭证；三者都配置后才启用 TOS（建议用只对该桶有权限的子账号） |
| `TRANSNET_TOS_PREFIX` | transnet/ | 对象前缀 |
| `TRANSNET_TOS_PRESIGN_ENDPOINT` | tos-cn-beijing.ivolces.com | 签名 URL 用的域名（默认内网；留空与上传域名相同） |
| `TRANSNET_TOS_PRESIGN_EXPIRES` | 86400 | 签名 URL 有效期（秒），0 = 不生成 |
| `TRANSNET_TOS_UPLOAD_WORKERS` | 16 | 并行上传线程数 |
| `TRANSNET_LOG_DIR` | ./logs | 日志目录（`service.log` 按 20MB 轮转） |
| `TRANSNET_FFMPEG` / `TRANSNET_FFPROBE` | 自动查找 | ffmpeg 路径（`scripts/start.sh` 会优先用 `bin/ffmpeg`） |
| `TRANSNET_MODEL_DIR` | ./models | 模型目录 |

设备自动选择：`TRANSNET_DEVICE=auto` 时，若有可用 GPU，启动预热阶段用同一批随机输入分别在 CPU、GPU（以及各已安装后端）上测速，选每窗口耗时最短的；解码同理（用 ffmpeg 生成 1080p 测试视频，比较 CPU 与 NVDEC）。选择结果和测速数据写入日志并在 `/healthz` 返回。

## 版本要求

| 组件 | 要求 |
|---|---|
| Python | 3.10 ~ 3.12 |
| ffmpeg | ≥ 4.4；**推荐两份部署使用同一个静态构建**（`scripts/install_ffmpeg.sh` 安装 BtbN ffmpeg 8.1，含 NVDEC/NVENC），保证缩放和抽帧结果完全一致 |
| CPU 推理 | `onnxruntime`（requirements/cpu.txt） |
| GPU 推理 | `onnxruntime-gpu[cuda,cudnn]`：通过 pip 自带 CUDA/cuDNN 运行库，**不需要另装 CUDA Toolkit，也不需要在容器里装驱动** |
| NVIDIA 驱动 | ≥ 580（onnxruntime-gpu ≥ 1.28 面向 CUDA 13）；驱动 < 580 时 `setup.sh` 自动改用 `requirements/gpu-cuda12.txt`（onnxruntime-gpu < 1.27，CUDA 12） |
| PyTorch 后端（可选） | torch ≥ 2.1（`WITH_TORCH=1`）；默认不安装，实测 ONNX Runtime 在 CPU/GPU 上都不慢于 PyTorch |

## 部署一：AutoDL GPU 实例（主用，源码 + venv）

AutoDL 实例本身是容器，不能再装 Docker，用源码 + venv 部署。已在 RTX 4090D、镜像 PyTorch 2.5.1 / Python 3.12 / CUDA 12.4、驱动 595 上验证。

```bash
cd /root/autodl-tmp                      # 数据盘
git clone https://github.com/duanfuxing/video-scene-split.git && cd video-scene-split

# 1. 安装（pip 用中科大镜像：AutoDL 默认的阿里云镜像实测只有 ~200KB/s）
export PATH=/root/miniconda3/bin:$PATH
export PIP_INDEX_URL=https://mirrors.ustc.edu.cn/pypi/simple
bash scripts/setup.sh                    # 自动识别 GPU，安装 GPU 依赖、静态 ffmpeg，运行自检

# 2. 配置
vi .env                                  # 至少设置 TRANSNET_API_KEYS（对外提供服务必须鉴权）

# 3. 启动 / 停止（后台运行，日志在 logs/）
bash scripts/start.sh                    # 等待模型加载和设备测速完成后打印选择结果
bash scripts/stop.sh
```

注意事项（均为实测）：

- **locale**：从 Mac 等机器 SSH 登录时，客户端可能带来服务器上不存在的 `LC_ALL=en_US.UTF-8`（登录时会提示 `setlocale: LC_ALL: cannot change locale`），此时镜像里的 conda Python 一加载 readline 就段错误（新版 pip、pytest 会触发）。`setup.sh`/`start.sh` 已自动改用 `C.UTF-8`；手动执行命令前可以先 `export LC_ALL=C.UTF-8`。
- **ffmpeg 下载**：`scripts/install_ffmpeg.sh` 先从附加服务桶 `miaobi-videos-services`（`transnet/packs/`，公开地址）下载，再试 GitHub。AutoDL 访问 GitHub 发布文件常常失败；桶也访问不了时，可以在本机下载同一个静态包上传后安装：
  `FFMPEG_TARBALL=/root/autodl-tmp/ffmpeg-n8.1-linux64-gpl.tar.xz bash scripts/install_ffmpeg.sh`；
  或者先配置代理（`export https_proxy=http://127.0.0.1:7890`）再运行。
- **对外提供端口**：服务默认监听 `0.0.0.0:6006`。在 AutoDL 控制台 → 实例 → "自定义服务" 打开后会得到一个公网 HTTPS 地址（映射到容器 6006 端口），调用方用这个地址访问；把它填到 `TRANSNET_PUBLIC_BASE_URL`，返回的压缩包下载地址就是完整地址。
- **进程托管**：AutoDL 没有 systemd。`scripts/start.sh` 用 nohup 后台运行；需要退出自动拉起时用 `deploy/supervisor.conf`（`pip install supervisor` 后 `supervisord -c deploy/supervisor.conf`）。实例关机后需重新启动服务。
- **CPU 配额**：容器里 `nproc` 显示宿主机核数（如 128），实际配额是 16 核；服务按 cgroup 配额计算线程数，不会超开。

## 部署二：业务 CPU 机器（备用，只监听本机）

目录 `miaobi-videos/video-scene-split`，与其他业务服务共用一台机器。

```bash
cd miaobi-videos/video-scene-split
MODE=cpu bash scripts/setup.sh           # 只装 CPU 依赖（onnxruntime）
cp deploy/env.cpu-server.example .env    # 监听 127.0.0.1、只用 CPU、同时处理 1 个、线程数取一半
bash scripts/start.sh
curl http://127.0.0.1:6006/healthz
```

- `TRANSNET_MAX_CONCURRENCY`（默认 1）：同时处理的视频数；
- `TRANSNET_THREADS`（默认可用核数的一半）：解码、推理、JPEG 编码使用的线程数，避免与业务服务抢 CPU；
- ffmpeg 使用与 GPU 实例相同的静态包（`FFMPEG_TARBALL=... bash scripts/install_ffmpeg.sh`），两份部署的接口和输出一致（见"测试结果"）。

## 部署三：Docker（可选）

```bash
cp deploy/env.example .env               # 或 env.cpu-server.example
docker compose --profile cpu up -d --build    # CPU 镜像
docker compose --profile gpu up -d --build    # GPU 镜像（需要 NVIDIA Container Toolkit，驱动 >= 580）
```

两种镜像都基于 `python:3.12-slim`，只差推理库：GPU 镜像的 CUDA 运行库来自 `onnxruntime-gpu[cuda,cudnn]`，驱动由宿主机注入，镜像里不装驱动、不编译 ffmpeg。端口默认只绑定 `127.0.0.1`（`BIND_ADDR=0.0.0.0` 对外开放）。构建机访问不了 GitHub 时，把 ffmpeg 静态包放到 `docker/ffmpeg.tar.xz` 再构建。

## 测试

```bash
pip install -r requirements/dev.txt
pytest -q tests                                         # 单元测试 + 检测 + 抽帧 + 接口 + 存储（31 个）
TEST_TOS_AK=... TEST_TOS_SK=... pytest -q tests/test_storage.py::test_real_tos   # 真实上传 TOS（前缀 transnet-test/）
python tools/convert_weights.py                         # TF → PyTorch → ONNX，并校验误差
python tools/make_test_videos.py                        # 生成渐变 / 可变帧率 / 长视频（data/test/，真实值已知）
python tools/compare_tf.py data/*.mp4 data/test/*.mp4   # 与原 TF 版逐帧对比
python tools/eval_truth.py                              # 渐变识别、可变帧率边界准确性
python tools/bench.py data/test/long.mp4 --configs auto onnxruntime:cpu:cpu   # 每分钟视频耗时
python tools/compare_outputs.py data/1.mp4 --a onnxruntime:cuda:auto --b onnxruntime:cpu:cpu --b-threads 8
```

## 测试结果

见 [docs/test-report.md](docs/test-report.md)。

## 常见问题

- **GPU 没被选中**：看 `/healthz` 的 `selection.inference_benchmark`，`available: false` 时 `error` 写明原因（常见：驱动 < 580 却装了 CUDA 13 版 onnxruntime-gpu）。
- **NVDEC 没被选中**：NVDEC 解出的整帧需要拷回内存再缩放，在 CPU 核数充足时可能比 CPU 解码慢，这是测速后的正常选择；可用 `TRANSNET_DECODE=nvdec` 强制。
- **长视频内存**：检测用小图每帧约 4KB（1 小时 30fps 约 420MB）；抽帧的第二遍解码只保留目标帧的 JPEG（每张约 70KB，每分钟约 156 张，约 11MB/分钟），其余帧解码后立即丢弃。

## 引用

```
@article{soucek2020transnetv2,
    title={TransNet V2: An effective deep network architecture for fast shot transition detection},
    author={Sou{\v{c}}ek, Tom{\'a}{\v{s}} and Loko{\v{c}}, Jakub},
    year={2020},
    journal={arXiv preprint arXiv:2008.04838},
}
```
