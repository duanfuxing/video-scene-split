# AgentCanvas 素材分析接入说明

本文给 AgentCanvas（miaobi-videos）接入镜头检测服务用：切点检测 → 抽帧 → 多图请求 → 分组成语义场景 → 换算片段时间。

## 1. 两种接入方式

| 方式 | 适用 | 入口 |
|---|---|---|
| HTTP 服务（推荐） | 业务服务调用；GPU 实例主用，CPU 机器备用，两者接口和输出一致 | `POST /v1/shots-with-frames`（检测 + 抽帧，一次请求完成）或 `POST /v1/shots`（只要切点） |
| Python 包 | 同一台机器上的 Python 进程直接调用 | `from transnet_shots import ShotDetector, FrameOptions` |

服务地址：

- GPU 实例（AutoDL）：自定义服务的公网 HTTPS 地址，请求头 `X-API-Key`；
- CPU 机器：`http://127.0.0.1:6006`（只监听本机）。

建议业务侧先调 GPU 实例，失败（连接错误、503、504）时回退到 CPU 机器；两者返回的 `shots`、`transitions`、`frames` 完全一致（实测见测试报告），回退不影响后续流程。

### GPU 实例（AutoDL）接入前的配置

| 步骤 | 做法 |
|---|---|
| 对外地址 | AutoDL 控制台 → 实例 → "自定义服务" 打开，得到公网 HTTPS 地址（映射容器内 6006 端口），AgentCanvas 访问这个地址 |
| 访问密钥 | `.env` 的 `TRANSNET_API_KEYS`（逗号分隔可配多个），AgentCanvas 请求头带 `X-API-Key` |
| 结果存储 | 当前 `TRANSNET_STORAGE=tos`（上传 `autodl-transnet` 桶，调用方内网取图）；若改用服务器地址，在 `TRANSNET_PUBLIC_BASE_URL` 填上面的公网地址，返回的 `archive_url` 即为完整地址 |
| 重启生效 | `bash scripts/stop.sh && bash scripts/start.sh`；实例关机再开机后要重新启动（或用 `deploy/supervisor.conf`） |
| 并发 | `TRANSNET_MAX_CONCURRENCY`（默认 1，批量提交时可设 2；瓶颈在解码，再高收益不大） |

配置项完整说明见 `deploy/env.example`（GPU 实例）、`deploy/env.cpu-server.example`（CPU 机器）和 README "配置"一节。

注意：

- `video_url` 必须能从公网访问（AutoDL 访问不到内网），对象存储素材请给临时签名 URL；也可以 multipart 上传 `file`，但大文件经 AutoDL 公网入口会慢。
- 接口是同步的，每分钟视频约 4～7.5 秒（加下载时间）才返回，HTTP 客户端超时要设够（例如 10 分钟 1080p 视频约 75 秒以上）。
- AutoDL 自定义服务入口对长请求是否有超时限制、带宽多大尚未实测；打开后建议用几分钟的视频验证一次。如果入口会断开长请求，可改为"提交任务 + 轮询结果"的异步接口。
- AutoDL 按时计费，素材分析间歇进行时 GPU 实例可以关机，由 CPU 机器兜底。

## 2. 推荐调用：一次完成检测和抽帧

```http
POST /v1/shots-with-frames
X-API-Key: <key>
Content-Type: application/json

{"video_url": "https://<素材地址>.mp4", "fps": 3, "max_side": 854, "jpeg_quality": 85,
 "dedupe": true, "dedupe_threshold": 2.0, "skip_transitions": true, "timeout_s": 600}
```

返回 JSON（字段详见 README）：

- `shots[]`：`index, start_ms, end_ms, start_frame, end_frame`，**首尾相接**覆盖整段视频；
- `transitions[]`：`index, kind(cut|gradual), start_ms, end_ms, start_frame, end_frame, score`；
- `frames[]`：`index（从 1 开始）, file（00001.jpg）, shot_index, time_ms（该帧实际 pts）, kind(head|middle|tail), width, height, bytes`，按时间升序；
- 结果存储为 TOS 时：每帧还有 `key`、`url`，`storage` 给出桶和目录（见下文"结果怎么取"）；
- 结果存储为服务器地址时：`archive_url` 压缩包（全部 JPEG + `manifest.json`，内容同 `frames`），保留 1 小时；下载时同样要带 `X-API-Key`；默认是相对路径（`/v1/results/<request_id>/frames.zip`），服务配置 `TRANSNET_PUBLIC_BASE_URL` 后为完整地址；
- `timing_ms: {download, queue, detect, extract, encode, encode_cpu}`、`duration_ms, frame_count, fps_mode, device, elapsed_ms, request_id`。

失败时返回非 200 和 `{"error": {"code", "message", "request_id"}}`，`code` 取值见 README（如 `INVALID_VIDEO` 400、`UNAUTHORIZED` 401、`DOWNLOAD_FAILED` 502、`QUEUE_FULL` 503、`TIMEOUT` 504）。建议 400/401/422 直接报错，502（含 `UPLOAD_FAILED`）/503/504 重试或回退到另一份部署。

### 结果怎么取：TOS（推荐）或服务器地址

服务支持两种结果存储，默认由服务端 `TRANSNET_STORAGE` 决定，请求里传 `"storage": "tos"` 或 `"local"` 可单独指定：

| | `tos`（AutoDL 实例当前默认） | `local` |
|---|---|---|
| 帧存放 | 火山引擎 TOS：`autodl-transnet` 桶，`transnet/{YYYYMMDD}/{request_id}/frames/00001.jpg` | 服务所在机器本地，保留 1 小时 |
| 调用方获取 | 每帧返回 `key` 和签名 `url`（内网域名 `autodl-transnet.tos-cn-beijing.ivolces.com`，24 小时有效），在火山引擎内网直接 GET；或用自己的凭证按 `key` 读取 | GET `archive_url`（带 `X-API-Key`），下载压缩包后解压 |
| 清单 | `storage.manifest_key`（同 `frames`）、`storage.result_key`（完整返回） | 压缩包内 `manifest.json` |
| 优点 | 内网下载快、免流量费；不依赖 AutoDL 对外带宽和存活；每张图有独立地址 | 不需要对象存储 |

- AutoDL 上传 TOS 与抽帧并行，实测抽帧结束后只需再等 0.04~0.08 秒；
- 签名 URL 是用内网域名签的，**只能在火山引擎内网访问**；把域名改成外网会签名失败。需要外网访问时，服务端把 `TRANSNET_TOS_PRESIGN_ENDPOINT` 设为外网域名 `tos-cn-beijing.volces.com`；
- 如果要把图片地址直接交给方舟（而不是下载后再传），需要先确认方舟能访问的域名（内网或外网签名 URL），按需调整上面的配置；
- TOS 上的对象不会被服务删除，请在 TOS 控制台为 `transnet/` 前缀配置生命周期规则（例如 7 天）。

## 3. 抽帧 → 多图请求

- 按方舟视频理解的"多图请求等效"格式：每张图前加一行 `[镜头N · t second]`，`t = time_ms / 1000`（该帧真实显示时间，可变帧率视频也准确）。`shot_index` 从 0 开始；给模型看的"镜头 N"用 `shot_index` 还是 `shot_index + 1` 都可以，但模型返回分组后换算时间要用同一套编号。
- 规则（每个镜头独立计算）：首帧 = 镜头开始 + 50ms，中间帧每 1/fps 秒一张，尾帧 = 镜头结束 − 100ms（必取）；短镜头只取首尾或中点一帧（只有一帧时 `kind` 为 `middle`）；中间帧与上一张几乎相同时去掉；渐变转场范围内不取。完全落在渐变转场里的极短镜头没有帧，其余每个镜头都有画面。
- 帧数估算：实测带货/口播素材每分钟约 155～175 帧（`data/1.mp4` 49 秒 15 个镜头 129 帧；`data/2.mp4` 87 秒 30 个镜头 254 帧），竖屏 480×854，平均 50～90KB/张。
- 一次多图请求放不下时，按镜头边界分批，批与批之间重叠一个镜头，方便模型衔接上下文。

## 4. 模型分组 → 片段时间

模型输出"语义场景 = 连续若干镜头"（例如场景 2 = 镜头 3～7），程序换算：

```
scene.start_ms = shots[first].start_ms
scene.end_ms   = shots[last].end_ms        # 左闭右开，下一个场景的 start_ms 等于它
```

- 因为镜头首尾相接，相邻场景的时间也首尾相接，不会有缝隙或重叠；
- 场景边界如果落在渐变转场上，转场画面属于哪一边取决于模型给出的转场中点。需要"干净"的片段（不含混合画面）时，用 `transitions` 里对应的 `start_ms/end_ms` 把边界移到转场外；
- 时间是实际显示时间戳，可变帧率（手机拍摄）也准确，可以直接给 ffmpeg `-ss/-to` 或剪辑时间轴使用。

## 5. 只要切点

`POST /v1/shots`，参数同上（没有抽帧参数），返回同上但没有 `frames`、`archive_url`，`timing_ms` 为 `{download, queue, detect, decode, inference}`。程序自己抽帧时，按 `start_frame..end_frame` 或 `start_ms..end_ms` 取即可。

## 6. 注意事项

- **阈值**：默认 `threshold=0.5`（官方默认）。实测硬切全部检出、误差 0 帧；淡入淡出、叠化能识别为 `gradual`。0.6 秒的划像（wipe）可能漏检；黑场过渡（A 淡出到黑再淡入 B）有时会在淡出阶段多出一个弱硬切（score≈0.57），形成一个 0.3 秒左右的黑场镜头。业务侧可以把时长 < 0.5 秒、且两侧是转场的镜头并入相邻场景。
- **渐变起点偏晚**：模型检出的渐变起点比真实起点晚 2~11 帧（终点准确），所以上一镜头的尾帧有时是转场刚开始、混合程度较轻的画面（黑场过渡时可能偏暗）。
- **耗时（设置超时参考）**：每分钟视频"检测 + 抽帧"实测 GPU 约 4 秒（720p）/ 7.5 秒（1080p），CPU 机器（8 线程）约 18 / 21 秒；只检测 GPU 约 2 / 3.6 秒，CPU 约 16 / 18 秒。
- **超时**：`timeout_s` 从收到请求开始计算（含下载和排队），默认 600 秒；长视频按上面的耗时加上排队余量设置。
- **并发**：GPU 实例建议 `TRANSNET_MAX_CONCURRENCY=1~2`；排队满返回 503，业务侧稍后重试或回退到另一份部署。
- **视频地址**：服务需要能访问 URL；内网素材可以改用 `file` 上传。
