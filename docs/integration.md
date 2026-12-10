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
- `archive_url`：压缩包（全部 JPEG + `manifest.json`，内容同 `frames`），保留 1 小时；
- `timing_ms: {download, queue, detect, extract, encode, encode_cpu}`、`duration_ms, frame_count, fps_mode, device, elapsed_ms`。

## 3. 抽帧 → 多图请求

- 按方舟视频理解的"多图请求等效"格式：每张图前加一行 `[镜头{shot_index} · {time_ms/1000} second]`，`time_ms` 是该帧真实显示时间，可变帧率视频也准确。
- 规则（每个镜头独立计算）：首帧 = 镜头开始 + 50ms，中间帧每 1/fps 秒一张，尾帧 = 镜头结束 − 100ms（必取）；短镜头只取首尾或中点一帧；中间帧与上一张几乎相同时去掉；渐变转场范围内不取。每个镜头（除完全落在转场里的极短镜头外）都有开头和结尾画面。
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

`POST /v1/shots`，参数与返回同上（没有 `frames`）。程序自己抽帧时，按 `start_frame..end_frame` 或 `start_ms..end_ms` 取即可。

## 6. 注意事项

- **阈值**：默认 `threshold=0.5`（官方默认）。实测硬切全部检出、误差 0 帧；淡入淡出、叠化能识别为 `gradual`。0.6 秒的划像（wipe）可能漏检；黑场过渡（A 淡出到黑再淡入 B）有时会在淡出阶段多出一个弱硬切（score≈0.57），形成一个 0.3 秒左右的黑场镜头。业务侧可以把时长 < 0.5 秒、且两侧是转场的镜头并入相邻场景。
- **渐变起点偏晚**：模型检出的渐变起点比真实起点晚 2~11 帧（终点准确），所以上一镜头的尾帧有时是转场刚开始、混合程度较轻的画面（黑场过渡时可能偏暗）。
- **超时**：`timeout_s` 从收到请求开始计算（含下载和排队）。
- **并发**：GPU 实例建议 `TRANSNET_MAX_CONCURRENCY=1~2`；排队满返回 503，业务侧稍后重试或回退到另一份部署。
- **视频地址**：服务需要能访问 URL；内网素材可以改用 `file` 上传。
