"""按镜头切出视频文件：ffmpeg 一次运行输出全部片段。

- 重新编码模式（默认）：在每个切点强制关键帧，再用 segment 封装器在这些关键帧处分段，切点精确到帧；
  有可用的 NVENC 时用 h264_nvenc，否则用 libx264；质量用 CRF/CQ 控制而不是固定码率。
- copy 模式：不重新编码，速度最快，但只能在关键帧处切分，片段起点会落在切点之前最近的关键帧。
"""

from __future__ import annotations

import glob
import os
import subprocess
import threading
import time
from functools import lru_cache
from typing import List, Optional

from .decode import _ffmpeg_major, ffmpeg_binary, probe
from .errors import DetectCancelled, DetectTimeout, VideoDecodeError

ENCODERS = ("auto", "libx264", "h264_nvenc", "copy")


@lru_cache(maxsize=2)
def nvenc_usable(ff: str) -> bool:
    """ffmpeg 编译了 h264_nvenc 并且真能在本机 GPU 上编码（实际编一小段验证）。"""
    try:
        enc = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10).stdout
        if "h264_nvenc" not in enc:
            return False
        r = subprocess.run(
            [ff, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=320x240:rate=25:duration=0.4",
             "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, text=True, timeout=30,
        )
        return r.returncode == 0
    except Exception:
        return False


def resolve_encoder(encoder: str = "auto") -> str:
    encoder = (encoder or "auto").lower()
    if encoder not in ENCODERS:
        raise ValueError(f"不支持的编码器 {encoder}，可选 {', '.join(ENCODERS)}")
    if encoder == "auto":
        return "h264_nvenc" if nvenc_usable(ffmpeg_binary()) else "libx264"
    if encoder == "h264_nvenc" and not nvenc_usable(ffmpeg_binary()):
        raise ValueError("h264_nvenc 不可用（ffmpeg 未编译 NVENC 或没有可用 GPU）")
    return encoder


def split_video(
    video_path: str,
    shots: List[dict],
    out_dir: str,
    encoder: str = "auto",
    crf: int = 20,
    audio: bool = True,
    threads: Optional[int] = None,
    deadline: Optional[float] = None,
    cancel: Optional[threading.Event] = None,
) -> List[dict]:
    """按 shots（需含 index/start_ms/end_ms）切分，返回 [{file, shot_index, start_ms, end_ms}]。"""
    if not shots:
        raise ValueError("shots 为空")
    if not (0 <= crf <= 51):
        raise ValueError("crf 必须在 0~51 之间")
    shots = sorted(shots, key=lambda s: s["start_ms"])
    os.makedirs(out_dir, exist_ok=True)
    enc = resolve_encoder(encoder)
    probe(video_path)  # 提前给出清晰的错误
    ff = ffmpeg_binary()
    # 切点取帧 pts 前 0.5ms，避免浮点舍入导致关键帧落到下一帧
    cuts = [max(0.0, (s["start_ms"] - 0.5) / 1000.0) for s in shots[1:]]
    times = ",".join(f"{t:.4f}" for t in cuts)
    last_to = shots[-1]["end_ms"] / 1000.0

    cmd = [ff, "-hide_banner", "-nostdin", "-loglevel", "error", "-y"]
    if threads:
        cmd += ["-threads", str(threads)]
    cmd += ["-i", video_path, "-map", "0:v:0"]
    if audio:
        cmd += ["-map", "0:a:0?"]
    vsync = ["-fps_mode", "passthrough"] if _ffmpeg_major(ff) >= 5 else ["-vsync", "passthrough"]
    if enc == "copy":
        cmd += ["-c", "copy"]
    else:
        cmd += vsync
        if enc == "libx264":
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p"]
            if threads:
                cmd += ["-x264-params", f"threads={threads}"]
        else:
            cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(crf), "-b:v", "0",
                    "-pix_fmt", "yuv420p", "-forced-idr", "1"]
        if cuts:
            cmd += ["-force_key_frames", times]
        if audio:
            cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += ["-to", f"{last_to:.4f}", "-f", "segment", "-reset_timestamps", "1", "-segment_format", "mp4",
            "-segment_format_options", "movflags=+faststart"]
    if cuts:
        cmd += ["-segment_times", times]
    else:
        cmd += ["-segment_time", "1000000"]
    pattern = os.path.join(out_dir, "shot_%04d.mp4")
    cmd.append(pattern)

    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    while True:
        try:
            _, err = proc.communicate(timeout=0.5)
            break
        except subprocess.TimeoutExpired:
            if deadline is not None and time.monotonic() > deadline:
                proc.kill(); proc.wait()
                raise DetectTimeout("切分视频超时")
            if cancel is not None and cancel.is_set():
                proc.kill(); proc.wait()
                raise DetectCancelled("已取消")
    if proc.returncode != 0:
        raise VideoDecodeError(f"ffmpeg 切分失败：{err.decode('utf-8', 'replace')[-1500:]}")

    files = sorted(glob.glob(os.path.join(out_dir, "shot_*.mp4")))
    out = []
    for i, f in enumerate(files):
        sh = shots[i] if i < len(shots) else None
        out.append({
            "file": os.path.basename(f),
            "shot_index": sh["index"] if sh else i,
            "start_ms": sh["start_ms"] if sh else None,
            "end_ms": sh["end_ms"] if sh else None,
            "encoder": enc,
        })
    return out
