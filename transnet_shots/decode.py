"""视频解码：一次 ffmpeg 解码，流式输出

- 检测用小图：48×27 RGB（缩放方式与 TransNet V2 官方推理完全一致：ffmpeg 默认 scale 到 48x27，不保持宽高比）；
- 每帧实际显示时间戳 pts：showinfo 滤镜输出的整数 pts × 时间基（pts_time 只有 6 位有效数字，长视频会丢精度）；

`-fps_mode passthrough`（ffmpeg 4.x 为 `-vsync passthrough`）：不补帧、不丢帧，输出帧与源视频帧一一对应。
时间以文件起点为 0（ffmpeg 默认行为，与播放器和 `ffmpeg -ss` 的时间轴一致）。
可选 NVDEC（`-hwaccel cuda`）硬件解码；某个编码格式不支持时 ffmpeg 自己回退到软件解码。
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Iterator, List, Optional, Tuple

import numpy as np

from .errors import DetectCancelled, DetectTimeout, VideoDecodeError

FRAME_H, FRAME_W = 27, 48
FRAME_BYTES = FRAME_H * FRAME_W * 3

_RE_TB = re.compile(r"config in time_base:\s*(\d+)/(\d+)")
_RE_FRAME = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\S+\s+(?:pos:\s*\S+\s+)?duration:\s*(-?\d+)")
_RE_FRAME_NODUR = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:")


def ffmpeg_binary() -> str:
    path = os.environ.get("TRANSNET_FFMPEG") or shutil.which("ffmpeg")
    if not path:
        raise VideoDecodeError("找不到 ffmpeg，请安装 ffmpeg 或设置环境变量 TRANSNET_FFMPEG")
    return path


def ffprobe_binary() -> str:
    path = os.environ.get("TRANSNET_FFPROBE")
    if path:
        return path
    ff = ffmpeg_binary()
    cand = os.path.join(os.path.dirname(ff), "ffprobe")
    if os.path.isfile(cand):
        return cand
    path = shutil.which("ffprobe")
    if not path:
        raise VideoDecodeError("找不到 ffprobe")
    return path


@lru_cache(maxsize=4)
def _ffmpeg_major(ff: str) -> int:
    try:
        out = subprocess.run([ff, "-hide_banner", "-version"], capture_output=True, text=True, timeout=10).stdout
        m = re.search(r"ffmpeg version n?(\d+)", out)
        return int(m.group(1)) if m else 7
    except Exception:
        return 7


def ffmpeg_version() -> str:
    try:
        out = subprocess.run([ffmpeg_binary(), "-hide_banner", "-version"], capture_output=True, text=True, timeout=10).stdout
        return out.splitlines()[0] if out else "unknown"
    except Exception as e:
        return f"unavailable: {e}"


# ---------------------------------------------------------------- 探测


@dataclass
class VideoInfo:
    width: int  # 显示宽度（已考虑旋转）
    height: int
    rotation: int
    duration_ms: Optional[float]
    nb_frames: Optional[int]
    codec: str


def probe(path: str, timeout: float = 30) -> VideoInfo:
    if not os.path.isfile(path):
        raise VideoDecodeError(f"视频文件不存在: {path}")
    try:
        r = subprocess.run(
            [ffprobe_binary(), "-v", "error", "-select_streams", "v:0", "-print_format", "json",
             "-show_streams", "-show_format", path],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise VideoDecodeError("ffprobe 超时，文件可能损坏")
    if r.returncode != 0:
        raise VideoDecodeError(f"无法解析视频文件：{r.stderr.strip()[-500:] or '未知错误'}")
    info = json.loads(r.stdout or "{}")
    streams = info.get("streams") or []
    if not streams:
        raise VideoDecodeError("文件中没有视频流")
    st = streams[0]
    w, h = int(st.get("width") or 0), int(st.get("height") or 0)
    if w <= 0 or h <= 0:
        raise VideoDecodeError("无法获取视频分辨率")
    rot = 0
    for sd in st.get("side_data_list") or []:
        if "rotation" in sd:
            rot = int(float(sd["rotation"]))
    if not rot and "rotate" in (st.get("tags") or {}):
        rot = int(float(st["tags"]["rotate"]))
    if abs(rot) % 180 == 90:
        w, h = h, w
    dur = st.get("duration") or (info.get("format") or {}).get("duration")
    nb = st.get("nb_frames")
    return VideoInfo(
        width=w, height=h, rotation=rot,
        duration_ms=float(dur) * 1000 if dur not in (None, "N/A") else None,
        nb_frames=int(nb) if nb not in (None, "N/A") else None,
        codec=st.get("codec_name", ""),
    )


# ---------------------------------------------------------------- 解码


@dataclass
class Chunk:
    frames: np.ndarray  # uint8 [m, 27, 48, 3]


class FrameStream:
    """流式解码检测用小图。用法：

        fs = FrameStream(path, decoder="cpu")
        for chunk in fs: ...
        fs.pts_ms, fs.end_ms   # 迭代结束后可用
    """

    def __init__(
        self,
        path: str,
        decoder: str = "cpu",
        deadline: Optional[float] = None,
        cancel: Optional[threading.Event] = None,
        chunk_frames: int = 50,
        threads: Optional[int] = None,
    ):
        if not os.path.isfile(path):
            raise VideoDecodeError(f"视频文件不存在: {path}")
        self.path = path
        self.decoder = decoder
        self.deadline = deadline
        self.cancel = cancel
        self.chunk_frames = chunk_frames
        self.threads = threads
        self._tb: List[Fraction] = []
        self._pts: List[int] = []
        self._dur: List[int] = []
        self._tail: List[str] = []
        self.pts_ms: Optional[np.ndarray] = None
        self.end_ms: Optional[float] = None
        self.decode_ms: float = 0.0
        self.frame_count = 0

    def _cmd(self) -> List[str]:
        ff = ffmpeg_binary()
        cmd = [ff, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info"]
        if self.decoder == "nvdec":
            cmd += ["-hwaccel", "cuda"]
        if self.threads:
            # 解码线程数与滤镜线程数（缩放等），控制 ffmpeg 占用的 CPU
            cmd += ["-filter_threads", str(self.threads), "-threads", str(self.threads)]
        vsync = ["-fps_mode", "passthrough"] if _ffmpeg_major(ff) >= 5 else ["-vsync", "passthrough"]
        cmd += ["-i", self.path, "-map", "0:v:0", "-an", "-sn", "-dn",
                "-vf", f"scale={FRAME_W}:{FRAME_H},showinfo", *vsync,
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
        return cmd

    def _check_abort(self):
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise DetectTimeout("解码超时")
        if self.cancel is not None and self.cancel.is_set():
            raise DetectCancelled("已取消")

    def __iter__(self) -> Iterator[Chunk]:
        t0 = time.monotonic()
        proc = subprocess.Popen(self._cmd(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)

        def read_stderr():
            for raw in iter(proc.stderr.readline, b""):
                line = raw.decode("utf-8", "replace")
                if "Parsed_showinfo" in line:
                    m = _RE_FRAME.search(line)
                    if m:
                        self._pts.append(int(m.group(2)))
                        self._dur.append(int(m.group(3)))
                        continue
                    m = _RE_FRAME_NODUR.search(line)
                    if m:
                        self._pts.append(int(m.group(2)))
                        self._dur.append(-1)
                        continue
                    m = _RE_TB.search(line)
                    if m and not self._tb:
                        self._tb.append(Fraction(int(m.group(1)), int(m.group(2))))
                    continue
                self._tail.append(line.rstrip())
                if len(self._tail) > 40:
                    del self._tail[0]

        t_err = threading.Thread(target=read_stderr, daemon=True)
        t_err.start()

        ok = False
        try:
            while True:
                self._check_abort()
                buf = _read_exact(proc.stdout, FRAME_BYTES * self.chunk_frames, allow_partial=True)
                if not buf:
                    break
                m = len(buf) // FRAME_BYTES
                frames = np.frombuffer(buf, np.uint8, count=m * FRAME_BYTES).reshape(m, FRAME_H, FRAME_W, 3)
                self.frame_count += m
                yield Chunk(frames=frames)
            proc.wait()
            t_err.join(timeout=5)
            ok = True
        finally:
            if not ok and proc.poll() is None:
                proc.kill()
            proc.wait()

        if proc.returncode != 0:
            msg = "\n".join(l for l in self._tail if l.strip())[-1500:]
            raise VideoDecodeError(f"ffmpeg 解码失败（退出码 {proc.returncode}）：{msg}")
        n = self.frame_count
        if n == 0:
            raise VideoDecodeError("没有解码出任何视频帧（文件可能没有视频流或已损坏）")
        if len(self._pts) != n or not self._tb:
            raise VideoDecodeError(f"帧时间戳数量与帧数不一致（帧 {n}，时间戳 {len(self._pts)}）")
        scale = float(self._tb[0]) * 1000.0
        pts = np.asarray(self._pts, dtype=np.float64) * scale
        if self._dur[-1] > 0:
            last = self._dur[-1] * scale
        else:
            last = float(np.median(np.diff(pts))) if n > 1 else 0.0
        self.pts_ms = pts
        self.end_ms = float(pts[-1] + last)
        self.decode_ms = (time.monotonic() - t0) * 1000.0

    def pts_so_far(self, k: int) -> Optional[float]:
        """帧 k 的 pts（毫秒），stderr 解析可能略滞后，取不到时返回 None。"""
        if k < len(self._pts) and self._tb:
            return self._pts[k] * float(self._tb[0]) * 1000.0
        return None


def _read_exact(f, n: int, allow_partial: bool = False) -> Optional[bytes]:
    chunks = []
    got = 0
    while got < n:
        b = f.read(n - got)
        if not b:
            break
        chunks.append(b)
        got += len(b)
    if got == 0:
        return None
    if got < n and not allow_partial:
        return None
    data = b"".join(chunks)
    if allow_partial:
        data = data[: (len(data) // FRAME_BYTES) * FRAME_BYTES]
    return data


@dataclass
class DecodedVideo:
    frames: np.ndarray  # uint8 [N, 27, 48, 3]
    pts_ms: np.ndarray  # float64 [N]
    end_ms: float
    decoder: str
    decode_ms: float

    @property
    def frame_count(self) -> int:
        return int(len(self.frames))


def decode_video(path: str, decoder: str = "cpu", deadline=None, cancel=None, threads: Optional[int] = None) -> DecodedVideo:
    """一次性解码全部检测用小图（非流式，便于测试和简单使用）。"""
    fs = FrameStream(path, decoder=decoder, deadline=deadline, cancel=cancel, chunk_frames=256, threads=threads)
    parts = [c.frames for c in fs]
    return DecodedVideo(np.concatenate(parts), fs.pts_ms, fs.end_ms, decoder, fs.decode_ms)


def nvdec_available() -> bool:
    """ffmpeg 是否编译了 cuda hwaccel（是否真能用还要实际解码一次验证）。"""
    try:
        out = subprocess.run(
            [ffmpeg_binary(), "-hide_banner", "-hwaccels"], capture_output=True, text=True, timeout=10
        ).stdout
    except Exception:
        return False
    return "cuda" in out.split()
