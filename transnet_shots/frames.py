"""按镜头抽帧（供大模型分析画面）。

两遍解码：第一遍（detector）解码 48×27 小图做镜头检测；本模块做第二遍——顺序解码一次，
只保留目标帧去转 RGB、去重判断和 JPEG 编码（多线程并行），不逐帧 seek。

抽帧规则（每个镜头独立计算）：
  镜头范围 [start_ms, end_ms)；skip_transitions 时先把与镜头首尾重叠的渐变转场范围排除。
  interval = 1000 / fps；head_offset = 50；tail_offset = 100；min_gap = 150（毫秒，均可配置）。
  1. 首帧：start + head_offset；
  2. 中间帧：start + k × interval（k = 1, 2, …），小于 end - tail_offset 的都取；
  3. 尾帧：end - tail_offset，必取；最后一张中间帧与尾帧相距不到 min_gap 时去掉这张中间帧；
  4. 镜头短于 interval 时只取首帧和尾帧；首尾目标时间相距不到 min_gap 时只取镜头中点一帧；
  5. 每个目标时间取 pts 最接近、且落在本镜头范围内的那一帧；返回该帧的实际 pts；
  6. 去重：中间帧缩到 32×18 灰度，与上一张保留的帧平均绝对差 < dedupe_threshold（0~255）时丢弃；
     首帧和尾帧不去重；
  7. 渐变转场范围内的帧一律不取（skip_transitions=True 时）。

缩放与去重固定在 CPU 上做（第二遍解码可以用 NVDEC），保证 CPU/GPU 两份部署抽出的帧完全相同。
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import zipfile
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .decode import _ffmpeg_major, ffmpeg_binary
from .errors import DetectCancelled, DetectTimeout, VideoDecodeError


@dataclass
class FrameOptions:
    fps: float = 3.0  # 每秒几帧（镜头内的中间帧间隔 = 1000/fps 毫秒）
    max_side: Optional[int] = 854  # 等比缩放到长边（不放大）；与 short_side 二选一
    short_side: Optional[int] = None  # 等比缩放到短边（不放大）
    jpeg_quality: int = 85
    dedupe: bool = True
    dedupe_threshold: float = 2.0  # 32×18 灰度平均绝对差（0~255）
    skip_transitions: bool = True  # 渐变转场范围内的帧不取
    head_offset_ms: float = 50.0
    tail_offset_ms: float = 100.0
    min_gap_ms: float = 150.0

    def validate(self):
        if not (0 < self.fps <= 30):
            raise ValueError("fps 必须在 (0, 30] 之间")
        if self.max_side is not None and self.short_side is not None:
            raise ValueError("max_side 和 short_side 只能二选一")
        if self.max_side is not None and not (16 <= self.max_side <= 7680):
            raise ValueError("max_side 必须在 16~7680 之间")
        if self.short_side is not None and not (16 <= self.short_side <= 4320):
            raise ValueError("short_side 必须在 16~4320 之间")
        if not (10 <= self.jpeg_quality <= 100):
            raise ValueError("jpeg_quality 必须在 10~100 之间")
        if not (0 <= self.dedupe_threshold <= 255):
            raise ValueError("dedupe_threshold 必须在 0~255 之间")
        for k in ("head_offset_ms", "tail_offset_ms", "min_gap_ms"):
            if getattr(self, k) < 0:
                raise ValueError(f"{k} 不能为负")


def frame_size(width: int, height: int, opts: FrameOptions) -> Tuple[int, int]:
    """等比缩放（不放大），宽高取偶数。"""
    s = 1.0
    if opts.short_side:
        s = min(1.0, opts.short_side / min(width, height))
    elif opts.max_side:
        s = min(1.0, opts.max_side / max(width, height))
    w = max(2, int(round(width * s / 2)) * 2)
    h = max(2, int(round(height * s / 2)) * 2)
    return w, h


# ---------------------------------------------------------------- 选帧


@dataclass
class Target:
    frame_index: int
    shot_index: int
    kind: str  # head / middle / tail
    target_ms: float


def plan_targets(shots: List[dict], transitions: List[dict], pts_ms: np.ndarray, end_ms: float,
                 opts: FrameOptions) -> List[Target]:
    """按规则计算每个镜头要抽的帧（帧号），按帧号升序返回。"""
    n = len(pts_ms)
    bounds = np.append(pts_ms, end_ms)  # bounds[k] = 帧 k 开始时间；bounds[n] = 视频结束
    gradual = [t for t in transitions if t["kind"] == "gradual"] if opts.skip_transitions else []
    interval = 1000.0 / opts.fps
    out: List[Target] = []

    for sh in shots:
        sf, ef = sh["start_frame"], sh["end_frame"]
        # 排除与镜头首尾重叠的渐变转场范围（帧号区间，含两端）
        for t in gradual:
            if t["start_frame"] <= sf <= t["end_frame"]:
                sf = t["end_frame"] + 1
            if t["start_frame"] <= ef <= t["end_frame"]:
                ef = t["start_frame"] - 1
        if sf > ef:
            continue  # 整个镜头都在转场范围内（例如黑场过渡中间的极短镜头）
        s, e = float(bounds[sf]), float(bounds[ef + 1])
        seg = pts_ms[sf : ef + 1]

        def nearest(t: float) -> int:
            i = int(np.searchsorted(seg, t))
            cands = [j for j in (i - 1, i) if 0 <= j < len(seg)]
            j = min(cands, key=lambda j: (abs(seg[j] - t), j))
            return sf + j

        head_t = s + opts.head_offset_ms
        tail_t = e - opts.tail_offset_ms
        planned: List[Tuple[float, str]] = []
        if tail_t - head_t < opts.min_gap_ms:
            planned = [((s + e) / 2.0, "middle")]  # 很短的镜头：只取中点一帧
        elif e - s < interval:
            planned = [(head_t, "head"), (tail_t, "tail")]
        else:
            planned.append((head_t, "head"))
            mids = []
            k = 1
            while s + k * interval < tail_t:
                mids.append(s + k * interval)
                k += 1
            if mids and tail_t - mids[-1] < opts.min_gap_ms:
                mids.pop()
            planned += [(t, "middle") for t in mids]
            planned.append((tail_t, "tail"))

        # 映射到帧；多个目标落到同一帧时保留一个（首帧/尾帧优先于中间帧）
        chosen: Dict[int, Target] = {}
        prio = {"head": 0, "tail": 1, "middle": 2}
        for t, kind in planned:
            fi = nearest(t)
            old = chosen.get(fi)
            if old is None or prio[kind] < prio[old.kind]:
                chosen[fi] = Target(fi, sh["index"], kind, t)
        out.extend(chosen[k] for k in sorted(chosen))
    out.sort(key=lambda x: x.frame_index)
    return out


# ---------------------------------------------------------------- 第二遍解码 + 编码


@dataclass
class ExtractedFrame:
    index: int  # 从 1 开始的全局编号（按时间升序）
    file: str
    shot_index: int
    time_ms: int
    kind: str
    width: int
    height: int
    frame_index: int
    data: bytes = field(repr=False, default=b"")

    @property
    def bytes(self) -> int:
        return len(self.data)

    def manifest(self) -> dict:
        return {"index": self.index, "file": self.file, "shot_index": self.shot_index, "time_ms": self.time_ms,
                "kind": self.kind, "width": self.width, "height": self.height, "bytes": len(self.data),
                "frame_index": self.frame_index}


_pool: Optional[ThreadPoolExecutor] = None
_pool_lock = threading.Lock()


def _get_pool() -> ThreadPoolExecutor:
    global _pool
    with _pool_lock:
        if _pool is None:
            from .resources import default_threads

            _pool = ThreadPoolExecutor(max_workers=max(1, min(32, default_threads())), thread_name_prefix="jpeg")
        return _pool


def _encode(yuv: np.ndarray, quality: int) -> Tuple[bytes, np.ndarray, float]:
    """YUV420P → BGR → JPEG；同时返回 32×18 灰度图（去重用）。OpenCV 释放 GIL，可多线程并行。"""
    import cv2

    t = time.perf_counter()
    bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (32, 18), interpolation=cv2.INTER_AREA)
    return buf.tobytes(), gray.astype(np.float32), (time.perf_counter() - t) * 1000


def extract_frames(
    path: str,
    targets: List[Target],
    pts_ms: np.ndarray,
    width: int,
    height: int,
    opts: FrameOptions,
    decoder: str = "cpu",
    threads: Optional[int] = None,
    deadline: Optional[float] = None,
    cancel: Optional[threading.Event] = None,
    on_frame: Optional[Callable[["ExtractedFrame"], None]] = None,
) -> Tuple[List[ExtractedFrame], dict]:
    """第二遍顺序解码，只保留目标帧。返回 (帧列表, 耗时统计)。

    on_frame：每确定一张输出帧（编码完成、去重判断后）就按时间顺序回调一次，可用于边抽帧边上传。
    """
    stats = {"extract_ms": 0.0, "encode_ms": 0.0, "encode_cpu_ms": 0.0, "decoder": decoder,
             "targets": len(targets)}
    if not targets:
        return [], stats
    w, h = frame_size(width, height, opts)
    fbytes = w * h * 3 // 2
    ff = ffmpeg_binary()
    cmd = [ff, "-hide_banner", "-nostdin", "-nostats", "-loglevel", "error"]
    if decoder == "nvdec":
        cmd += ["-hwaccel", "cuda"]  # 解码在 GPU，帧拷回内存后在 CPU 缩放（与 CPU 部署像素一致）
    if threads:
        cmd += ["-filter_threads", str(threads), "-threads", str(threads)]
    vsync = ["-fps_mode", "passthrough"] if _ffmpeg_major(ff) >= 5 else ["-vsync", "passthrough"]
    cmd += ["-i", path, "-map", "0:v:0", "-an", "-sn", "-dn",
            "-vf", f"scale={w}:{h}:flags=bicubic,format=yuv420p", *vsync,
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"]

    want = {t.frame_index: t for t in targets}
    last = targets[-1].frame_index
    pool = _get_pool()
    futures: Dict[int, Future] = {}
    frames: List[ExtractedFrame] = []
    state = {"next": 0, "prev_gray": None, "prev_shot": None}

    def drain(block: bool):
        """按时间顺序处理已编码完成的目标帧：去重判断、编号、回调。"""
        while state["next"] < len(targets):
            t = targets[state["next"]]
            fut = futures.get(t.frame_index)
            if fut is None or (not block and not fut.done()):
                return
            data, gray, cpu_ms = fut.result()
            del futures[t.frame_index]
            state["next"] += 1
            stats["encode_cpu_ms"] += cpu_ms
            # 只与同一镜头内上一张保留的帧比较（很短的镜头只有一张中点帧，不会被去掉）
            if (opts.dedupe and t.kind == "middle" and state["prev_shot"] == t.shot_index
                    and float(np.abs(gray - state["prev_gray"]).mean()) < opts.dedupe_threshold):
                continue
            state["prev_gray"], state["prev_shot"] = gray, t.shot_index
            idx = len(frames) + 1
            f = ExtractedFrame(
                index=idx, file=f"{idx:05d}.jpg", shot_index=t.shot_index,
                time_ms=int(round(float(pts_ms[t.frame_index]))), kind=t.kind,
                width=w, height=h, frame_index=t.frame_index, data=data,
            )
            frames.append(f)
            if on_frame is not None:
                on_frame(f)

    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    err_buf: List[bytes] = []
    t_err = threading.Thread(target=lambda: err_buf.append(proc.stderr.read()), daemon=True)
    t_err.start()
    buf = bytearray(fbytes)
    view = memoryview(buf)
    n = 0
    aborted: Optional[Exception] = None
    try:
        while n <= last:
            if deadline is not None and time.monotonic() > deadline:
                aborted = DetectTimeout("抽帧超时")
                break
            if cancel is not None and cancel.is_set():
                aborted = DetectCancelled("已取消")
                break
            got = 0
            while got < fbytes:
                r = proc.stdout.readinto(view[got:])
                if not r:
                    break
                got += r
            if got < fbytes:
                break
            if n in want:
                yuv = np.frombuffer(bytes(buf), np.uint8).reshape(h * 3 // 2, w)
                futures[n] = pool.submit(_encode, yuv, opts.jpeg_quality)
                drain(block=False)
            n += 1
    except BaseException:
        for f in futures.values():
            f.cancel()
        raise
    finally:
        # 最后一个目标帧之后的部分不需要解码
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        t_err.join(timeout=5)
    t1 = time.monotonic()
    stats["extract_ms"] = round((t1 - t0) * 1000, 1)
    if aborted is not None:
        for f in futures.values():
            f.cancel()
        raise aborted
    if n <= last:
        for f in futures.values():
            f.cancel()
        msg = b"".join(err_buf).decode("utf-8", "replace")[-800:]
        raise VideoDecodeError(f"第二遍解码帧数不足（{n}，需要到第 {last} 帧）：{msg}")

    drain(block=True)  # 处理剩余帧（按时间顺序去重）
    stats["encode_ms"] = round((time.monotonic() - t1) * 1000, 1)  # 解码结束后等待编码完成的时间
    stats["encode_cpu_ms"] = round(stats["encode_cpu_ms"], 1)
    stats["deduped"] = len(targets) - len(frames)
    return frames, stats


def write_zip(path_or_buf, frames: List[ExtractedFrame]):
    """压缩包：所有 JPEG（不再压缩）+ manifest.json（内容同返回的 frames）。"""
    with zipfile.ZipFile(path_or_buf, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr("manifest.json", json.dumps([f.manifest() for f in frames], ensure_ascii=False, indent=1),
                   compress_type=zipfile.ZIP_DEFLATED)
        for f in frames:
            z.writestr(f.file, f.data)
