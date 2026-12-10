"""ShotDetector：加载一次模型，可重复调用 detect() / detect_with_frames()。

检测：ffmpeg 解码 48×27 小图，与推理流式重叠（边解码边推理）。
抽帧：检测完成后第二遍顺序解码，只保留目标帧（见 frames.py）。
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .backends import DEFAULT_MODEL_DIR
from .resources import available_cpus, default_threads
from .decode import FrameStream, probe
from .device import select_backend, select_decoder
from .errors import DetectCancelled, DetectTimeout, VideoDecodeError
from .frames import ExtractedFrame, FrameOptions, extract_frames, plan_targets
from .postprocess import PostprocessOptions, build_result, fps_mode

log = logging.getLogger("transnet_shots")

MODEL_VERSION = "transnetv2"


@dataclass
class DetectResult:
    duration_ms: int
    frame_count: int
    fps_mode: str  # "cfr" | "vfr"
    avg_fps: float
    width: int
    height: int
    shots: List[dict]
    transitions: List[dict]
    device: Dict[str, str]  # {"inference": "cpu"|"cuda", "decode": "cpu"|"nvdec"}
    backend: str
    model: str
    timing: Dict[str, float]
    elapsed_ms: int
    scores: Optional[Dict[str, List[float]]] = None  # include_scores=True 时返回逐帧概率

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["scores"] is None:
            d.pop("scores")
        return d


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default) or default


class StreamingPredictor:
    """与官方 TransNetV2.predict_frames 等价的窗口推理（100 帧窗口、步长 50、取中间 50 帧，
    首尾用第一/最后一帧填充），但帧可以分批到达：窗口所需的帧到齐就推理。"""

    def __init__(self, backend, batch_size: int, capacity: int = 4096):
        self.backend = backend
        self.batch_size = max(1, batch_size)
        cap = max(capacity, 256)
        self.frames = np.empty((cap, 27, 48, 3), np.uint8)
        self.single = np.zeros(cap, np.float32)
        self.many = np.zeros(cap, np.float32)
        self.n = 0
        self.next_w = 0
        self.infer_ms = 0.0
        self.windows = 0

    def add(self, frames: np.ndarray):
        m = len(frames)
        if self.n + m > len(self.frames):
            cap = max(len(self.frames) * 2, self.n + m)
            self.frames = np.concatenate([self.frames[: self.n], np.empty((cap - self.n, 27, 48, 3), np.uint8)])
            self.single = np.concatenate([self.single, np.zeros(cap - len(self.single), np.float32)])
            self.many = np.concatenate([self.many, np.zeros(cap - len(self.many), np.float32)])
        self.frames[self.n : self.n + m] = frames
        self.n += m

    @property
    def final_upto(self) -> int:
        return min(self.next_w * 50, self.n)

    def run(self, final: bool, deadline=None, cancel=None):
        n = self.n
        total_w = (n + 49) // 50 if final else None
        while True:
            ready = []
            w = self.next_w
            while len(ready) < self.batch_size:
                if final:
                    if w >= total_w:
                        break
                elif 50 * w + 74 >= n:  # 窗口最后一帧（50w+74）还没到
                    break
                ready.append(w)
                w += 1
            if not ready or (not final and len(ready) < self.batch_size):
                return
            if deadline is not None and time.monotonic() > deadline:
                raise DetectTimeout("推理超时")
            if cancel is not None and cancel.is_set():
                raise DetectCancelled("已取消")
            idx = np.stack([np.clip(np.arange(50 * w - 25, 50 * w + 75), 0, n - 1) for w in ready])
            batch = self.frames[idx]
            t = time.perf_counter()
            s_out, m_out = self.backend.run(batch)
            self.infer_ms += (time.perf_counter() - t) * 1000
            for j, w in enumerate(ready):
                lo = 50 * w
                hi = min(lo + 50, n)
                self.single[lo:hi] = s_out[j, 25 : 25 + hi - lo]
                self.many[lo:hi] = m_out[j, 25 : 25 + hi - lo]
            self.windows += len(ready)
            self.next_w = ready[-1] + 1


class ShotDetector:
    """镜头切换检测器。

    参数（均可用环境变量设置默认值）：
      backend: "auto" | "onnxruntime" | "torch"      (TRANSNET_BACKEND，默认 auto)
      device:  "auto" | "cpu" | "cuda"               (TRANSNET_DEVICE，默认 auto)
      decoder: "auto" | "cpu" | "nvdec"              (TRANSNET_DECODE，默认 auto)
      batch_size: 每批窗口数                          (TRANSNET_BATCH_SIZE，CPU 默认 4，GPU 默认 16)
      threads: 解码/推理/JPEG 编码线程数              (TRANSNET_THREADS，默认可用核数的一半)
    """

    def __init__(
        self,
        backend: Optional[str] = None,
        device: Optional[str] = None,
        decoder: Optional[str] = None,
        batch_size: Optional[int] = None,
        threads: Optional[int] = None,
        model_dir: str = DEFAULT_MODEL_DIR,
        options: Optional[PostprocessOptions] = None,
    ):
        backend = backend or _env("TRANSNET_BACKEND", "auto")
        device = device or _env("TRANSNET_DEVICE", "auto")
        decoder = decoder or _env("TRANSNET_DECODE", "auto")
        threads = int(threads) if threads else default_threads()
        self.threads = threads
        t0 = time.monotonic()
        self.backend, bs, bench, reason = select_backend(backend, device, model_dir=model_dir, threads=threads)
        self.batch_size = batch_size or bs
        has_cuda = self.backend.device == "cuda" or any(
            k.endswith(":cuda") and v.get("available") for k, v in bench.items()
        )
        self.decoder, dec_bench, dec_reason = select_decoder(decoder, has_cuda=has_cuda)
        # ffmpeg 解码线程数，默认与 threads 相同（AutoDL 实测减少解码线程只会更慢）
        env_dt = os.environ.get("TRANSNET_DECODE_THREADS", "").strip()
        self.decode_threads = int(env_dt) if env_dt and int(env_dt) > 0 else threads
        self.options = options or PostprocessOptions()
        self.selection = {
            "backend": self.backend.name,
            "inference_device": self.backend.device,
            "decoder": self.decoder,
            "batch_size": self.batch_size,
            "threads": threads,
            "decode_threads": self.decode_threads,
            "available_cpus": available_cpus(),
            "reason": reason,
            "decode_reason": dec_reason,
            "inference_benchmark": bench,
            "decode_benchmark": dec_bench,
            "startup_ms": round((time.monotonic() - t0) * 1000),
        }
        log.info("设备选择：%s；%s；批大小 %d", reason, dec_reason, self.batch_size)
        log.info("测速明细：推理 %s 解码 %s", bench, dec_bench)

    # ------------------------------------------------------------------ 内部

    def _opts(self, threshold, many_threshold, min_gradual_frames) -> PostprocessOptions:
        o = self.options
        opts = PostprocessOptions(
            threshold=o.threshold if threshold is None else float(threshold),
            many_threshold=o.many_threshold if many_threshold is None else float(many_threshold),
            min_gradual_frames=o.min_gradual_frames if min_gradual_frames is None else int(min_gradual_frames),
        )
        if not (0 < opts.threshold < 1 and 0 < opts.many_threshold < 1):
            raise ValueError("threshold / many_threshold 必须在 (0, 1) 之间")
        if opts.min_gradual_frames < 1:
            raise ValueError("min_gradual_frames 必须 >= 1")
        return opts

    def _run(self, path, opts, deadline, cancel, decoder: str):
        """第一遍：解码 48×27 小图，与推理流式重叠。"""
        info = probe(path)
        cap = int((info.nb_frames or 0) * 1.05) + 64 if info.nb_frames else 4096
        pred = StreamingPredictor(self.backend, self.batch_size, capacity=cap)
        fs = FrameStream(path, decoder=decoder, deadline=deadline, cancel=cancel, threads=self.decode_threads)
        for chunk in fs:
            pred.add(chunk.frames)
            pred.run(False, deadline, cancel)
        pred.run(True, deadline, cancel)
        return info, fs, pred

    def _run_with_fallback(self, path, opts, deadline, cancel):
        if self.decoder == "nvdec":
            try:
                return self._run(path, opts, deadline, cancel, "nvdec")
            except VideoDecodeError as e:
                log.warning("NVDEC 解码失败，回退 CPU：%s", str(e)[:300])
        return self._run(path, opts, deadline, cancel, "cpu")

    def _result(self, t0, info, fs, pred, opts, include_scores, extra_timing=None) -> DetectResult:
        n = fs.frame_count
        single, many = pred.single[:n], pred.many[:n]
        shots, transitions = build_result(single, many, fs.pts_ms, fs.end_ms, opts)
        span = fs.end_ms - float(fs.pts_ms[0])
        timing = {"decode_ms": round(fs.decode_ms, 1), "inference_ms": round(pred.infer_ms, 1)}
        if extra_timing:
            timing.update(extra_timing)
        return DetectResult(
            duration_ms=int(round(fs.end_ms)),
            frame_count=n,
            fps_mode=fps_mode(fs.pts_ms),
            avg_fps=round(n * 1000.0 / span, 3) if span > 0 else 0.0,
            width=info.width,
            height=info.height,
            shots=shots,
            transitions=transitions,
            device={"inference": self.backend.device, "decode": fs.decoder},
            backend=self.backend.name,
            model=MODEL_VERSION,
            timing=timing,
            elapsed_ms=int(round((time.monotonic() - t0) * 1000)),
            scores={"single": np.round(single, 5).tolist(), "many": np.round(many, 5).tolist(),
                    "pts_ms": np.round(fs.pts_ms, 3).tolist()} if include_scores else None,
        )

    # ------------------------------------------------------------------ 公开接口

    def predict(self, frames: np.ndarray, deadline=None, cancel=None):
        """对已解码的 48×27 帧做推理，返回 (single, many) 逐帧概率。"""
        pred = StreamingPredictor(self.backend, self.batch_size, capacity=len(frames))
        pred.add(frames)
        pred.run(True, deadline, cancel)
        n = len(frames)
        return pred.single[:n].copy(), pred.many[:n].copy()

    def detect(
        self,
        video_path: str,
        threshold: Optional[float] = None,
        many_threshold: Optional[float] = None,
        min_gradual_frames: Optional[int] = None,
        include_scores: bool = False,
        timeout: Optional[float] = None,
        cancel: Optional[threading.Event] = None,
    ) -> DetectResult:
        """检测镜头切换。timeout 为秒，超时抛 DetectTimeout。"""
        t0 = time.monotonic()
        deadline = t0 + timeout if timeout else None
        opts = self._opts(threshold, many_threshold, min_gradual_frames)
        info, fs, pred = self._run_with_fallback(video_path, opts, deadline, cancel)
        return self._result(t0, info, fs, pred, opts, include_scores)

    def detect_with_frames(
        self,
        video_path: str,
        frame_options: Optional[FrameOptions] = None,
        threshold: Optional[float] = None,
        many_threshold: Optional[float] = None,
        min_gradual_frames: Optional[int] = None,
        include_scores: bool = False,
        timeout: Optional[float] = None,
        cancel: Optional[threading.Event] = None,
        on_frame=None,
    ) -> Tuple[DetectResult, List[ExtractedFrame]]:
        """检测镜头并按镜头抽帧（规则见 frames.py）。返回 (结果, 帧列表)。

        on_frame(frame)：每确定一张输出帧就按时间顺序回调（可用于边抽帧边上传）。

        第一遍解码 48×27 小图做检测；第二遍顺序解码，只保留目标帧缩放、去重、编码 JPEG。
        result.timing 增加：detect_ms（第一遍，含推理）、extract_ms（第二遍解码与缩放）、
        encode_ms（第二遍结束后等待编码完成）、encode_cpu_ms（JPEG 编码累计 CPU 时间）。
        """
        t0 = time.monotonic()
        deadline = t0 + timeout if timeout else None
        opts = self._opts(threshold, many_threshold, min_gradual_frames)
        fo = frame_options or FrameOptions()
        fo.validate()
        info, fs, pred = self._run_with_fallback(video_path, opts, deadline, cancel)
        t1 = time.monotonic()
        n = fs.frame_count
        shots, transitions = build_result(pred.single[:n], pred.many[:n], fs.pts_ms, fs.end_ms, opts)
        targets = plan_targets(shots, transitions, fs.pts_ms, fs.end_ms, fo)
        frames, st = None, None
        emitted = [0]

        def _cb(f):
            emitted[0] += 1
            if on_frame is not None:
                on_frame(f)

        if self.decoder == "nvdec":
            try:
                frames, st = extract_frames(video_path, targets, fs.pts_ms, info.width, info.height, fo,
                                            "nvdec", self.decode_threads, deadline, cancel, _cb)
            except VideoDecodeError as e:
                if emitted[0]:
                    raise  # 已经输出过帧（例如已开始上传），不能重来
                log.warning("第二遍 NVDEC 解码失败，回退 CPU：%s", str(e)[:300])
        if frames is None:
            frames, st = extract_frames(video_path, targets, fs.pts_ms, info.width, info.height, fo,
                                        "cpu", self.decode_threads, deadline, cancel, _cb)
        extra = {
            "detect_ms": round((t1 - t0) * 1000, 1),
            "extract_ms": st["extract_ms"],
            "encode_ms": st["encode_ms"],
            "encode_cpu_ms": st["encode_cpu_ms"],
            "frames_planned": st["targets"],
            "frames_deduped": st.get("deduped", 0),
        }
        res = self._result(t0, info, fs, pred, opts, include_scores, extra)
        return res, frames


_default: Optional[ShotDetector] = None
_default_lock = threading.Lock()


def get_detector() -> ShotDetector:
    global _default
    with _default_lock:
        if _default is None:
            _default = ShotDetector()
        return _default


def detect(video_path: str, **kwargs) -> DetectResult:
    """便捷函数：用进程内共享的 ShotDetector 检测（首次调用时加载模型并选择设备）。"""
    return get_detector().detect(video_path, **kwargs)


def detect_with_frames(video_path: str, frame_options: Optional[FrameOptions] = None, **kwargs):
    """便捷函数：检测并抽帧。"""
    return get_detector().detect_with_frames(video_path, frame_options, **kwargs)
