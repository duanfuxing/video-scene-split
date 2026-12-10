"""启动时自动选择推理后端/设备和解码方式。

推理：对每个可用的 (后端, 设备) 组合，用同一批随机输入预热后测速，选每窗口耗时最短的。
解码：GPU 环境下用 ffmpeg 生成一段 1080p 测试视频，分别用 CPU 和 NVDEC 解码测速，选更快的。
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .backends import DEFAULT_MODEL_DIR, Backend, create_backend, cuda_candidates
from .errors import BackendUnavailable

log = logging.getLogger("transnet_shots")

BACKEND_ORDER = ["onnxruntime", "torch"]


@dataclass
class Selection:
    backend: Backend
    decoder: str
    batch_size: int
    benchmark: Dict[str, dict] = field(default_factory=dict)  # 每个候选的测速结果
    reason: str = ""


def _bench_backend(backend: Backend, batch_size: int, rounds: int) -> float:
    """返回每个 100 帧窗口的平均耗时（毫秒）。"""
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, size=(batch_size, 100, 27, 48, 3), dtype=np.uint8)
    backend.run(x)  # 预热（CUDA 初始化、cuDNN 选算法等）
    backend.run(x)
    t0 = time.perf_counter()
    for _ in range(rounds):
        backend.run(x)
    return (time.perf_counter() - t0) * 1000.0 / (rounds * batch_size)


def default_batch_size(device: str) -> int:
    env = os.environ.get("TRANSNET_BATCH_SIZE")
    if env:
        return max(1, int(env))
    return 16 if device == "cuda" else 4


def select_backend(
    backend: str = "auto",
    device: str = "auto",
    model_dir: str = DEFAULT_MODEL_DIR,
    threads: int = 0,
    bench_rounds: int = 3,
) -> Tuple[Backend, int, Dict[str, dict], str]:
    backend = backend.lower()
    device = device.lower()
    names = BACKEND_ORDER if backend == "auto" else [backend]
    if device == "auto":
        cuda = cuda_candidates()
        devices = ["cpu"] + (["cuda"] if any(cuda.get(n) for n in names if n in cuda) else [])
    else:
        devices = [device]

    candidates: List[Tuple[str, str]] = [(n, d) for d in devices for n in names]
    results: Dict[str, dict] = {}
    loaded: List[Tuple[float, Backend, int]] = []
    for n, d in candidates:
        key = f"{n}:{d}"
        try:
            b = create_backend(n, d, model_dir=model_dir, threads=threads)
        except BackendUnavailable as e:
            results[key] = {"available": False, "error": str(e)}
            continue
        except Exception as e:  # CUDA 库缺失等
            results[key] = {"available": False, "error": f"{type(e).__name__}: {e}"}
            continue
        bs = default_batch_size(d)
        if len(candidates) == 1:
            ms = None  # 只有一个候选时不必测速，节省启动时间
        else:
            try:
                ms = _bench_backend(b, bs, bench_rounds)
            except Exception as e:
                results[key] = {"available": False, "error": f"测速失败 {type(e).__name__}: {e}"}
                continue
        results[key] = {"available": True, "ms_per_window": None if ms is None else round(ms, 2), "batch_size": bs}
        loaded.append((ms if ms is not None else 0.0, b, bs))

    if not loaded:
        raise BackendUnavailable(f"没有可用的推理后端：{results}")
    loaded.sort(key=lambda t: t[0])
    best_ms, best, best_bs = loaded[0]
    for _, b, _ in loaded[1:]:
        del b
    if len(candidates) == 1:
        reason = f"按配置使用 {best.label}"
    else:
        reason = f"自动测速选择 {best.label}（{best_ms:.1f} ms/窗口）"
    return best, best_bs, results, reason


def _make_test_video(path: str, seconds: int = 4):
    from .decode import ffmpeg_binary

    subprocess.run(
        [ffmpeg_binary(), "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", f"testsrc2=size=1920x1080:rate=30:duration={seconds}",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", path],
        check=True, timeout=120,
    )


def select_decoder(decoder: str = "auto", has_cuda: bool = False) -> Tuple[str, Dict[str, dict], str]:
    """返回 (decoder, 测速结果, 原因)。"""
    from .decode import decode_video, nvdec_available

    decoder = decoder.lower()
    if decoder == "cpu":
        return "cpu", {}, "按配置使用 CPU 解码"
    if decoder == "auto" and not has_cuda:
        return "cpu", {}, "无 GPU，使用 CPU 解码"
    if not nvdec_available():
        return "cpu", {"nvdec": {"available": False, "error": "ffmpeg 不支持 -hwaccel cuda"}}, "ffmpeg 不支持 NVDEC，使用 CPU 解码"

    results: Dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "bench.mp4")
        try:
            _make_test_video(path)
        except Exception as e:
            return "cpu", {"error": f"生成测试视频失败: {e}"}, "解码测速失败，使用 CPU 解码"
        speeds = {}
        for dec in ["cpu", "nvdec"]:
            try:
                decode_video(path, decoder=dec)  # 预热
                v = decode_video(path, decoder=dec)
                speeds[dec] = v.decode_ms
                results[dec] = {"available": True, "ms_per_1080p_sec": round(v.decode_ms / 4, 1)}
            except Exception as e:
                results[dec] = {"available": False, "error": str(e)[:300]}
    if decoder == "nvdec":
        if "nvdec" in speeds:
            return "nvdec", results, "按配置使用 NVDEC 解码"
        return "cpu", results, "NVDEC 不可用，回退 CPU 解码"
    if "nvdec" in speeds and speeds["nvdec"] < speeds.get("cpu", float("inf")):
        return "nvdec", results, "自动测速选择 NVDEC 解码"
    return "cpu", results, "自动测速选择 CPU 解码"
