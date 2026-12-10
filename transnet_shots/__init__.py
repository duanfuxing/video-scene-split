"""transnet_shots：基于 TransNet V2 的镜头切换检测（不依赖 Web 框架）。

    from transnet_shots import detect
    result = detect("video.mp4")          # DetectResult
    result.to_dict()                       # {duration_ms, frame_count, fps_mode, shots, transitions, ...}

需要复用模型或指定设备时：
    from transnet_shots import ShotDetector
    det = ShotDetector(backend="auto", device="auto")
    det.detect("a.mp4", threshold=0.5)
"""

from .detector import MODEL_VERSION, DetectResult, ShotDetector, detect, detect_with_frames, get_detector
from .frames import ExtractedFrame, FrameOptions, plan_targets, write_zip
from .errors import (
    BackendUnavailable,
    DetectCancelled,
    DetectTimeout,
    ShotDetectError,
    VideoDecodeError,
)
from .postprocess import PostprocessOptions

__version__ = "2.0.0"

__all__ = [
    "detect", "detect_with_frames", "FrameOptions", "ExtractedFrame", "write_zip", "plan_targets", "get_detector", "ShotDetector", "DetectResult", "PostprocessOptions", "MODEL_VERSION",
    "ShotDetectError", "VideoDecodeError", "DetectTimeout", "DetectCancelled", "BackendUnavailable",
]
