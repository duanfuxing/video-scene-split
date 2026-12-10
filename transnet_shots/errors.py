"""检测核心抛出的异常。服务层按类型映射为 HTTP 状态码。"""


class ShotDetectError(Exception):
    """所有检测错误的基类。"""

    code = "DETECT_ERROR"


class VideoDecodeError(ShotDetectError):
    """视频无法打开或解码（文件损坏、不是视频、没有视频流等）。"""

    code = "INVALID_VIDEO"


class DetectTimeout(ShotDetectError):
    """处理超过截止时间。"""

    code = "TIMEOUT"


class DetectCancelled(ShotDetectError):
    """处理被调用方取消。"""

    code = "CANCELLED"


class BackendUnavailable(ShotDetectError):
    """请求的推理后端或设备不可用。"""

    code = "BACKEND_UNAVAILABLE"
