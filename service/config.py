"""服务配置：全部来自环境变量（scripts/start.sh 会加载 .env）。"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List


def _int(name: str, default: int) -> int:
    v = os.environ.get(name, "").strip()
    return int(v) if v else default


def _str(name: str, default: str) -> str:
    v = os.environ.get(name, "").strip()
    return v or default


@dataclass
class Settings:
    host: str = field(default_factory=lambda: _str("TRANSNET_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _int("TRANSNET_PORT", 6006))
    api_keys: List[str] = field(
        default_factory=lambda: [k.strip() for k in os.environ.get("TRANSNET_API_KEYS", "").split(",") if k.strip()]
    )
    max_concurrency: int = field(default_factory=lambda: max(1, _int("TRANSNET_MAX_CONCURRENCY", 1)))
    max_queue: int = field(default_factory=lambda: max(0, _int("TRANSNET_MAX_QUEUE", 16)))
    timeout: int = field(default_factory=lambda: max(1, _int("TRANSNET_TIMEOUT", 600)))
    max_upload_mb: int = field(default_factory=lambda: max(1, _int("TRANSNET_MAX_UPLOAD_MB", 2048)))
    work_dir: str = field(default_factory=lambda: os.path.abspath(_str("TRANSNET_WORK_DIR", "./work")))
    result_ttl: int = field(default_factory=lambda: max(60, _int("TRANSNET_RESULT_TTL", 3600)))
    public_base_url: str = field(default_factory=lambda: _str("TRANSNET_PUBLIC_BASE_URL", "").rstrip("/"))
    # 下载 URL 时是否使用环境变量里的代理（HTTP_PROXY/HTTPS_PROXY/ALL_PROXY）
    download_use_proxy: bool = field(default_factory=lambda: _str("TRANSNET_DOWNLOAD_USE_PROXY", "1") not in ("0", "false", "no"))
    download_connect_timeout: int = field(default_factory=lambda: _int("TRANSNET_DOWNLOAD_CONNECT_TIMEOUT", 15))

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024
