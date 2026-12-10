"""结果存储：火山引擎 TOS（对象存储）。

服务端用 TRANSNET_TOS_ENDPOINT 上传（AutoDL 用外网域名，火山引擎内的机器可用内网域名）；
返回对象 key，以及可选的签名 URL（默认用内网域名签名，调用方在火山引擎内网直接下载）。

对象布局（每次请求一个目录）：
  {prefix}{YYYYMMDD}/{request_id}/frames/00001.jpg ...
  {prefix}{YYYYMMDD}/{request_id}/manifest.json   内容同返回的 frames
  {prefix}{YYYYMMDD}/{request_id}/result.json     完整返回结果
过期清理由桶的生命周期规则负责（服务不删除）。
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutTimeout
from typing import List, Optional, Tuple

log = logging.getLogger("service.storage")


class UploadError(Exception):
    pass


class UploadTimeout(Exception):
    pass


class TosStorage:
    def __init__(self, settings):
        import tos  # 只有启用 TOS 时才需要安装 tos 包

        self._tos = tos
        self.s = settings
        self.client = tos.TosClientV2(
            settings.tos_ak, settings.tos_sk, settings.tos_endpoint, settings.tos_region,
            max_retry_count=3, request_timeout=60, connection_time=10,
            high_latency_log_threshold=10_000,
        )
        self.pool = ThreadPoolExecutor(max_workers=settings.tos_upload_workers, thread_name_prefix="tos")

    def describe(self) -> dict:
        return {"type": "tos", "bucket": self.s.tos_bucket, "region": self.s.tos_region,
                "endpoint": self.s.tos_endpoint, "presign_endpoint": self.s.tos_presign_endpoint or self.s.tos_endpoint,
                "presign_expires": self.s.tos_presign_expires, "prefix": self.s.tos_prefix}

    def check(self):
        """启动自检：能否访问桶（列一次前缀）。"""
        self.client.list_objects_type2(self.s.tos_bucket, prefix=self.s.tos_prefix, max_keys=1)

    def session(self, request_id: str) -> "TosSession":
        return TosSession(self, request_id)

    def presign(self, key: str) -> Optional[str]:
        if self.s.tos_presign_expires <= 0:
            return None
        ep = self.s.tos_presign_endpoint or None
        return self.client.pre_signed_url(
            self._tos.HttpMethodType.Http_Method_Get, self.s.tos_bucket, key,
            expires=self.s.tos_presign_expires, alternative_endpoint=ep,
        ).signed_url


class TosSession:
    """一次请求的上传会话：抽帧过程中逐帧提交，结束时等待全部完成。"""

    def __init__(self, store: TosStorage, request_id: str):
        self.store = store
        self.prefix = f"{store.s.tos_prefix}{time.strftime('%Y%m%d')}/{request_id}/"
        self.futs: List[Tuple[str, Future]] = []
        self.bytes = 0

    def _put(self, key: str, data: bytes, content_type: str):
        self.store.client.put_object(self.store.s.tos_bucket, key, content=data, content_type=content_type)

    def put(self, name: str, data: bytes, content_type: str) -> str:
        key = self.prefix + name
        self.bytes += len(data)
        self.futs.append((key, self.store.pool.submit(self._put, key, data, content_type)))
        return key

    def put_frame(self, frame) -> str:
        return self.put("frames/" + frame.file, frame.data, "image/jpeg")

    def put_json(self, name: str, obj) -> str:
        return self.put(name, json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8"),
                        "application/json; charset=utf-8")

    def wait(self, deadline: Optional[float] = None):
        """等待已提交的上传全部完成；失败抛 UploadError，超过截止时间抛 UploadTimeout。"""
        for key, fut in self.futs:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                fut.result(timeout=remaining)
            except FutTimeout:
                self.cancel()
                raise UploadTimeout(f"上传 TOS 超时：{key}")
            except Exception as e:  # noqa: BLE001
                self.cancel()
                msg = getattr(e, "message", None) or str(e)
                raise UploadError(f"上传 TOS 失败：{key}：{type(e).__name__}: {msg[:300]}")
        self.futs.clear()

    def cancel(self):
        for _, fut in self.futs:
            fut.cancel()

    def key(self, name: str) -> str:
        return self.prefix + name
