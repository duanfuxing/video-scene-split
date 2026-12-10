"""镜头切换检测 HTTP 服务（FastAPI + uvicorn）。

接口：
  GET  /healthz                     健康检查（无需鉴权）：模型、设备、测速结果、队列
  POST /v1/shots                    镜头检测
  POST /v1/shots-with-frames        镜头检测 + 按镜头抽帧（同一次解码）
  POST /v1/split                    按镜头切出视频文件
  GET  /v1/results/{id}/{file}      下载结果压缩包（保留 TRANSNET_RESULT_TTL 秒）

输入：multipart/form-data（字段 file 上传视频，或字段 url）或 application/json（{"url": ...}），
其余参数放在同一个表单/JSON 里。详见 README。
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import logging.handlers
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional, Tuple

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

import transnet_shots
from transnet_shots import (
    BackendUnavailable,
    DetectCancelled,
    DetectTimeout,
    FrameOptions,
    ShotDetector,
    VideoDecodeError,
    write_zip,
)
from transnet_shots.decode import ffmpeg_version

from .config import Settings
from .storage import TosStorage, UploadError, UploadTimeout

log = logging.getLogger("service")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def _setup_logging():
    log_dir = os.environ.get("TRANSNET_LOG_DIR", "./logs")
    os.makedirs(log_dir, exist_ok=True)
    root = logging.getLogger()
    if any(getattr(h, "_transnet", False) for h in root.handlers):
        return
    fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    fh = logging.handlers.RotatingFileHandler(
        os.path.join(log_dir, "service.log"), maxBytes=20 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    fh.setFormatter(fmt)
    fh._transnet = True
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    sh._transnet = True
    root.addHandler(fh)
    root.addHandler(sh)
    root.setLevel(logging.INFO)


# ---------------------------------------------------------------- 状态


class State:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.detector: Optional[ShotDetector] = None
        self.executor = ThreadPoolExecutor(max_workers=settings.max_concurrency, thread_name_prefix="job")
        self.sem = asyncio.Semaphore(settings.max_concurrency)
        self.running = 0
        self.waiting = 0
        self.started_at = time.time()
        self.processed = 0
        self.failed = 0
        self.tos: Optional[TosStorage] = None
        for sub in ("uploads", "results"):
            os.makedirs(os.path.join(settings.work_dir, sub), exist_ok=True)


def get_state(request: Request) -> State:
    return request.app.state.svc


# ---------------------------------------------------------------- 应用


@asynccontextmanager
async def lifespan(app: FastAPI):
    _setup_logging()
    settings = Settings()
    st = State(settings)
    app.state.svc = st
    if not settings.api_keys:
        log.warning("未配置 TRANSNET_API_KEYS，接口不鉴权（仅限内网使用）")
    if settings.storage not in ("local", "tos"):
        raise RuntimeError("TRANSNET_STORAGE 只能是 local 或 tos")
    if settings.tos_configured:
        st.tos = TosStorage(settings)
        try:
            await asyncio.to_thread(st.tos.check)
            log.info("TOS 可用：bucket=%s endpoint=%s prefix=%s", settings.tos_bucket, settings.tos_endpoint,
                     settings.tos_prefix)
        except Exception as e:  # noqa: BLE001
            msg = f"TOS 访问失败：{type(e).__name__}: {getattr(e, 'message', None) or e}"
            if settings.storage == "tos":
                raise RuntimeError(msg)
            log.warning("%s（默认存储为 local，TOS 请求将失败）", msg)
    elif settings.storage == "tos":
        raise RuntimeError("TRANSNET_STORAGE=tos 但未配置 TRANSNET_TOS_BUCKET / TRANSNET_TOS_AK / TRANSNET_TOS_SK")
    log.info("加载模型并选择设备 ...")
    st.detector = await asyncio.to_thread(ShotDetector)
    log.info("服务就绪：%s", json.dumps(st.detector.selection, ensure_ascii=False))
    cleaner = asyncio.create_task(_cleanup_loop(st))
    try:
        yield
    finally:
        cleaner.cancel()
        st.executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title="video-scene-split", version=transnet_shots.__version__, lifespan=lifespan)


async def _cleanup_loop(st: State):
    root = os.path.join(st.settings.work_dir, "results")
    up = os.path.join(st.settings.work_dir, "uploads")
    while True:
        try:
            now = time.time()
            for d, ttl in ((root, st.settings.result_ttl), (up, st.settings.timeout + 600)):
                for name in os.listdir(d):
                    p = os.path.join(d, name)
                    try:
                        if now - os.path.getmtime(p) > ttl:
                            shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
                    except OSError:
                        pass
        except Exception as e:  # noqa: BLE001
            log.warning("清理结果目录失败：%s", e)
        await asyncio.sleep(60)


# ---------------------------------------------------------------- 错误处理


def _err(status: int, code: str, message: str, rid: Optional[str] = None) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message, "request_id": rid}})


@app.exception_handler(ApiError)
async def _api_error(request: Request, exc: ApiError):
    return _err(exc.status, exc.code, exc.message, getattr(request.state, "rid", None))


@app.exception_handler(RequestValidationError)
async def _validation_error(request: Request, exc: RequestValidationError):
    return _err(422, "INVALID_PARAMS", str(exc.errors()), getattr(request.state, "rid", None))


@app.exception_handler(StarletteHTTPException)
async def _http_error(request: Request, exc: StarletteHTTPException):
    code = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}.get(exc.status_code, "HTTP_ERROR")
    return _err(exc.status_code, code, str(exc.detail), getattr(request.state, "rid", None))


@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    rid = getattr(request.state, "rid", None)
    log.exception("未处理的异常 rid=%s", rid)
    return _err(500, "INTERNAL_ERROR", f"服务器内部错误：{type(exc).__name__}: {exc}", rid)


# ---------------------------------------------------------------- 鉴权、参数


def _auth(request: Request, st: State):
    keys = st.settings.api_keys
    if not keys:
        return
    got = request.headers.get("x-api-key", "")
    if not got:
        a = request.headers.get("authorization", "")
        if a.lower().startswith("bearer "):
            got = a[7:].strip()
    if not got or not any(hmac.compare_digest(got.encode(), k.encode()) for k in keys):
        raise ApiError(401, "UNAUTHORIZED", "缺少或错误的访问密钥（请求头 X-API-Key 或 Authorization: Bearer <key>）")


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}


def p_bool(params: dict, name: str, default: bool) -> bool:
    v = params.get(name)
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in _TRUE:
        return True
    if s in _FALSE:
        return False
    raise ApiError(422, "INVALID_PARAMS", f"参数 {name} 必须是布尔值（true/false）")


def p_num(params: dict, name: str, default, typ=float, lo=None, hi=None):
    v = params.get(name)
    if v is None or v == "":
        return default
    try:
        x = typ(v)
    except (TypeError, ValueError):
        raise ApiError(422, "INVALID_PARAMS", f"参数 {name} 必须是{'整数' if typ is int else '数字'}")
    if (lo is not None and x < lo) or (hi is not None and x > hi):
        raise ApiError(422, "INVALID_PARAMS", f"参数 {name} 超出范围 [{lo}, {hi}]")
    return x


def p_choice(params: dict, name: str, default: str, choices) -> str:
    v = params.get(name)
    if v is None or v == "":
        return default
    v = str(v).strip().lower()
    if v not in choices:
        raise ApiError(422, "INVALID_PARAMS", f"参数 {name} 只能是 {', '.join(choices)}")
    return v


# ---------------------------------------------------------------- 输入


async def _read_input(request: Request, st: State, deadline: float, rid: str) -> Tuple[Dict[str, Any], str]:
    """返回 (参数, 本地视频路径)。"""
    s = st.settings
    ctype = request.headers.get("content-type", "").lower()
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > s.max_upload_bytes + 1024 * 1024:
        raise ApiError(413, "FILE_TOO_LARGE", f"请求体超过上限 {s.max_upload_mb} MB")
    dest = os.path.join(s.work_dir, "uploads", rid)
    params: Dict[str, Any] = {}
    if ctype.startswith("multipart/form-data"):
        form = await request.form()
        upload = None
        for k, v in form.multi_items():
            if hasattr(v, "filename") and hasattr(v, "file"):
                if k == "file":
                    upload = v
            else:
                params[k] = v
        if upload is not None:
            if params.get("url") or params.get("video_url"):
                raise ApiError(422, "INVALID_PARAMS", "file 和 video_url 只能二选一")

            def _save():
                with open(dest, "wb") as f:
                    shutil.copyfileobj(upload.file, f, 4 * 1024 * 1024)
                return os.path.getsize(dest)

            size = await asyncio.to_thread(_save)
            await upload.close()
            if size == 0:
                raise ApiError(400, "INVALID_VIDEO", "上传的文件为空")
            if size > s.max_upload_bytes:
                raise ApiError(413, "FILE_TOO_LARGE", f"文件超过上限 {s.max_upload_mb} MB")
            return params, dest
    elif ctype.startswith("application/json"):
        try:
            body = await request.json()
        except Exception:
            raise ApiError(400, "INVALID_JSON", "请求体不是合法的 JSON")
        if not isinstance(body, dict):
            raise ApiError(400, "INVALID_JSON", "JSON 请求体必须是对象")
        params = body
    elif ctype.startswith("application/x-www-form-urlencoded"):
        form = await request.form()
        params = dict(form)
    else:
        raise ApiError(415, "UNSUPPORTED_MEDIA_TYPE", "请用 multipart/form-data（上传 file 或填 url）或 application/json（填 url）")

    url = params.get("video_url") or params.get("url")
    if not url:
        raise ApiError(422, "INVALID_PARAMS", "缺少视频：请上传 file 或提供 video_url")
    await _download(str(url), dest, st, deadline)
    return params, dest


async def _download(url: str, dest: str, st: State, deadline: float):
    s = st.settings
    if not re.match(r"^https?://", url, re.I):
        raise ApiError(422, "INVALID_PARAMS", "url 只支持 http:// 或 https://")
    remaining = deadline - time.monotonic()
    timeout = httpx.Timeout(connect=s.download_connect_timeout, read=60, write=60, pool=10)
    size = 0
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=timeout, trust_env=s.download_use_proxy) as client:
            async with client.stream("GET", url) as r:
                if r.status_code >= 400:
                    raise ApiError(502, "DOWNLOAD_FAILED", f"下载视频失败：HTTP {r.status_code}")
                cl = r.headers.get("content-length")
                if cl and cl.isdigit() and int(cl) > s.max_upload_bytes:
                    raise ApiError(413, "FILE_TOO_LARGE", f"视频超过上限 {s.max_upload_mb} MB")
                with open(dest, "wb") as f:
                    async for chunk in r.aiter_bytes(1024 * 1024):
                        size += len(chunk)
                        if size > s.max_upload_bytes:
                            raise ApiError(413, "FILE_TOO_LARGE", f"视频超过上限 {s.max_upload_mb} MB")
                        if time.monotonic() > deadline:
                            raise ApiError(504, "TIMEOUT", f"下载视频超时（已下载 {size // 1024} KB）")
                        f.write(chunk)
    except ApiError:
        raise
    except httpx.TimeoutException:
        raise ApiError(504, "DOWNLOAD_TIMEOUT", "下载视频超时")
    except Exception as e:  # noqa: BLE001  httpx.HTTPError、代理配置错误等
        raise ApiError(502, "DOWNLOAD_FAILED", f"下载视频失败：{type(e).__name__}: {e}")
    if size == 0:
        raise ApiError(400, "INVALID_VIDEO", "下载到的文件为空")
    log.info("下载完成 %s（%.1f MB，用时 %.1fs）", url[:200], size / 1e6, remaining - (deadline - time.monotonic()))


# ---------------------------------------------------------------- 任务执行


async def _run_job(st: State, deadline: float, fn):
    """排队等待处理名额，然后在线程池里执行 fn(cancel_event)。"""
    s = st.settings
    if st.sem.locked() and st.waiting >= s.max_queue:
        raise ApiError(503, "QUEUE_FULL", f"排队已满（处理中 {st.running}，排队 {st.waiting}），请稍后重试")
    st.waiting += 1
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ApiError(504, "TIMEOUT", "处理超时（排队期间）")
        try:
            await asyncio.wait_for(st.sem.acquire(), timeout=remaining)
        except asyncio.TimeoutError:
            raise ApiError(504, "TIMEOUT", "处理超时（排队期间）")
    finally:
        st.waiting -= 1
    st.running += 1
    cancel = threading.Event()
    loop = asyncio.get_running_loop()
    fut = loop.run_in_executor(st.executor, fn, cancel)
    try:
        # 核心按截止时间自行中止（终止 ffmpeg、停止推理）；这里再留 10 秒兜底
        return await asyncio.wait_for(asyncio.shield(fut), timeout=max(1.0, deadline - time.monotonic() + 10))
    except asyncio.TimeoutError:
        cancel.set()
        raise ApiError(504, "TIMEOUT", "处理超时")
    except asyncio.CancelledError:  # 客户端断开
        cancel.set()
        raise
    except DetectTimeout as e:
        raise ApiError(504, "TIMEOUT", f"处理超时：{e}")
    except DetectCancelled as e:
        raise ApiError(499, "CANCELLED", str(e))
    except VideoDecodeError as e:
        raise ApiError(400, "INVALID_VIDEO", _hide_paths(str(e), st))
    except BackendUnavailable as e:
        raise ApiError(503, "BACKEND_UNAVAILABLE", str(e))
    except ValueError as e:
        raise ApiError(422, "INVALID_PARAMS", str(e))
    finally:
        if not fut.done():
            # 兜底超时后线程仍在跑：等它结束再释放名额，避免超出并发上限
            fut.add_done_callback(lambda _f: loop.call_soon_threadsafe(_release, st))
        else:
            _release(st)


def _hide_paths(msg: str, st: State) -> str:
    """错误信息里不暴露服务器内部路径。"""
    msg = re.sub(re.escape(os.path.join(st.settings.work_dir, "uploads")) + r"/[0-9a-f]{32}", "<视频>", msg)
    return msg.replace(st.settings.work_dir, "<work>")


def _release(st: State):
    st.running -= 1
    st.sem.release()


def _begin(request: Request) -> Tuple[State, str, float]:
    st = get_state(request)
    rid = uuid.uuid4().hex
    request.state.rid = rid
    _auth(request, st)
    if st.detector is None:
        raise ApiError(503, "NOT_READY", "服务正在启动")
    if st.sem.locked() and st.waiting >= st.settings.max_queue:
        raise ApiError(503, "QUEUE_FULL", f"排队已满（处理中 {st.running}，排队 {st.waiting}），请稍后重试")
    return st, rid, time.monotonic()


def _detect_params(params: dict) -> dict:
    return dict(
        threshold=p_num(params, "threshold", None, float, 0.01, 0.99),
        many_threshold=p_num(params, "many_threshold", None, float, 0.01, 0.99),
        min_gradual_frames=p_num(params, "min_gradual_frames", None, int, 1, 1000),
        include_scores=p_bool(params, "include_scores", False),
    )


def _timeout(params: dict, st: State) -> float:
    return p_num(params, "timeout_s", st.settings.timeout, float, 1, 24 * 3600)


def _result_url(st: State, rid: str, name: str) -> str:
    path = f"/v1/results/{rid}/{name}"
    return st.settings.public_base_url + path


def _cleanup_upload(path: Optional[str]):
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


# ---------------------------------------------------------------- 接口


@app.get("/healthz")
async def healthz(request: Request):
    st = get_state(request)
    d = st.detector
    body = {
        "status": "ok" if d else "loading",
        "version": transnet_shots.__version__,
        "model": transnet_shots.MODEL_VERSION,
        "uptime_s": int(time.time() - st.started_at),
        "queue": {"running": st.running, "waiting": st.waiting,
                  "max_concurrency": st.settings.max_concurrency, "max_queue": st.settings.max_queue},
        "processed": st.processed,
        "failed": st.failed,
        "auth": bool(st.settings.api_keys),
        "storage": {"default": st.settings.storage, "tos": st.tos.describe() if st.tos else None},
        "ffmpeg": ffmpeg_version(),
    }
    if d:
        sel = d.selection
        body.update({
            "backend": sel["backend"],
            "device": {"inference": sel["inference_device"], "decode": sel["decoder"]},
            "threads": sel["threads"],
            "available_cpus": sel["available_cpus"],
            "selection": sel,
        })
    return body


async def _with_input(request: Request, handler):
    st, rid, t0 = _begin(request)
    path = None
    try:
        # 先用默认超时读取输入，读到参数后再按 timeout_s 重新计算截止时间
        deadline = t0 + st.settings.timeout
        params, path = await _read_input(request, st, deadline, rid)
        download_ms = round((time.monotonic() - t0) * 1000, 1)  # 上传接收或 URL 下载
        deadline = t0 + _timeout(params, st)
        out = await handler(st, rid, t0, deadline, params, path, download_ms)
        st.processed += 1
        return out
    except Exception:
        st.failed += 1
        raise
    finally:
        _cleanup_upload(path)


@app.post("/v1/shots")
async def shots(request: Request):
    async def handler(st, rid, t0, deadline, params, path, download_ms):
        kw = _detect_params(params)
        res = await _run_job(st, deadline, lambda cancel: st.detector.detect(
            path, timeout=deadline - time.monotonic(), cancel=cancel, **kw))
        out = res.to_dict()
        out["elapsed_ms"] = int(round((time.monotonic() - t0) * 1000))
        t = out.pop("timing")
        out["timing_ms"] = {
            "download": download_ms,
            "queue": _queue_ms(out["elapsed_ms"], download_ms, res.elapsed_ms),
            "detect": res.elapsed_ms,
            "decode": t["decode_ms"],
            "inference": t["inference_ms"],
        }
        out["request_id"] = rid
        log.info("shots rid=%s 帧=%d 镜头=%d 转场=%d 时长=%dms 用时=%dms", rid, res.frame_count,
                 len(res.shots), len(res.transitions), res.duration_ms, out["elapsed_ms"])
        return out

    return await _with_input(request, handler)


def _queue_ms(elapsed_ms: float, download_ms: float, work_ms: float) -> float:
    return round(max(0.0, elapsed_ms - download_ms - work_ms), 1)


def _frame_options(params: dict) -> FrameOptions:
    short = p_num(params, "short_side", None, int, 16, 4320)
    mx = p_num(params, "max_side", None, int, 16, 7680)
    if short and mx:
        raise ApiError(422, "INVALID_PARAMS", "short_side 和 max_side 只能二选一")
    if not short and not mx:
        mx = 854
    return FrameOptions(
        fps=p_num(params, "fps", 3.0, float, 0.1, 30),
        max_side=mx,
        short_side=short,
        jpeg_quality=p_num(params, "jpeg_quality", 85, int, 10, 100),
        dedupe=p_bool(params, "dedupe", True),
        dedupe_threshold=p_num(params, "dedupe_threshold", 2.0, float, 0, 255),
        skip_transitions=p_bool(params, "skip_transitions", True),
        head_offset_ms=p_num(params, "head_offset_ms", 50.0, float, 0, 10000),
        tail_offset_ms=p_num(params, "tail_offset_ms", 100.0, float, 0, 10000),
        min_gap_ms=p_num(params, "min_gap_ms", 150.0, float, 0, 10000),
    )


@app.post("/v1/shots-with-frames")
async def shots_with_frames(request: Request):
    async def handler(st, rid, t0, deadline, params, path, download_ms):
        kw = _detect_params(params)
        fo = _frame_options(params)
        storage = p_choice(params, "storage", st.settings.storage, ("local", "tos"))
        if storage == "tos" and st.tos is None:
            raise ApiError(422, "INVALID_PARAMS", "服务未配置 TOS（TRANSNET_TOS_*），不能使用 storage=tos")
        sess = st.tos.session(rid) if storage == "tos" else None
        try:
            res, frames = await _run_job(st, deadline, lambda cancel: st.detector.detect_with_frames(
                path, fo, timeout=deadline - time.monotonic(), cancel=cancel,
                on_frame=sess.put_frame if sess else None, **kw))
        except BaseException:
            if sess:
                sess.cancel()
            raise
        out = res.to_dict()
        t = out.pop("timing")
        manifest = [f.manifest() for f in frames]
        tz = time.monotonic()
        if sess:
            # 帧在抽帧过程中已逐张上传；这里等待完成，再上传 manifest.json 与 result.json
            for m in manifest:
                m["key"] = sess.key("frames/" + m["file"])
                url = st.tos.presign(m["key"])
                if url:
                    m["url"] = url
            try:
                await asyncio.to_thread(sess.wait, deadline)
            except UploadTimeout as e:
                raise ApiError(504, "TIMEOUT", str(e))
            except UploadError as e:
                raise ApiError(502, "UPLOAD_FAILED", str(e))
            out["storage"] = {
                "type": "tos", "bucket": st.settings.tos_bucket, "region": st.settings.tos_region,
                "prefix": sess.prefix, "manifest_key": sess.key("manifest.json"), "result_key": sess.key("result.json"),
                "internal_endpoint": st.settings.tos_presign_endpoint or st.settings.tos_endpoint,
                "url_expires_at": int(time.time() + st.settings.tos_presign_expires) if st.settings.tos_presign_expires > 0 else None,
            }
        else:
            rdir = os.path.join(st.settings.work_dir, "results", rid)
            os.makedirs(rdir, exist_ok=True)
            await asyncio.to_thread(write_zip, os.path.join(rdir, "frames.zip"), frames)
            out["storage"] = {"type": "local"}
            out["archive_url"] = _result_url(st, rid, "frames.zip")
            out["expires_at"] = int(time.time() + st.settings.result_ttl)
        store_ms = round((time.monotonic() - tz) * 1000, 1)
        out["elapsed_ms"] = int(round((time.monotonic() - t0) * 1000))
        out["timing_ms"] = {
            "download": download_ms,
            "queue": _queue_ms(out["elapsed_ms"], download_ms, res.elapsed_ms + store_ms),
            "detect": t["detect_ms"],          # 第一遍解码 + 推理
            "extract": t["extract_ms"],        # 第二遍顺序解码 + 缩放
            "encode": t["encode_ms"],          # 第二遍结束后等待 JPEG 编码完成（编码与抽帧并行）
            "encode_cpu": t["encode_cpu_ms"],  # JPEG 编码累计 CPU 时间
            ("upload" if sess else "archive"): store_ms,  # 等待 TOS 上传完成 / 打包压缩包
        }
        out["frames"] = manifest
        out["frame_options"] = {k: getattr(fo, k) for k in (
            "fps", "max_side", "short_side", "jpeg_quality", "dedupe", "dedupe_threshold", "skip_transitions",
            "head_offset_ms", "tail_offset_ms", "min_gap_ms")}
        out["request_id"] = rid
        if sess:
            sess.put_json("manifest.json", manifest)
            sess.put_json("result.json", out)
            try:
                await asyncio.to_thread(sess.wait, deadline)
            except (UploadTimeout, UploadError) as e:
                raise ApiError(502, "UPLOAD_FAILED", str(e))
        log.info("frames rid=%s 存储=%s 帧=%d 镜头=%d 抽帧=%d（去重 %d） 用时=%dms %s", rid, storage, res.frame_count,
                 len(res.shots), len(frames), t.get("frames_deduped", 0), out["elapsed_ms"], out["timing_ms"])
        return out

    return await _with_input(request, handler)


@app.post("/v1/split")
async def split(request: Request):
    from transnet_shots.split import ENCODERS, split_video

    async def handler(st, rid, t0, deadline, params, path, download_ms):
        encoder = p_choice(params, "encoder", "auto", ENCODERS)
        crf = p_num(params, "crf", 20, int, 0, 51)
        audio = p_bool(params, "audio", True)
        delivery = p_choice(params, "delivery", "url", ("url", "zip"))
        shots_in = params.get("shots")
        if isinstance(shots_in, str) and shots_in.strip():
            try:
                shots_in = json.loads(shots_in)
            except json.JSONDecodeError:
                raise ApiError(422, "INVALID_PARAMS", "shots 必须是 JSON 数组")
        if shots_in is not None and shots_in != "":
            if not isinstance(shots_in, list) or not all(
                isinstance(x, dict) and "start_ms" in x and "end_ms" in x for x in shots_in
            ):
                raise ApiError(422, "INVALID_PARAMS", "shots 必须是包含 start_ms/end_ms 的对象数组（可直接传 /v1/shots 的 shots）")
            for i, x in enumerate(shots_in):
                x.setdefault("index", i)
        kw = _detect_params(params)
        rdir = os.path.join(st.settings.work_dir, "results", rid)
        seg_dir = os.path.join(rdir, "segments")
        threads = st.detector.threads

        def job(cancel):
            det = None
            sh = shots_in
            if not sh:
                det = st.detector.detect(path, timeout=deadline - time.monotonic(), cancel=cancel, **kw)
                sh = det.shots
            ts = time.monotonic()
            files = split_video(path, sh, seg_dir, encoder=encoder, crf=crf, audio=audio, threads=threads,
                                deadline=deadline, cancel=cancel)
            return det, sh, files, round((time.monotonic() - ts) * 1000, 1)

        det, sh, files, split_ms = await _run_job(st, deadline, job)
        out = det.to_dict() if det else {"shots": sh}
        out.pop("timing", None)
        out["timing_ms"] = {"download": download_ms, "detect": det.elapsed_ms if det else 0, "split": split_ms}
        out["segments"] = [dict(f, file=f"segments/{f['file']}") for f in files]
        out["request_id"] = rid
        zpath = os.path.join(rdir, "segments.zip")

        def _zip():
            import zipfile
            with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:
                z.writestr("result.json", json.dumps(out, ensure_ascii=False, indent=2))
                for f in files:
                    z.write(os.path.join(seg_dir, f["file"]), f"segments/{f['file']}")
            shutil.rmtree(seg_dir, ignore_errors=True)

        await asyncio.to_thread(_zip)
        out["elapsed_ms"] = int(round((time.monotonic() - t0) * 1000))
        log.info("split rid=%s 片段=%d 编码器=%s 用时=%dms", rid, len(files), files[0]["encoder"] if files else "-",
                 out["elapsed_ms"])
        if delivery == "zip":
            return FileResponse(zpath, media_type="application/zip", filename=f"segments_{rid}.zip",
                                headers={"X-Request-Id": rid})
        out["segments_zip_url"] = _result_url(st, rid, "segments.zip")
        out["expires_at"] = int(time.time() + st.settings.result_ttl)
        return out

    return await _with_input(request, handler)


@app.get("/v1/results/{rid}/{name}")
async def result_file(request: Request, rid: str, name: str):
    st = get_state(request)
    _auth(request, st)
    if not re.fullmatch(r"[0-9a-f]{32}", rid) or name not in ("frames.zip", "segments.zip"):
        raise ApiError(404, "NOT_FOUND", "结果不存在")
    p = os.path.join(st.settings.work_dir, "results", rid, name)
    if not os.path.isfile(p):
        raise ApiError(404, "NOT_FOUND", "结果不存在或已过期")
    return FileResponse(p, media_type="application/zip", filename=f"{name[:-4]}_{rid}.zip")


def main():
    import uvicorn

    s = Settings()
    uvicorn.run("service.app:app", host=s.host, port=s.port, workers=1, log_level="info",
                timeout_keep_alive=30)


if __name__ == "__main__":
    main()
