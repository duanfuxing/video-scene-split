import functools
import http.server
import json
import os
import threading
import zipfile
import io

import pytest


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    work = tmp_path_factory.mktemp("work")
    os.environ.update({
        "TRANSNET_BACKEND": os.environ.get("TEST_BACKEND", "onnxruntime"),
        "TRANSNET_DEVICE": os.environ.get("TEST_DEVICE", "cpu"),
        "TRANSNET_API_KEYS": "k1,k2",
        "TRANSNET_WORK_DIR": str(work),
        "TRANSNET_LOG_DIR": str(work / "logs"),
        "TRANSNET_MAX_QUEUE": "0",
        "TRANSNET_DOWNLOAD_USE_PROXY": "0",
    })
    from fastapi.testclient import TestClient

    from service.app import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def http_server(cut_video):
    d = os.path.dirname(cut_video)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=d)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


H = {"X-API-Key": "k1"}


def test_healthz_public(client):
    d = client.get("/healthz").json()
    assert d["status"] == "ok" and d["device"]["inference"] in ("cpu", "cuda") and d["auth"] is True


def test_auth_required(client, cut_video):
    with open(cut_video, "rb") as f:
        r = client.post("/v1/shots", files={"file": f})
    assert r.status_code == 401 and r.json()["error"]["code"] == "UNAUTHORIZED"


def test_shots_upload(client, cut_video):
    with open(cut_video, "rb") as f:
        r = client.post("/v1/shots", files={"file": f}, data={"threshold": "0.5"}, headers={"Authorization": "Bearer k2"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert [t["start_ms"] for t in d["transitions"]] == [2000, 4000]
    assert {"duration_ms", "frame_count", "fps_mode", "device", "shots", "transitions", "elapsed_ms", "timing_ms"} <= set(d)


def test_shots_url(client, http_server):
    r = client.post("/v1/shots", json={"url": f"{http_server}/cuts.mp4"}, headers=H)
    assert r.status_code == 200, r.text
    assert len(r.json()["shots"]) == 3


def test_url_errors(client, http_server):
    r = client.post("/v1/shots", json={"url": f"{http_server}/missing.mp4"}, headers=H)
    assert r.status_code == 502 and r.json()["error"]["code"] == "DOWNLOAD_FAILED"
    r = client.post("/v1/shots", json={"url": "ftp://x/y.mp4"}, headers=H)
    assert r.status_code == 422


def test_param_errors(client, cut_video):
    r = client.post("/v1/shots", data={"threshold": "0.5"}, headers=H)
    assert r.status_code == 422 and "缺少视频" in r.json()["error"]["message"]
    with open(cut_video, "rb") as f:
        r = client.post("/v1/shots", files={"file": f}, data={"threshold": "2"}, headers=H)
    assert r.status_code == 422 and "threshold" in r.json()["error"]["message"]
    r = client.post("/v1/shots", content=b"x", headers={**H, "Content-Type": "text/plain"})
    assert r.status_code == 415


def test_invalid_video_hides_path(client):
    r = client.post("/v1/shots", files={"file": ("a.mp4", b"not a video")}, headers=H)
    assert r.status_code == 400 and r.json()["error"]["code"] == "INVALID_VIDEO"
    assert "/uploads/" not in r.json()["error"]["message"]


def test_timeout(client, cut_video):
    with open(cut_video, "rb") as f:
        r = client.post("/v1/shots", files={"file": f}, data={"timeout_s": "1"}, headers=H)
    # 小视频可能 1 秒内完成；只要不是 500 即可，超时时必须是 504
    assert r.status_code in (200, 504)
    if r.status_code == 504:
        assert r.json()["error"]["code"] == "TIMEOUT"


def test_queue_full(client, cut_video):
    st = client.app.state.svc
    st.sem._value = 0  # 模拟处理名额已满（MAX_QUEUE=0）
    try:
        with open(cut_video, "rb") as f:
            r = client.post("/v1/shots", files={"file": f}, headers=H)
        assert r.status_code == 503 and r.json()["error"]["code"] == "QUEUE_FULL"
    finally:
        st.sem._value = 1


def test_shots_with_frames_url_and_archive(client, http_server):
    r = client.post("/v1/shots-with-frames", json={"video_url": f"{http_server}/cuts.mp4", "fps": 2, "max_side": 160},
                    headers=H)
    assert r.status_code == 200, r.text
    d = r.json()
    assert set(d["timing_ms"]) >= {"download", "detect", "extract", "encode"}
    f0 = d["frames"][0]
    assert f0["index"] == 1 and f0["file"] == "00001.jpg" and f0["kind"] == "head"
    assert {"shot_index", "time_ms", "width", "height", "bytes"} <= set(f0)
    assert d["archive_url"].startswith("/v1/results/")
    z = client.get(d["archive_url"], headers=H)
    assert z.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(z.content))
    assert json.loads(zf.read("manifest.json")) == d["frames"]
    assert all(len(zf.read(f["file"])) == f["bytes"] for f in d["frames"])
    assert client.get(d["archive_url"]).status_code == 401


def test_split(client, cut_video):
    with open(cut_video, "rb") as f:
        r = client.post("/v1/split", files={"file": f}, data={"encoder": "libx264", "audio": "false"}, headers=H)
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["segments"]) == 3 and d["segments"][1]["start_ms"] == 2000
