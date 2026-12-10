"""结果存储为 TOS 时的接口测试。

默认用内存里的假存储（不需要凭证）；设置 TEST_TOS_AK / TEST_TOS_SK / TEST_TOS_BUCKET 后，
test_real_tos 会真实上传到 TOS（前缀 transnet-test/）并下载核对。
"""
import json
import os
import threading
import time
import urllib.request

import pytest

from test_api import H, client, http_server  # noqa: F401  复用接口测试的 fixture


class FakeSession:
    def __init__(self, store, rid):
        self.store, self.prefix = store, f"transnet/20261210/{rid}/"

    def put_frame(self, f):
        return self.put("frames/" + f.file, f.data, "image/jpeg")

    def put(self, name, data, ct):
        with self.store.lock:
            self.store.objects[self.prefix + name] = (data, ct)
        return self.prefix + name

    def put_json(self, name, obj):
        return self.put(name, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

    def wait(self, deadline=None):
        if self.store.fail:
            from service.storage import UploadError
            raise UploadError("上传 TOS 失败：模拟错误")

    def cancel(self):
        pass

    def key(self, name):
        return self.prefix + name


class FakeTos:
    def __init__(self):
        self.objects, self.lock, self.fail = {}, threading.Lock(), False

    def session(self, rid):
        return FakeSession(self, rid)

    def presign(self, key):
        return f"https://autodl-transnet.tos-cn-beijing.ivolces.com/{key}?X-Tos-Signature=fake"

    def describe(self):
        return {"type": "tos", "bucket": "fake"}


@pytest.fixture()
def fake_tos(client):  # noqa: F811
    st = client.app.state.svc
    old = st.tos
    st.tos = FakeTos()
    yield st.tos
    st.tos = old


def test_tos_storage(client, http_server, fake_tos):  # noqa: F811
    r = client.post("/v1/shots-with-frames", headers=H,
                    json={"video_url": f"{http_server}/cuts.mp4", "fps": 2, "max_side": 160, "storage": "tos"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["storage"]["type"] == "tos" and "archive_url" not in d and "upload" in d["timing_ms"]
    objs = fake_tos.objects
    for f in d["frames"]:
        assert f["key"].endswith("/frames/" + f["file"]) and f["url"].startswith("https://autodl-transnet.tos-cn-beijing.ivolces.com/")
        assert len(objs[f["key"]][0]) == f["bytes"] and objs[f["key"]][1] == "image/jpeg"
    assert json.loads(objs[d["storage"]["manifest_key"]][0]) == d["frames"]
    assert json.loads(objs[d["storage"]["result_key"]][0])["shots"] == d["shots"]
    assert len(objs) == len(d["frames"]) + 2


def test_tos_upload_failure(client, http_server, fake_tos):  # noqa: F811
    fake_tos.fail = True
    r = client.post("/v1/shots-with-frames", headers=H,
                    json={"video_url": f"{http_server}/cuts.mp4", "max_side": 160, "storage": "tos"})
    assert r.status_code == 502 and r.json()["error"]["code"] == "UPLOAD_FAILED"


def test_tos_not_configured(client, http_server):  # noqa: F811
    st = client.app.state.svc
    old, st.tos = st.tos, None
    try:
        r = client.post("/v1/shots-with-frames", headers=H,
                        json={"video_url": f"{http_server}/cuts.mp4", "storage": "tos"})
        assert r.status_code == 422 and "TOS" in r.json()["error"]["message"]
    finally:
        st.tos = old


def test_local_storage_default(client, http_server):  # noqa: F811
    r = client.post("/v1/shots-with-frames", headers=H, json={"video_url": f"{http_server}/cuts.mp4", "max_side": 160})
    assert r.status_code == 200 and r.json()["storage"] == {"type": "local"} and r.json()["archive_url"]


@pytest.mark.skipif(not os.environ.get("TEST_TOS_AK"), reason="未设置 TEST_TOS_AK，跳过真实 TOS 测试")
def test_real_tos(detector, cut_video):
    from service.config import Settings
    from service.storage import TosStorage
    from transnet_shots import FrameOptions

    os.environ.update({"TRANSNET_TOS_AK": os.environ["TEST_TOS_AK"], "TRANSNET_TOS_SK": os.environ["TEST_TOS_SK"],
                       "TRANSNET_TOS_BUCKET": os.environ.get("TEST_TOS_BUCKET", "autodl-transnet"),
                       "TRANSNET_TOS_PREFIX": "transnet-test/",
                       "TRANSNET_TOS_PRESIGN_ENDPOINT": os.environ.get("TEST_TOS_PRESIGN_ENDPOINT", "")})
    store = TosStorage(Settings())
    store.check()
    sess = store.session(f"pytest{int(time.time())}")
    _, frames = detector.detect_with_frames(cut_video, FrameOptions(max_side=160), on_frame=sess.put_frame)
    sess.wait(time.monotonic() + 60)
    try:
        f = frames[0]
        url = store.presign(sess.key("frames/" + f.file))
        assert urllib.request.urlopen(url, timeout=20).read() == f.data
    finally:
        for f in frames:
            store.client.delete_object(store.s.tos_bucket, sess.key("frames/" + f.file))
