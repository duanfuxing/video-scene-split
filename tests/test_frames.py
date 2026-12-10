"""按镜头抽帧规则（frames.plan_targets）与抽帧结果的测试。"""
import json
import subprocess

import cv2
import numpy as np
import pytest

from transnet_shots import FrameOptions, plan_targets
from transnet_shots.decode import ffmpeg_binary, ffprobe_binary


def _shot(i, sf, ef):
    return {"index": i, "start_frame": sf, "end_frame": ef}


def _plan(shots, transitions, n, step=40.0, **kw):
    pts = np.arange(n) * step
    return plan_targets(shots, transitions, pts, n * step, FrameOptions(**kw))


def test_rules_long_shot():
    # 25fps（40ms/帧），镜头 0~99 帧 = [0, 4000)
    t = _plan([_shot(0, 0, 99)], [], 100)
    kinds = [x.kind for x in t]
    assert kinds[0] == "head" and kinds[-1] == "tail" and set(kinds[1:-1]) == {"middle"}
    assert t[0].frame_index == 1  # 目标 50ms → 最近帧 40ms
    assert t[-1].frame_index == 97  # 目标 3900ms → 3880ms
    mids = [x.frame_index for x in t if x.kind == "middle"]
    # 中间帧目标 333.3*k < 3900：k=1..11（3666.7）；3900-3666.7=233 >= 150，不去掉
    assert len(mids) == 11 and mids[0] == 8  # 333.3ms → 320ms


def test_rules_drop_middle_close_to_tail():
    # 镜头 [0, 1120)：尾帧目标 1020，最后一张中间帧 1000，相距 20 < 150 → 去掉
    t = _plan([_shot(0, 0, 27)], [], 28)
    assert [x.kind for x in t] == ["head", "middle", "middle", "tail"]
    assert max(x.target_ms for x in t if x.kind == "middle") < 700


def test_rules_short_shots():
    # 短于 interval（333ms）：只取首尾；镜头 [0, 320) → head 50、tail 220，相距 170 >= 150
    t = _plan([_shot(0, 0, 7)], [], 8)
    assert [x.kind for x in t] == ["head", "tail"]
    # 镜头 [0, 280) → head 50、tail 180，相距 130 < 150 → 只取中点一帧
    t = _plan([_shot(0, 0, 6)], [], 7)
    assert len(t) == 1 and t[0].frame_index == 3  # 中点 140ms → 帧 3（120ms）与帧 4（160ms）等距取前者


def test_rules_stay_inside_shot_and_skip_gradual():
    shots = [_shot(0, 0, 49), _shot(1, 50, 99)]
    trans = [{"kind": "gradual", "start_frame": 45, "end_frame": 55}]
    t = _plan(shots, trans, 100)
    for x in t:
        assert not (45 <= x.frame_index <= 55)  # 渐变转场范围内没有帧
        sh = shots[x.shot_index]
        assert sh["start_frame"] <= x.frame_index <= sh["end_frame"]
    tail0 = [x for x in t if x.shot_index == 0 and x.kind == "tail"][0]
    head1 = [x for x in t if x.shot_index == 1 and x.kind == "head"][0]
    assert tail0.frame_index == 42  # 排除转场后镜头 0 = [0, 1800)，尾帧目标 1700 → 帧 42（1680）
    assert head1.frame_index == 57  # 镜头 1 从帧 56（2240ms）开始，首帧目标 2290 → 帧 57（2280）
    t2 = _plan(shots, trans, 100, skip_transitions=False)
    assert any(45 <= x.frame_index <= 55 for x in t2)


def test_head_tail_belong_to_own_shot(detector, cut_video):
    """三段内容完全不同的画面：每个镜头的首帧/尾帧必须与本镜头中间帧相近，而与相邻镜头不同。"""
    r, frames = detector.detect_with_frames(cut_video, FrameOptions(dedupe=False))
    assert [f.index for f in frames] == list(range(1, len(frames) + 1))
    assert [f.time_ms for f in frames] == sorted(f.time_ms for f in frames)

    def gray(f):
        img = cv2.imdecode(np.frombuffer(f.data, np.uint8), cv2.IMREAD_GRAYSCALE)
        return cv2.resize(img, (32, 18), interpolation=cv2.INTER_AREA).astype(np.float32)

    by_shot = {}
    for f in frames:
        by_shot.setdefault(f.shot_index, []).append(f)
    assert set(by_shot) == {0, 1, 2}
    ref = {i: gray([f for f in fs if f.kind == "middle"][len(fs) // 3]) for i, fs in by_shot.items()}
    for i, fs in by_shot.items():
        assert fs[0].kind == "head" and fs[-1].kind == "tail"
        for f in (fs[0], fs[-1]):
            own = np.abs(gray(f) - ref[i]).mean()
            for j in by_shot:
                if j != i:
                    assert own < np.abs(gray(f) - ref[j]).mean() / 3, (i, j, f)
        sh = r.shots[i]
        assert all(sh["start_ms"] <= f.time_ms < sh["end_ms"] for f in fs)


@pytest.fixture(scope="module")
def vfr_video(tmp_path_factory):
    """可变帧率：帧间隔在 30~66ms 之间变化，并在 2.2s 左右硬切。"""
    p = str(tmp_path_factory.mktemp("vfr") / "vfr.mp4")
    fc = ("[0:v][1:v]concat=n=2:v=1[c];"
          "[c]setpts='(N*40+mod(N\\,3)*13+if(gte(N\\,60)\\,N-60\\,0)*6)/1000/TB'[v]")
    subprocess.run([ffmpeg_binary(), "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=2.4",
                    "-f", "lavfi", "-i", "smptebars=size=320x180:rate=25:duration=2.4",
                    "-filter_complex", fc, "-map", "[v]", "-fps_mode", "passthrough", "-enc_time_base", "1:1000",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-video_track_timescale", "1000", p], check=True)
    return p


def test_vfr_time_matches_ffprobe(detector, vfr_video):
    out = subprocess.run([ffprobe_binary(), "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "frame=best_effort_timestamp_time", "-of", "json", vfr_video],
                         capture_output=True, text=True, check=True).stdout
    probe_ms = [float(x["best_effort_timestamp_time"]) * 1000 for x in json.loads(out)["frames"]]
    r, frames = detector.detect_with_frames(vfr_video, FrameOptions(dedupe=False))
    assert r.fps_mode == "vfr" and r.frame_count == len(probe_ms)
    for f in frames:
        assert f.time_ms == round(probe_ms[f.frame_index]), f
    for s in r.shots:
        assert s["start_ms"] == round(probe_ms[s["start_frame"]])
