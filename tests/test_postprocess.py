import numpy as np

from transnet_shots.postprocess import PostprocessOptions, build_result, fps_mode


def _pts(n, step=40.0):
    return np.arange(n) * step


def test_cut_boundary_and_contiguous_shots():
    n = 100
    single = np.zeros(n, np.float32)
    many = np.zeros(n, np.float32)
    single[49] = 0.9  # 旧镜头最后一帧
    many[49] = 0.9
    shots, trans = build_result(single, many, _pts(n), n * 40.0, PostprocessOptions())
    assert [(s["start_frame"], s["end_frame"]) for s in shots] == [(0, 49), (50, 99)]
    assert shots[0]["end_ms"] == shots[1]["start_ms"] == 2000
    assert shots[-1]["end_ms"] == 4000
    assert trans == [{"index": 0, "kind": "cut", "start_ms": 2000, "end_ms": 2000, "start_frame": 50,
                      "end_frame": 50, "score": 0.9}]


def test_gradual_range():
    n = 100
    single = np.zeros(n, np.float32)
    many = np.zeros(n, np.float32)
    many[40:52] = 0.8  # A 最后纯净帧 40，混合帧 41..51
    single[45:47] = [0.7, 0.6]
    shots, trans = build_result(single, many, _pts(n), n * 40.0, PostprocessOptions())
    assert trans[0]["kind"] == "gradual"
    assert (trans[0]["start_frame"], trans[0]["end_frame"]) == (41, 51)
    assert (trans[0]["start_ms"], trans[0]["end_ms"]) == (1640, 2080)
    assert shots[1]["start_frame"] == 46  # 峰值 45 的下一帧


def test_no_transition_single_shot():
    n = 10
    shots, trans = build_result(np.zeros(n), np.zeros(n), _pts(n), 400.0, PostprocessOptions())
    assert len(shots) == 1 and trans == []
    assert (shots[0]["start_ms"], shots[0]["end_ms"]) == (0, 400)


def test_threshold_configurable():
    n = 60
    single = np.zeros(n, np.float32)
    single[20] = 0.4
    assert len(build_result(single, single, _pts(n), 2400.0, PostprocessOptions(threshold=0.5))[1]) == 0
    assert len(build_result(single, single, _pts(n), 2400.0, PostprocessOptions(threshold=0.3))[1]) == 1


def test_vfr_uses_pts():
    pts = np.array([0, 33.3, 66.7, 116.7, 166.7, 183.3, 200.0])
    single = np.zeros(7); single[2] = 0.9
    shots, _ = build_result(single, single, pts, 233.3, PostprocessOptions())
    assert shots[1]["start_ms"] == 117  # 实际 pts，而不是 3 / fps
    assert fps_mode(pts) == "vfr"
    assert fps_mode(_pts(50)) == "cfr"
