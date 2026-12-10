import zipfile

from transnet_shots import FrameOptions, write_zip
from transnet_shots.errors import DetectTimeout, VideoDecodeError

import pytest


def test_detect_cuts(detector, cut_video):
    r = detector.detect(cut_video)
    assert r.frame_count == 150 and r.fps_mode == "cfr" and r.duration_ms == 6000
    cuts = [t["start_ms"] for t in r.transitions if t["kind"] == "cut"]
    assert cuts == [2000, 4000]
    assert [s["start_frame"] for s in r.shots] == [0, 50, 100]
    assert r.shots[-1]["end_frame"] == 149


def test_detect_with_frames(detector, cut_video, tmp_path):
    r, frames = detector.detect_with_frames(cut_video, FrameOptions(fps=2, max_side=160, dedupe=False))
    assert {f.shot_index for f in frames} == {0, 1, 2}
    assert all(f.width == 160 and f.height == 90 for f in frames)
    z = tmp_path / "f.zip"
    write_zip(str(z), frames)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        assert "manifest.json" in names and len(names) == len(frames) + 1
        assert names[1] == "00001.jpg"


def test_invalid_video(detector, tmp_path):
    p = tmp_path / "x.mp4"
    p.write_text("not a video")
    with pytest.raises(VideoDecodeError):
        detector.detect(str(p))


def test_timeout(detector, cut_video):
    with pytest.raises(DetectTimeout):
        detector.detect(cut_video, timeout=0.001)
