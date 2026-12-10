import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from transnet_shots.decode import ffmpeg_binary  # noqa: E402


def _make(path, spec):
    """spec: [(lavfi 源, 秒)]，硬切拼接。"""
    ff = ffmpeg_binary()
    inputs, labels = [], []
    for i, (src, sec) in enumerate(spec):
        inputs += ["-f", "lavfi", "-i", f"{src}=size=320x180:rate=25:duration={sec}"]
        labels.append(f"[{i}:v]")
    fc = "".join(labels) + f"concat=n={len(spec)}:v=1[v]"
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", *inputs, "-filter_complex", fc, "-map", "[v]",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", path], check=True)


@pytest.fixture(scope="session")
def cut_video(tmp_path_factory):
    """三段内容不同的视频，硬切在 2.0s 和 4.0s。"""
    p = str(tmp_path_factory.mktemp("v") / "cuts.mp4")
    _make(p, [("testsrc2", 2), ("smptebars", 2), ("rgbtestsrc", 2)])
    return p


@pytest.fixture(scope="session")
def detector():
    from transnet_shots import ShotDetector

    return ShotDetector(backend=os.environ.get("TEST_BACKEND", "onnxruntime"), device=os.environ.get("TEST_DEVICE", "cpu"))
