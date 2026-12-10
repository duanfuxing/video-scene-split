"""自检：python -m transnet_shots.selfcheck

打印 ffmpeg 信息、加载模型并完成设备自动选择（输出测速结果），再对一段生成的测试视频做一次检测。
"""

import json
import logging
import os
import subprocess
import sys
import tempfile


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    from . import ShotDetector, __version__
    from .decode import ffmpeg_binary, ffmpeg_version, nvdec_available

    print(f"transnet_shots {__version__}")
    print(f"ffmpeg: {ffmpeg_binary()}  {ffmpeg_version()}  NVDEC: {nvdec_available()}")
    det = ShotDetector()
    print(json.dumps(det.selection, ensure_ascii=False, indent=2))
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "t.mp4")
        subprocess.run(
            [ffmpeg_binary(), "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=25:duration=3",
             "-f", "lavfi", "-i", "smptebars=size=640x360:rate=25:duration=3",
             "-filter_complex", "[0:v][1:v]concat=n=2:v=1[v]", "-map", "[v]",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", p],
            check=True,
        )
        r = det.detect(p)
        print(f"测试视频：{r.frame_count} 帧，{len(r.shots)} 个镜头，切点 {[t['start_ms'] for t in r.transitions]} ms，耗时 {r.elapsed_ms} ms")
        if not any(abs(t["start_ms"] - 3000) <= 40 for t in r.transitions):
            print("警告：没有在 3000ms 处检测到切点", file=sys.stderr)
            return 1
    print("自检通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
