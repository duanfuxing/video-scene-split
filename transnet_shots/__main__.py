"""命令行：python -m transnet_shots video.mp4 [--threshold 0.5] [--split out_dir]"""

import argparse
import json
import logging
import sys

from . import ShotDetector, ShotDetectError


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m transnet_shots", description="TransNet V2 镜头切换检测")
    ap.add_argument("video")
    ap.add_argument("--threshold", type=float, default=None, help="切点阈值（默认 0.5）")
    ap.add_argument("--many-threshold", type=float, default=None, help="转场覆盖帧阈值（默认 0.5）")
    ap.add_argument("--min-gradual-frames", type=int, default=None, help="混合帧数达到该值判为渐变（默认 3）")
    ap.add_argument("--backend", default=None, help="auto / onnxruntime / torch")
    ap.add_argument("--device", default=None, help="auto / cpu / cuda")
    ap.add_argument("--decoder", default=None, help="auto / cpu / nvdec")
    ap.add_argument("--scores", action="store_true", help="输出逐帧概率")
    ap.add_argument("--split", metavar="DIR", help="同时按镜头切出视频文件到该目录")
    ap.add_argument("--encoder", default="auto", help="切文件编码器：auto / libx264 / h264_nvenc / copy")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")

    try:
        det = ShotDetector(backend=a.backend, device=a.device, decoder=a.decoder)
        res = det.detect(a.video, threshold=a.threshold, many_threshold=a.many_threshold,
                         min_gradual_frames=a.min_gradual_frames, include_scores=a.scores)
        out = res.to_dict()
        if a.split:
            from .split import split_video

            out["files"] = split_video(a.video, res.shots, a.split, encoder=a.encoder)
    except ShotDetectError as e:
        print(json.dumps({"error": {"code": e.code, "message": str(e)}}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
