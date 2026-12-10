#!/usr/bin/env python3
"""验证两种部署配置（如 GPU 实例 与 CPU 机器）的输出是否完全一致。

对每个视频，用两个配置分别执行 detect_with_frames（与 /v1/shots-with-frames 相同），比较：
duration_ms / frame_count / fps_mode / width / height / shots / transitions / 帧清单 / 每张 JPEG 的字节（MD5）。
timing、elapsed_ms、device、backend 本来就不同，不参与比较。

用法：python tools/compare_outputs.py data/1.mp4 ... --a onnxruntime:cuda:auto --b onnxruntime:cpu:cpu --b-threads 8
"""

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transnet_shots import FrameOptions, ShotDetector  # noqa: E402

KEYS = ["duration_ms", "frame_count", "fps_mode", "width", "height", "shots", "transitions"]


def run(det, path):
    r, frames = det.detect_with_frames(path, FrameOptions())
    d = r.to_dict()
    out = {k: d[k] for k in KEYS}
    out["frames"] = [f.manifest() for f in frames]
    out["jpeg_md5"] = [hashlib.md5(f.data).hexdigest() for f in frames]
    return out


def make(spec, threads):
    b, d, dec = spec.split(":")
    return ShotDetector(backend=b, device=d, decoder=dec, threads=threads or None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--a", default="onnxruntime:cuda:auto")
    ap.add_argument("--b", default="onnxruntime:cpu:cpu")
    ap.add_argument("--a-threads", type=int, default=0)
    ap.add_argument("--b-threads", type=int, default=0)
    ap.add_argument("--json")
    a = ap.parse_args()
    da, db = make(a.a, a.a_threads), make(a.b, a.b_threads)
    la = f"{da.selection['backend']}:{da.selection['inference_device']}:{da.selection['decoder']}"
    lb = f"{db.selection['backend']}:{db.selection['inference_device']}:{db.selection['decoder']} 线程{db.threads}"
    print(f"A = {la}\nB = {lb}")
    report = []
    for v in a.videos:
        ra, rb = run(da, v), run(db, v)
        diff = [k for k in KEYS + ["frames", "jpeg_md5"] if ra[k] != rb[k]]
        row = {"video": v, "identical": not diff, "differences": diff, "shots": len(ra["shots"]),
               "transitions": len(ra["transitions"]), "frames": len(ra["frames"])}
        if "transitions" in diff:
            row["transitions_a"] = ra["transitions"]
            row["transitions_b"] = rb["transitions"]
        report.append(row)
        print(json.dumps({k: v for k, v in row.items() if not k.startswith("transitions_")}, ensure_ascii=False))
    ok = all(r["identical"] for r in report)
    print("汇总：两种配置输出" + ("完全一致" if ok else "存在差异"))
    if a.json:
        json.dump({"a": la, "b": lb, "identical": ok, "videos": report}, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
