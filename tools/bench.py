#!/usr/bin/env python3
"""速度测试：按"每分钟视频耗时"统计，解码、推理、抽帧分开计时。

对每个配置（后端:设备 + 解码方式 + 线程数）和每个视频：
- decode：只解码（ffmpeg → 48×27 小图 + pts）；
- inference：只推理（在已解码的帧上）；
- detect：完整检测（解码与推理流式重叠，即 /v1/shots 的实际耗时）；
- frames：检测 + 抽帧（即 /v1/shots-with-frames，不含打包压缩包）：第一遍检测 + 第二遍顺序解码抽帧 + JPEG 编码。

用法：
  python tools/bench.py data/test/long.mp4 data/test/long1080.mp4 \
      --configs auto onnxruntime:cuda:cpu onnxruntime:cuda:nvdec onnxruntime:cpu:cpu --threads 8 --json out.json
配置格式：后端:设备:解码，或 auto（与服务启动时相同的自动选择）。
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transnet_shots import FrameOptions, ShotDetector  # noqa: E402
from transnet_shots.decode import decode_video, ffmpeg_version  # noqa: E402
from transnet_shots.resources import available_cpus  # noqa: E402


def per_min(ms, duration_ms):
    return round(ms / (duration_ms / 60000.0) / 1000.0, 2)  # 秒 / 每分钟视频


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--configs", nargs="+", default=["auto"])
    ap.add_argument("--threads", type=int, default=0, help="0 = 默认（可用核数的一半）")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--json")
    a = ap.parse_args()

    out = {"ffmpeg": ffmpeg_version(), "available_cpus": available_cpus(), "runs": []}
    for cfg in a.configs:
        if cfg == "auto":
            det = ShotDetector(threads=a.threads or None)
        else:
            b, d, dec = cfg.split(":")
            det = ShotDetector(backend=b, device=d, decoder=dec, threads=a.threads or None)
        sel = det.selection
        label = f"{sel['backend']}:{sel['inference_device']}:{sel['decoder']} 线程{sel['threads']}" + (" (auto)" if cfg == "auto" else "")
        print(f"\n### {label}")
        if cfg == "auto":
            print("   自动选择：", sel["reason"], "；", sel["decode_reason"])
            print("   推理测速：", json.dumps(sel["inference_benchmark"], ensure_ascii=False))
            print("   解码测速：", json.dumps(sel["decode_benchmark"], ensure_ascii=False))
        for v in a.videos:
            det.detect(v)  # 预热（文件缓存、CUDA 初始化）
            best = {}
            for _ in range(a.repeat):
                dv = decode_video(v, decoder=det.decoder, threads=det.threads)
                t = time.perf_counter()
                det.predict(dv.frames)
                inf_ms = (time.perf_counter() - t) * 1000
                r = det.detect(v)
                r2, frames = det.detect_with_frames(v, FrameOptions())
                cur = {"decode_ms": dv.decode_ms, "inference_ms": inf_ms, "detect_ms": r.elapsed_ms,
                       "frames_ms": r2.elapsed_ms, "extract_ms": r2.timing["extract_ms"],
                       "encode_ms": r2.timing["encode_ms"], "encode_cpu_ms": r2.timing["encode_cpu_ms"],
                       "frames": len(frames)}
                for k, x in cur.items():
                    if k not in best or (isinstance(x, (int, float)) and x < best[k]):
                        best[k] = x
            dur = r.duration_ms
            row = {
                "config": label, "video": v, "duration_s": round(dur / 1000, 1), "frame_count": r.frame_count,
                "resolution": f"{r.width}x{r.height}",
                "per_minute_s": {
                    "decode": per_min(best["decode_ms"], dur),
                    "inference": per_min(best["inference_ms"], dur),
                    "detect": per_min(best["detect_ms"], dur),
                    "detect_with_frames": per_min(best["frames_ms"], dur),
                    "extract": per_min(best["extract_ms"], dur),
                    "encode_wait": per_min(best["encode_ms"], dur),
                    "encode_cpu": per_min(best["encode_cpu_ms"], dur),
                },
                "frames_extracted": best["frames"],
                "shots": len(r.shots),
            }
            out["runs"].append(row)
            pm = row["per_minute_s"]
            print(f"   {os.path.basename(v)} {row['resolution']} {row['duration_s']}s：每分钟视频 解码 {pm['decode']}s | "
                  f"推理 {pm['inference']}s | 检测 {pm['detect']}s | 检测+抽帧 {pm['detect_with_frames']}s "
                  f"（第二遍抽帧 {pm['extract']}s，等待编码 {pm['encode_wait']}s，JPEG CPU {pm['encode_cpu']}s，"
                  f"{row['frames_extracted']} 帧）")
        del det
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
