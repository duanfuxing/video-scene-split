#!/usr/bin/env python3
"""新推理（ONNX Runtime / PyTorch，CPU / CUDA）与原 TF 版逐帧结果对比。

对每个视频：用同一次 ffmpeg 解码得到的 48×27 帧，分别跑
- TF SavedModel（原 server/core/scene_detection.py 的 predict_frames 逻辑：逐窗口、批大小 1）；
- 新检测器的流式窗口推理（各个可用的 后端:设备）。
输出两个头（single / many）的最大绝对误差，以及按原阈值 0.5 得到的切点是否完全一致。

需要 tensorflow（只用于对比）：pip install tensorflow-cpu
用法：python tools/compare_tf.py data/1.mp4 data/2.mp4 ... [--json out.json]
"""

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transnet_shots.backends import create_backend  # noqa: E402
from transnet_shots.decode import decode_video, ffmpeg_version  # noqa: E402
from transnet_shots.detector import StreamingPredictor  # noqa: E402
from transnet_shots.resources import available_cpus  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def tf_predict(model, frames):
    """原版 TransNetV2.predict_frames（逐窗口送入 TF 模型）。"""
    import tensorflow as tf

    n = len(frames)
    pad_end = 25 + 50 - (n % 50 if n % 50 != 0 else 50)
    padded = np.concatenate([frames[:1]] * 25 + [frames] + [frames[-1:]] * pad_end, 0)
    singles, manys = [], []
    ptr = 0
    while ptr + 100 <= len(padded):
        inp = tf.cast(padded[ptr: ptr + 100][np.newaxis], tf.float32)
        logits, extra = model(inp)
        singles.append(tf.sigmoid(logits).numpy()[0, 25:75, 0])
        manys.append(tf.sigmoid(extra["many_hot"]).numpy()[0, 25:75, 0])
        ptr += 50
    return np.concatenate(singles)[:n], np.concatenate(manys)[:n]


def cut_frames(single, thr=0.5):
    """原版 predictions_to_scenes 的切点：超过阈值的连续段的起点。"""
    b = (single > thr).astype(np.int8)
    return np.flatnonzero(np.diff(np.concatenate([[0], b])) == 1).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--tf", default=os.path.join(ROOT, "models", "tf-saved-model"))
    ap.add_argument("--candidates", default="onnxruntime:cpu,onnxruntime:cuda,torch:cpu,torch:cuda")
    ap.add_argument("--json")
    a = ap.parse_args()

    import tensorflow as tf

    try:
        tf.config.set_visible_devices([], "GPU")  # TF 只用 CPU 做参考
    except Exception:
        pass
    # 容器里库默认按宿主机核数开线程（AutoDL 上看到 128 核、配额 16 核），会严重超开，这里按配额设置
    ncpu = available_cpus()
    tf.config.threading.set_intra_op_parallelism_threads(ncpu)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    model = tf.saved_model.load(a.tf)
    backends = {}
    for c in a.candidates.split(","):
        name, dev = c.split(":")
        try:
            backends[c] = create_backend(name, dev, threads=ncpu)
        except Exception as e:  # noqa: BLE001
            print(f"跳过 {c}：{e}")
    print("ffmpeg:", ffmpeg_version())
    report = []
    for v in a.videos:
        dec = decode_video(v)
        t = time.time()
        ref_s, ref_m = tf_predict(model, dec.frames)
        tf_s = time.time() - t
        ref_cuts = cut_frames(ref_s)
        row = {"video": v, "frames": dec.frame_count, "tf_seconds": round(tf_s, 1), "tf_cuts": len(ref_cuts), "backends": {}}
        for c, b in backends.items():
            pred = StreamingPredictor(b, 16 if c.endswith("cuda") else 4)
            # 模拟流式到达：每次 50 帧
            for i in range(0, dec.frame_count, 50):
                pred.add(dec.frames[i: i + 50])
                pred.run(False)
            pred.run(True)
            s, m = pred.single[: dec.frame_count], pred.many[: dec.frame_count]
            cuts = cut_frames(s)
            row["backends"][c] = {
                "max_abs_diff_single": float(np.abs(s - ref_s).max()),
                "max_abs_diff_many": float(np.abs(m - ref_m).max()),
                "cuts_identical": cuts == ref_cuts,
            }
        report.append(row)
        print(json.dumps(row, ensure_ascii=False))
    worst = max(max(r["max_abs_diff_single"], r["max_abs_diff_many"]) for x in report for r in x["backends"].values())
    same = all(r["cuts_identical"] for x in report for r in x["backends"].values())
    print(f"\n汇总：最大概率误差 {worst:.2e}，切点{'全部一致' if same else '存在差异'}")
    if a.json:
        json.dump({"ffmpeg": ffmpeg_version(), "worst": worst, "cuts_identical": same, "videos": report},
                  open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
