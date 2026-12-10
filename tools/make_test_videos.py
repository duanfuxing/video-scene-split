#!/usr/bin/env python3
"""生成测试视频（真实值已知），输出到 data/test/，每个视频附带 <name>.truth.json。

- gradual.mp4：真实画面片段之间用硬切、叠化、黑场过渡、划像拼接（xfade），转场范围已知；
- vfr.mp4：在 gradual.mp4 基础上逐帧重新分配时间戳（帧率在 30/24/60/15 之间切换 + 抖动 + 丢帧），
  切点的真实时间 = 新时间戳；
- long.mp4：data/1~3.mp4 拼接（约 4 分钟，720p）；long1080.mp4：放大到 1080p，用于解码测速。

片段来源：用检测器在 data/2.mp4、data/3.mp4 中找出长镜头，从镜头中间截取，保证每段是单一镜头。
用法：python tools/make_test_videos.py [--out data/test]
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transnet_shots import ShotDetector  # noqa: E402
from transnet_shots.decode import ffmpeg_binary  # noqa: E402

FPS = 30
W, H = 720, 1280


def run(cmd):
    subprocess.run(cmd, check=True)


def pick_pieces(det, n_needed, piece_s=2.4):
    pieces = []
    for src in ["data/2.mp4", "data/3.mp4", "data/1.mp4"]:
        r = det.detect(src)
        for sh in r.shots:
            dur = (sh["end_ms"] - sh["start_ms"]) / 1000
            if dur >= piece_s + 1.0:
                mid = (sh["start_ms"] + sh["end_ms"]) / 2000
                pieces.append((src, round(mid - piece_s / 2, 3)))
            if len(pieces) >= n_needed:
                return pieces
    raise SystemExit(f"找不到足够的长镜头（需要 {n_needed}，找到 {len(pieces)}）")


# 拼接方案：(转场类型, xfade 名称, 时长秒)
PLAN = [
    ("cut", None, 0),
    ("gradual", "dissolve", 0.5),
    ("cut", None, 0),
    ("gradual", "fadeblack", 1.0),
    ("gradual", "fade", 1.0),
    ("cut", None, 0),
    ("gradual", "wipeleft", 0.6),
    ("gradual", "dissolve", 0.3),
    ("cut", None, 0),
]


def make_gradual(det, out, piece_s=2.4):
    ff = ffmpeg_binary()
    pieces = pick_pieces(det, len(PLAN) + 1, piece_s)
    inputs = []
    filters = []
    for i, (src, ss) in enumerate(pieces):
        inputs += ["-ss", f"{ss}", "-t", f"{piece_s}", "-i", src]
        filters.append(f"[{i}:v]fps={FPS},scale={W}:{H},setsar=1,format=yuv420p,settb=1/{FPS * 1000}[p{i}]")
    acc, acc_len = "p0", piece_s
    truth = []
    for i, (kind, xf, d) in enumerate(PLAN, start=1):
        nxt = f"a{i}"
        if kind == "cut":
            filters.append(f"[{acc}][p{i}]concat=n=2:v=1:a=0,settb=1/{FPS * 1000}[{nxt}]")
            truth.append({"kind": "cut", "time_s": acc_len})
            acc_len += piece_s
        else:
            off = acc_len - d
            filters.append(f"[{acc}][p{i}]xfade=transition={xf}:duration={d}:offset={off:.4f},settb=1/{FPS * 1000}[{nxt}]")
            truth.append({"kind": "gradual", "type": xf, "start_s": off, "end_s": off + d})
            acc_len = acc_len + piece_s - d
        acc = nxt
    run([ff, "-hide_banner", "-loglevel", "error", "-y", *inputs, "-filter_complex", ";".join(filters),
         "-map", f"[{acc}]", "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-r", str(FPS), out])
    # 换算为帧号（30fps，帧 k 时间 k/30）
    for t in truth:
        if t["kind"] == "cut":
            t["frame"] = round(t["time_s"] * FPS)  # 新镜头第一帧
        else:
            t["start_frame"] = round(t["start_s"] * FPS)
            t["end_frame"] = round(t["end_s"] * FPS) - 1
    return {"fps": FPS, "duration_s": acc_len, "pieces": pieces, "transitions": truth}


def make_vfr(src, src_truth, out, seed=1):
    """逐帧重新分配时间戳生成可变帧率视频。"""
    ff = ffmpeg_binary()
    rng = random.Random(seed)
    with tempfile.TemporaryDirectory() as td:
        run([ff, "-hide_banner", "-loglevel", "error", "-i", src, "-fps_mode", "passthrough", "-q:v", "2",
             os.path.join(td, "f%06d.jpg")])
        files = sorted(f for f in os.listdir(td) if f.endswith(".jpg"))
        rates = [30, 24, 60, 15, 30, 50]
        durs = []
        for k in range(len(files)):
            base = 1.0 / rates[(k // 45) % len(rates)]
            jitter = base * rng.uniform(-0.15, 0.15)
            d = base + jitter
            if rng.random() < 0.03:  # 模拟丢帧：间隔加倍
                d *= 2
            durs.append(round(d * 90000) / 90000)  # 对齐 1/90000 时间基
        lst = os.path.join(td, "list.txt")
        with open(lst, "w") as f:
            for name, d in zip(files, durs):
                # option framerate：让每张图的输入时间基为 1/90000，避免时间戳被取整到 1/25 秒
                f.write(f"file '{os.path.join(td, name)}'\noption framerate 90000\nduration {d:.6f}\n")
            f.write(f"file '{os.path.join(td, files[-1])}'\noption framerate 90000\n")
        run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
             "-fps_mode", "passthrough", "-enc_time_base", "1:90000", "-c:v", "libx264", "-crf", "18",
             "-preset", "fast", "-pix_fmt", "yuv420p", "-video_track_timescale", "90000", out])
    # concat 列表末尾重复了最后一帧（让最后一个 duration 生效），视频里因此多一帧
    files.append(files[-1])
    durs.append(durs[-1])
    t = [0.0]
    for d in durs:
        t.append(t[-1] + d)
    truth = []
    for tr in src_truth["transitions"]:
        if tr["kind"] == "cut":
            k = tr["frame"]
            truth.append({"kind": "cut", "frame": k, "time_ms": t[k] * 1000})
        else:
            truth.append({"kind": "gradual", "type": tr["type"], "start_frame": tr["start_frame"],
                          "end_frame": tr["end_frame"], "start_ms": t[tr["start_frame"]] * 1000,
                          "end_ms": t[tr["end_frame"] + 1] * 1000})
    return {"frame_count": len(files), "frame_times_ms": [x * 1000 for x in t[:-1]],
            "duration_ms": t[len(files)] * 1000, "transitions": truth,
            "nominal_fps_note": "容器 r_frame_rate 不代表真实帧间隔"}


def make_long(out, out1080):
    ff = ffmpeg_binary()
    lst = out + ".txt"
    with open(lst, "w") as f:
        for i in (1, 2, 3):
            f.write(f"file '{os.path.abspath(f'data/{i}.mp4')}'\n")
    run([ff, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
         "-vf", "fps=30,scale=720:1280,setsar=1", "-an", "-c:v", "libx264", "-crf", "20", "-preset", "fast", out])
    os.remove(lst)
    run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", out, "-vf", "scale=1080:1920",
         "-c:v", "libx264", "-crf", "20", "-preset", "fast", out1080])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/test")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    det = ShotDetector(backend="onnxruntime", device="cpu")
    g = os.path.join(a.out, "gradual.mp4")
    gt = make_gradual(det, g)
    json.dump(gt, open(g[:-4] + ".truth.json", "w"), ensure_ascii=False, indent=1)
    print("生成", g)
    v = os.path.join(a.out, "vfr.mp4")
    vt = make_vfr(g, gt, v)
    json.dump(vt, open(v[:-4] + ".truth.json", "w"), ensure_ascii=False, indent=1)
    print("生成", v)
    make_long(os.path.join(a.out, "long.mp4"), os.path.join(a.out, "long1080.mp4"))
    print("生成 long.mp4 / long1080.mp4")


if __name__ == "__main__":
    main()
