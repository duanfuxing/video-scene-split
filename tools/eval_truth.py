#!/usr/bin/env python3
"""用 data/test/*.truth.json 评估检测结果：切点时间误差、转场类型、渐变范围重合度、误检/漏检。
对可变帧率视频，同时给出旧算法（帧号 ÷ 容器帧率）的误差作对照。

用法：python tools/eval_truth.py [data/test/gradual.mp4 data/test/vfr.mp4] [--json out.json]
"""

import argparse
import json
import os
import subprocess
import sys
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transnet_shots import ShotDetector  # noqa: E402
from transnet_shots.decode import ffprobe_binary  # noqa: E402


def container_fps(path):
    out = subprocess.run([ffprobe_binary(), "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate,avg_frame_rate", "-of", "json", path], capture_output=True, text=True).stdout
    st = json.loads(out)["streams"][0]
    return float(Fraction(st["r_frame_rate"])), float(Fraction(st["avg_frame_rate"]))


def truth_ms(path, t):
    """统一换算真实值为毫秒（gradual.truth 用秒，vfr.truth 已是毫秒）。"""
    if t["kind"] == "cut":
        return t.get("time_ms", t.get("time_s", 0) * 1000), None
    return t.get("start_ms", t.get("start_s", 0) * 1000), t.get("end_ms", t.get("end_s", 0) * 1000)


def evaluate(det, path):
    truth = json.load(open(path[:-4] + ".truth.json"))
    res = det.detect(path)
    r_fps, avg_fps = container_fps(path)
    frame_ms = 1000.0 / avg_fps
    detected = list(res.transitions)
    used = set()
    rows = []
    for t in truth["transitions"]:
        a, b = truth_ms(path, t)
        center = a if b is None else (a + b) / 2
        best, bd = None, 1e9
        for i, d in enumerate(detected):
            if i in used:
                continue
            dc = d["start_ms"] if d["kind"] == "cut" else (d["start_ms"] + d["end_ms"]) / 2
            dist = abs(dc - center)
            if dist < bd:
                best, bd = i, dist
        row = {"truth": t["kind"] + (f"({t.get('type')})" if t.get("type") else ""), "truth_ms": [round(a, 1)] + ([round(b, 1)] if b else [])}
        tol = 700 if b else 250
        if best is None or bd > tol:
            row["result"] = "漏检"
            rows.append(row)
            continue
        used.add(best)
        d = detected[best]
        row["detected"] = d["kind"]
        row["detected_ms"] = [d["start_ms"], d["end_ms"]]
        row["kind_ok"] = d["kind"] == t["kind"]
        if t["kind"] == "cut":
            # 硬切：新镜头第一帧的时间
            row["err_ms"] = round(d["start_ms"] - a, 1)
            row["err_frames"] = round((d["start_ms"] - a) / frame_ms, 2)
            if "frame" in t:
                k = t["frame"]
                # 旧算法：帧号 ÷ 帧率（容器标称帧率不合理时用平均帧率，对旧算法更有利）
                fps_old = r_fps if 1 <= r_fps <= 240 else avg_fps
                row["old_method_err_ms"] = round(k / fps_old * 1000 - a, 1)
        else:
            # 渐变：范围重合度（IoU）；切点（镜头分界）落在转场内即可
            inter = max(0.0, min(b, d["end_ms"]) - max(a, d["start_ms"]))
            union = max(b, d["end_ms"]) - min(a, d["start_ms"])
            row["iou"] = round(inter / union, 3) if union > 0 else 0.0
            row["start_err_ms"] = round(d["start_ms"] - a, 1)
            row["end_err_ms"] = round(d["end_ms"] - b, 1)
        rows.append(row)
    fps_ = [detected[i] for i in range(len(detected)) if i not in used]
    cut_rows = [r for r in rows if "err_ms" in r]
    grad_rows = [r for r in rows if "iou" in r]
    summary = {
        "video": path,
        "fps_mode": res.fps_mode,
        "container_fps": round(r_fps, 3),
        "avg_fps": round(avg_fps, 3),
        "truth_transitions": len(truth["transitions"]),
        "detected_transitions": len(detected),
        "missed": sum(1 for r in rows if r.get("result") == "漏检"),
        "false_positives": [{"kind": d["kind"], "ms": [d["start_ms"], d["end_ms"]], "score": d["score"]} for d in fps_],
        "kind_accuracy": f"{sum(1 for r in rows if r.get('kind_ok'))}/{len(rows)}",
        "cut_max_abs_err_ms": max((abs(r["err_ms"]) for r in cut_rows), default=None),
        "cut_max_abs_err_frames": max((abs(r["err_frames"]) for r in cut_rows), default=None),
        "old_method_max_abs_err_ms": max((abs(r["old_method_err_ms"]) for r in cut_rows if "old_method_err_ms" in r), default=None),
        "gradual_min_iou": min((r["iou"] for r in grad_rows), default=None),
        "gradual_mean_iou": round(sum(r["iou"] for r in grad_rows) / len(grad_rows), 3) if grad_rows else None,
        "rows": rows,
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="*", default=["data/test/gradual.mp4", "data/test/vfr.mp4"])
    ap.add_argument("--json")
    ap.add_argument("--backend", default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    det = ShotDetector(backend=a.backend, device=a.device)
    out = [evaluate(det, v) for v in a.videos]
    for s in out:
        print(f"\n=== {s['video']}  ({s['fps_mode']}, 容器帧率 {s['container_fps']}, 平均 {s['avg_fps']})")
        for r in s["rows"]:
            print("  ", json.dumps(r, ensure_ascii=False))
        print("  汇总:", json.dumps({k: v for k, v in s.items() if k not in ("rows", "video")}, ensure_ascii=False))
    if a.json:
        json.dump(out, open(a.json, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
