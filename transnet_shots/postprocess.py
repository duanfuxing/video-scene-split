"""把模型的逐帧概率转换为镜头与转场。

训练标注约定（training/create_dataset.py）：
- 硬切 [A 最后一帧]|[B 第一帧]：single 标在 A 的最后一帧，many_hot 只标这一帧；
- 渐变 [A 最后纯净帧][x][x]...[B 第一帧]：many_hot 标 A 最后纯净帧 + 所有混合帧，single 标在中间。

因此：
- 切点：single > threshold 的连续帧段视为一次转场，取段内峰值帧 p，新镜头从 p+1 开始；
- 范围：从 p 向两侧扩展 many > many_threshold 的连续帧（不越过相邻转场的峰值），得到 [a, b]；
  混合帧为 a+1..b，数量 b-a；数量 >= min_gradual_frames 判为 gradual，否则为 cut。
- 镜头首尾相接：每一帧都属于某个镜头；渐变的完整范围在 transitions 里单独给出。

时间约定：帧 k 的开始时间为 pts[k]，结束时间为 pts[k+1]（最后一帧为视频结束时间），
镜头/转场区间为 [start_ms, end_ms)；帧号从 0 开始，end_frame 含该帧。
硬切的 start_frame = end_frame = 新镜头第一帧，start_ms = end_ms = 该帧 pts。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np


@dataclass
class PostprocessOptions:
    threshold: float = 0.5  # single 头判定切点的阈值（与 TransNet V2 官方默认一致）
    many_threshold: float = 0.5  # many_hot 头判定转场覆盖帧的阈值
    min_gradual_frames: int = 3  # 混合帧数 >= 该值判为渐变


def _runs(mask: np.ndarray):
    """返回 mask 中连续 True 段的 (start, end) 闭区间。"""
    if not mask.any():
        return []
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def find_transitions(single: np.ndarray, many: np.ndarray, opts: PostprocessOptions):
    """返回转场列表，每个为 dict(peak, a, b, score)；a..b 为 many_hot 覆盖帧（含 A 的最后纯净帧）。"""
    n = len(single)
    peaks = []
    for s, e in _runs(single > opts.threshold):
        p = s + int(np.argmax(single[s : e + 1]))
        if p >= n - 1:  # 最后一帧之后没有新镜头
            continue
        peaks.append(p)

    out = []
    for i, p in enumerate(peaks):
        lo = peaks[i - 1] + 1 if i > 0 else 0
        hi = peaks[i + 1] - 1 if i + 1 < len(peaks) else n - 2
        a = b = p
        while a - 1 >= lo and many[a - 1] > opts.many_threshold:
            a -= 1
        while b + 1 <= hi and many[b + 1] > opts.many_threshold:
            b += 1
        out.append({"peak": p, "a": a, "b": b, "score": float(single[p])})
    return out


def build_result(
    single: np.ndarray,
    many: np.ndarray,
    pts_ms: np.ndarray,
    end_ms: float,
    opts: PostprocessOptions,
):
    """返回 (shots, transitions) 两个 dict 列表。"""
    n = len(single)
    bounds = np.append(pts_ms, end_ms)  # bounds[k] = 帧 k 开始；bounds[n] = 视频结束

    def ms(k: int) -> int:
        return int(round(float(bounds[k])))

    trans = find_transitions(single, many, opts)
    transitions: List[dict] = []
    starts = [0]
    for t in trans:
        p, a, b = t["peak"], t["a"], t["b"]
        starts.append(p + 1)
        mixed = b - a
        if mixed >= opts.min_gradual_frames:
            sf, ef = a + 1, b
            transitions.append({
                "index": len(transitions), "kind": "gradual",
                "start_ms": ms(sf), "end_ms": ms(ef + 1),
                "start_frame": sf, "end_frame": ef,
                "score": round(t["score"], 4),
            })
        else:
            transitions.append({
                "index": len(transitions), "kind": "cut",
                "start_ms": ms(p + 1), "end_ms": ms(p + 1),
                "start_frame": p + 1, "end_frame": p + 1,
                "score": round(t["score"], 4),
            })

    shots = []
    for i, s in enumerate(starts):
        e = (starts[i + 1] - 1) if i + 1 < len(starts) else n - 1
        shots.append({
            "index": i,
            "start_ms": ms(s), "end_ms": ms(e + 1),
            "start_frame": int(s), "end_frame": int(e),
        })
    return shots, transitions


def fps_mode(pts_ms: np.ndarray) -> str:
    """根据帧间隔判断恒定帧率（cfr）或可变帧率（vfr）。"""
    if len(pts_ms) < 3:
        return "cfr"
    d = np.diff(pts_ms)
    med = float(np.median(d))
    if med <= 0:
        return "vfr"
    # 容差：时间基取整误差（约 0.1ms）或帧间隔的 2%
    tol = max(0.15, 0.02 * med)
    return "vfr" if float(np.max(np.abs(d - med))) > tol else "cfr"
