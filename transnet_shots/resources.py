"""CPU 资源配置：可用核数（考虑 cgroup 配额，容器里 nproc 看到的是宿主机核数）与默认线程数。"""

from __future__ import annotations

import math
import os
from functools import lru_cache


@lru_cache(maxsize=1)
def available_cpus() -> int:
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    quota = None
    try:  # cgroup v2
        with open("/sys/fs/cgroup/cpu.max") as f:
            q, p = f.read().split()[:2]
            if q != "max":
                quota = int(q) / int(p)
    except (OSError, ValueError):
        try:  # cgroup v1
            with open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") as f:
                q = int(f.read())
            with open("/sys/fs/cgroup/cpu/cpu.cfs_period_us") as f:
                p = int(f.read())
            if q > 0:
                quota = q / p
        except (OSError, ValueError):
            pass
    if quota:
        n = min(n, max(1, math.floor(quota)))
    return max(1, n)


def default_threads() -> int:
    """解码、推理、JPEG 编码使用的线程数：TRANSNET_THREADS，默认可用核数的一半（避免与同机业务抢 CPU）。"""
    env = os.environ.get("TRANSNET_THREADS", "").strip()
    if env and int(env) > 0:
        return int(env)
    return max(1, available_cpus() // 2)
