"""推理后端：ONNX Runtime 与 PyTorch，各自支持 CPU / CUDA。

统一接口：backend.run(windows) -> (single, many)
  windows: uint8 [B, 100, 27, 48, 3]
  single/many: float32 [B, 100]（已 sigmoid 的概率）
两个库都是可选依赖，只在用到时导入。
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np

from .errors import BackendUnavailable

DEFAULT_MODEL_DIR = os.environ.get(
    "TRANSNET_MODEL_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
)


class Backend:
    name = "base"
    device = "cpu"

    def run(self, windows: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    @property
    def label(self) -> str:
        return f"{self.name}:{self.device}"


class OnnxBackend(Backend):
    name = "onnxruntime"

    def __init__(self, device: str = "cpu", model_dir: str = DEFAULT_MODEL_DIR, threads: int = 0):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise BackendUnavailable("未安装 onnxruntime") from e
        path = os.path.join(model_dir, "transnetv2.onnx")
        if not os.path.isfile(path):
            raise BackendUnavailable(f"找不到模型文件 {path}")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads > 0:
            opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        # 关闭线程自旋等待：空闲时不占 CPU，避免与同进程的 ffmpeg 解码、同机业务服务抢核
        if os.environ.get("TRANSNET_ORT_SPINNING", "0") != "1":
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.log_severity_level = 3
        if device == "cuda":
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise BackendUnavailable("onnxruntime 没有 CUDAExecutionProvider（需安装 onnxruntime-gpu）")
            # onnxruntime-gpu >= 1.21 可以加载 pip 安装的 nvidia-* CUDA/cuDNN 库
            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass
            # use_tf32=0：关闭 TF32（Ampere 及以后的显卡默认开启），保证与 CPU/TF 结果误差在 1e-6 级，
            # 两份部署（GPU/CPU）输出一致
            providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC", "use_tf32": "0"}),
                         "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(path, sess_options=opts, providers=providers)
        if device == "cuda" and self.sess.get_providers()[0] != "CUDAExecutionProvider":
            raise BackendUnavailable("onnxruntime CUDA 初始化失败（检查 CUDA/cuDNN 版本），已回退 CPU")
        self.device = device

    def run(self, windows):
        single, many = self.sess.run(None, {"frames": windows})
        return single, many


class TorchBackend(Backend):
    name = "torch"

    def __init__(self, device: str = "cpu", model_dir: str = DEFAULT_MODEL_DIR, threads: int = 0):
        try:
            import torch
        except ImportError as e:
            raise BackendUnavailable("未安装 torch") from e
        from .model import TransNetV2, TransNetV2Probs

        if device == "cuda" and not torch.cuda.is_available():
            raise BackendUnavailable("torch 检测不到可用的 CUDA 设备")
        if device == "cuda":
            # 关闭 TF32（Ampere 及以后默认开启，误差约 1e-3），保证与 CPU/TF 结果一致
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        path = os.path.join(model_dir, "transnetv2.pth")
        if not os.path.isfile(path):
            raise BackendUnavailable(f"找不到模型文件 {path}")
        if threads > 0:
            torch.set_num_threads(threads)
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
        net = TransNetV2()
        try:
            state = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:  # torch < 1.13
            state = torch.load(path, map_location="cpu")
        net.load_state_dict(state)
        self.torch = torch
        self.model = TransNetV2Probs(net).eval().to(device)
        self.device = device

    def run(self, windows):
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(windows)).to(self.device, non_blocking=True)
            single, many = self.model(x)
            return single.float().cpu().numpy(), many.float().cpu().numpy()


BACKENDS = {"onnxruntime": OnnxBackend, "onnx": OnnxBackend, "torch": TorchBackend, "pytorch": TorchBackend}


def create_backend(name: str, device: str, model_dir: str = DEFAULT_MODEL_DIR, threads: int = 0) -> Backend:
    try:
        cls = BACKENDS[name.lower()]
    except KeyError:
        raise BackendUnavailable(f"未知后端 {name}（可选 onnxruntime / torch）")
    return cls(device=device, model_dir=model_dir, threads=threads)


def cuda_candidates() -> dict:
    """各后端在本机能否使用 CUDA（只做快速检查，不加载模型）。"""
    res = {}
    try:
        import onnxruntime as ort

        res["onnxruntime"] = "CUDAExecutionProvider" in ort.get_available_providers()
    except ImportError:
        pass
    try:
        import torch

        res["torch"] = bool(torch.cuda.is_available())
    except ImportError:
        pass
    return res
