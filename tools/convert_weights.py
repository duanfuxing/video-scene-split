#!/usr/bin/env python3
"""把 TF SavedModel 权重转换为 PyTorch（.pth）并导出 ONNX，同时校验三者输出一致。

只有转换权重时需要 TensorFlow；服务运行时不需要。
用法（仓库根目录）：
    python tools/convert_weights.py [--tf models/tf-saved-model] [--out models] [--skip-test]
"""

import argparse
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from transnet_shots.model import TransNetV2, TransNetV2Probs  # noqa: E402


def remap_name(x: str) -> str:
    x = x.replace("TransNet/", "")
    parts = []
    for a in x.split("/"):
        if a.startswith("SDDCNN") or a.startswith("DDCNN"):
            a = a.split("_")
            a = a[0] + "." + str(int(a[1]) - 1)
        elif a == "conv_spatial":
            a = "layers.0"
        elif a == "conv_temporal":
            a = "layers.1"
        elif a in ("kernel:0", "gamma:0"):
            a = "weight"
        elif a in ("bias:0", "beta:0"):
            a = "bias"
        elif a == "dense":
            a = "fc1"
        elif a == "dense_1":
            a = "cls_layer1"
        elif a == "dense_2":
            a = "cls_layer2"
        elif a == "dense_3":
            a = "frame_sim_layer.projection"
        elif a == "dense_4":
            a = "frame_sim_layer.fc"
        elif a == "dense_5":
            a = "color_hist_layer.fc"
        elif a in ("FrameSimilarity", "ColorHistograms"):
            a = ""
        elif a == "moving_mean:0":
            a = "running_mean"
        elif a == "moving_variance:0":
            a = "running_var"
        parts.append(a)
    return ".".join(a for a in parts if a != "")


def remap_tensor(x):
    x = x.numpy()
    if x.ndim == 5:
        x = np.transpose(x, [0, 1, 2, 4, 3])
        x = np.transpose(x, [3, 4, 0, 1, 2])
    elif x.ndim == 2:
        x = np.transpose(x)
    return torch.from_numpy(x).clone()


def convert(tf_dir: str):
    import tensorflow as tf

    tf_model = tf.saved_model.load(tf_dir)
    tf_dict = {remap_name(v.name): remap_tensor(v) for v in tf_model.variables}

    net = TransNetV2()
    expected = {k: tuple(v.shape) for k, v in list(net.named_parameters()) + list(net.named_buffers())}
    errors = []
    for k in expected:
        if k not in tf_dict:
            if k.endswith("num_batches_tracked"):
                tf_dict[k] = torch.tensor(1, dtype=torch.long)
            else:
                errors.append(f"{k} 在 TF 权重中缺失")
    for k, v in tf_dict.items():
        if k not in expected:
            errors.append(f"{k} 在 PyTorch 模型中缺失")
        elif tuple(v.shape) != expected[k]:
            errors.append(f"{k} 形状不符 TF={tuple(v.shape)} TORCH={expected[k]}")
    if errors:
        raise RuntimeError("权重转换失败：\n" + "\n".join(errors))
    net.load_state_dict(tf_dict)
    net.eval()
    return net, tf_model


def export_onnx(net: TransNetV2, path: str):
    wrapper = TransNetV2Probs(net).eval()
    dummy = torch.zeros(2, 100, 27, 48, 3, dtype=torch.uint8)
    torch.onnx.export(
        wrapper,
        dummy,
        path,
        input_names=["frames"],
        output_names=["single", "many"],
        dynamic_axes={"frames": {0: "batch"}, "single": {0: "batch"}, "many": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )


def check(net, tf_model, onnx_path, n=10):
    import onnxruntime as ort
    import tensorflow as tf

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    wrapper = TransNetV2Probs(net).eval()
    rng = np.random.default_rng(0)
    worst = {"torch": 0.0, "onnx": 0.0}
    for i in range(n):
        x = rng.integers(0, 256, size=(1 + i % 5, 100, 27, 48, 3), dtype=np.uint8)  # 批大小 1~5，验证动态 batch
        logits, extra = tf_model(tf.cast(x, tf.float32))
        tf_s = tf.sigmoid(logits).numpy()[..., 0]
        tf_m = tf.sigmoid(extra["many_hot"]).numpy()[..., 0]
        with torch.no_grad():
            t_s, t_m = (a.numpy() for a in wrapper(torch.from_numpy(x)))
        o_s, o_m = sess.run(None, {"frames": x})
        d_t = max(np.abs(t_s - tf_s).max(), np.abs(t_m - tf_m).max())
        d_o = max(np.abs(o_s - tf_s).max(), np.abs(o_m - tf_m).max())
        worst["torch"] = max(worst["torch"], float(d_t))
        worst["onnx"] = max(worst["onnx"], float(d_o))
        print(f"随机输入 {i:2d}: |torch-tf|max={d_t:.2e}  |onnx-tf|max={d_o:.2e}")
    print(f"最大概率误差：torch={worst['torch']:.2e} onnx={worst['onnx']:.2e}")
    return worst


def main():
    root = os.path.join(os.path.dirname(__file__), "..")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default=os.path.join(root, "models", "tf-saved-model"))
    ap.add_argument("--out", default=os.path.join(root, "models"))
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()

    net, tf_model = convert(args.tf)
    pth = os.path.join(args.out, "transnetv2.pth")
    onnx_path = os.path.join(args.out, "transnetv2.onnx")
    torch.save(net.state_dict(), pth)
    print(f"已保存 {pth}")
    export_onnx(net, onnx_path)
    print(f"已导出 {onnx_path}")
    if not args.skip_test:
        worst = check(net, tf_model, onnx_path)
        if max(worst.values()) > 1e-4:
            sys.exit("误差超过 1e-4，请检查")


if __name__ == "__main__":
    main()
