"""Prepare PP-OCRv6-small ONNX at the two ICDAR evaluation sizes for IREE CUDA."""

import argparse
from pathlib import Path
import subprocess

import onnx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="PaddlePaddle PP-OCRv6_small_det_onnx inference.onnx")
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", default="sm_75", help="NVIDIA SM architecture")
    args = parser.parse_args()
    for width in (992, 1312):
        directory = args.output / str(width)
        directory.mkdir(parents=True, exist_ok=True)
        model = onnx.load(args.model)
        del model.graph.value_info[:]
        for value, channels in [(model.graph.input[0], 3), (model.graph.output[0], 1)]:
            for dim, length in zip(value.type.tensor_type.shape.dim, (1, channels, 736, width)):
                dim.dim_value = length
        static = directory / "static.onnx"
        mlir = directory / "model.mlir"
        onnx.save(onnx.shape_inference.infer_shapes(model), static)
        subprocess.run(["iree-import-onnx", static, "-o", mlir], check=True)
        subprocess.run(["iree-compile", mlir, "--iree-hal-target-backends=cuda",
                        f"--iree-cuda-target={args.target}", "-o", directory / "model.vmfb"],
                       check=True)


if __name__ == "__main__":
    main()
