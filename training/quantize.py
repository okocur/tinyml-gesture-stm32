"""Quantification int8 post-entraînement (format QDQ, accepté par X-CUBE-AI) et comparaison.

Usage : uv run python training/quantize.py
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)

MODELS = Path("models")


class Calibration(CalibrationDataReader):
    """Fournit des fenêtres du train pour mesurer les plages de valeurs des activations."""

    def __init__(self, x: np.ndarray, n: int = 100):
        self.it = iter(x[:n, None].astype(np.float32))

    def get_next(self):
        w = next(self.it, None)
        return None if w is None else {"imu": w}


def accuracy(path: Path, x: np.ndarray, y: np.ndarray) -> float:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    pred = [sess.run(None, {"imu": w[None].astype(np.float32)})[0].argmax() for w in x]
    return float((np.array(pred) == y).mean())


def main() -> None:
    d = np.load(MODELS / "test_set.npz")
    quantize_static(
        str(MODELS / "gesture_fp32.onnx"), str(MODELS / "gesture_int8.onnx"),
        Calibration(d["x_train"]), quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True,
    )
    for name in ("gesture_fp32.onnx", "gesture_int8.onnx"):
        p = MODELS / name
        print(f"{name:20s} précision test {accuracy(p, d['x'], d['y']):.3f}  "
              f"taille {p.stat().st_size / 1024:.1f} Ko")


if __name__ == "__main__":
    main()
