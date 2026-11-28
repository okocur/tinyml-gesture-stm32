"""Tests rapides du pipeline, sans carte : données synthétiques -> modèle -> ONNX."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "tests"))

from common import CLASSES, WINDOW, load_dataset, temporal_split
from make_fake_data import main as make_fake
from model import GestureCNN


def test_dataset_shapes(tmp_path):
    make_fake(tmp_path, per_class=5)
    X, y, _ = load_dataset(tmp_path)
    assert X.shape == (5 * len(CLASSES), 6, WINDOW)
    assert set(y) == set(range(len(CLASSES)))


def test_temporal_split_keeps_every_class_in_test(tmp_path):
    make_fake(tmp_path, per_class=10)
    _, y, files = load_dataset(tmp_path)
    test = temporal_split(files, y)
    assert set(y[test]) == set(range(len(CLASSES)))
    assert 0 < test.sum() < len(y)


def test_model_is_tiny_and_outputs_logits():
    model = GestureCNN()
    assert sum(p.numel() for p in model.parameters()) < 20_000  # tient largement en Flash
    assert model(torch.zeros(2, 6, WINDOW)).shape == (2, len(CLASSES))


def test_onnx_export_matches_pytorch(tmp_path):
    import onnxruntime as ort

    model = GestureCNN().eval()
    x = torch.randn(1, 6, WINDOW)
    path = tmp_path / "m.onnx"
    torch.onnx.export(model, x, path, input_names=["imu"], output_names=["logits"],
                      opset_version=13, dynamo=False)
    out = ort.InferenceSession(str(path)).run(None, {"imu": x.numpy()})[0]
    np.testing.assert_allclose(out, model(x).detach().numpy(), atol=1e-4)
