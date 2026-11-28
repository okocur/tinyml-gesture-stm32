"""Crée de faux gestes (signaux synthétiques) pour tester le pipeline sans la carte."""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from common import CLASSES


def fake_gesture(label: str, rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, 2, 200)
    s = np.zeros((200, 6))
    s[:, 2] = 8192  # gravité sur z (±4 g : 8192 LSB par g)
    f = rng.uniform(0.8, 1.2)
    if label == "circle":
        s[:, 0] += 3000 * np.sin(2 * np.pi * f * t)
        s[:, 1] += 3000 * np.cos(2 * np.pi * f * t)
    elif label == "left_right":
        s[:, 0] += 4000 * np.sin(2 * np.pi * 1.5 * f * t)
        s[:, 5] += 2000 * np.sin(2 * np.pi * 1.5 * f * t)
    elif label == "up_down":
        s[:, 2] += 4000 * np.sin(2 * np.pi * 1.5 * f * t)
        s[:, 3] += 2000 * np.sin(2 * np.pi * 1.5 * f * t)
    elif label == "tap":
        k = rng.integers(60, 140)
        s[k:k + 5, 2] += 9000
    s += rng.normal(0, 300, s.shape)
    return s


def main(root: Path = Path("data/raw"), per_class: int = 40) -> None:
    rng = np.random.default_rng(0)
    for label in CLASSES:
        (root / label).mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            s = fake_gesture(label, rng)
            with open(root / label / f"{label}_20261201-{i:06d}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t_ms", "ax", "ay", "az", "gx", "gy", "gz"])
                for k, row in enumerate(s.astype(int)):
                    w.writerow([10 * k, *row])


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw"))
