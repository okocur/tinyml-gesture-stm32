"""Chargement des gestes enregistrés et découpage train/test."""
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["circle", "left_right", "up_down", "tap", "rest"]
CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]
WINDOW = 200  # 2 s à 100 Hz


def load_dataset(root: Path) -> tuple[np.ndarray, np.ndarray, list[Path]]:
    """Retourne X (N, 6, 200) en float32, y (N,) et la liste des fichiers."""
    xs, ys, files = [], [], []
    for label, name in enumerate(CLASSES):
        for f in sorted((root / name).glob("*.csv")):
            df = pd.read_csv(f)
            if len(df) < WINDOW:
                continue  # enregistrement incomplet
            xs.append(df[CHANNELS].to_numpy(np.float32)[:WINDOW].T)
            ys.append(label)
            files.append(f)
    if not xs:
        raise SystemExit(f"Aucun geste trouvé dans {root}")
    return np.stack(xs), np.array(ys), files


def temporal_split(files: list[Path], y: np.ndarray, test_frac: float = 0.2) -> np.ndarray:
    """Masque de test : les derniers enregistrements de chaque classe (dans l'ordre du temps).

    Plus honnête qu'un tirage au hasard : le test contient des gestes faits plus tard,
    pas des quasi-copies de ceux vus à l'entraînement.
    """
    is_test = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        idx = [i for i in np.argsort([f.name for f in files]) if y[i] == c]
        n_test = max(1, round(test_frac * len(idx)))
        is_test[idx[-n_test:]] = True
    return is_test
