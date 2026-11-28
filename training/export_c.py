"""Génère firmware/Core/Inc/model_params.h : normalisation, classes et une fenêtre de test.

La fenêtre de test (golden) permet de vérifier que la carte donne la même réponse que le PC.
Usage : uv run python training/export_c.py
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODELS = Path("models")
OUT = Path("firmware/Core/Inc/model_params.h")


def c_array(values) -> str:
    return ", ".join(f"{v:.6f}f" for v in np.ravel(values))


def main() -> None:
    norm = json.loads((MODELS / "norm.json").read_text())
    d = np.load(MODELS / "test_set.npz")
    golden = d["x"][0].astype(np.float32)  # déjà normalisée, forme (6, 200)
    sess = ort.InferenceSession(str(MODELS / "gesture_int8.onnx"),
                                providers=["CPUExecutionProvider"])
    expected = sess.run(None, {"imu": golden[None]})[0][0]
    classes = ", ".join(f'"{c}"' for c in norm["classes"])
    top = norm["classes"][int(expected.argmax())]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(f"""/* Généré par training/export_c.py : ne pas modifier à la main */
#ifndef MODEL_PARAMS_H
#define MODEL_PARAMS_H

#define N_CHANNELS 6
#define WINDOW_LEN 200
#define N_CLASSES {len(norm["classes"])}

static const char *const CLASS_NAMES[N_CLASSES] = {{{classes}}};
static const float NORM_MEAN[N_CHANNELS] = {{{c_array(norm["mean"])}}};
static const float NORM_STD[N_CHANNELS] = {{{c_array(norm["std"])}}};

/* Fenêtre de test normalisée, rangée canal par canal : GOLDEN_IN[c * WINDOW_LEN + t] */
static const float GOLDEN_IN[N_CHANNELS * WINDOW_LEN] = {{{c_array(golden)}}};
/* Logits attendus (onnxruntime, modèle int8) ; classe attendue : {top} */
static const float GOLDEN_OUT[N_CLASSES] = {{{c_array(expected)}}};

#endif
""")
    print(f"{OUT} écrit (classe golden attendue : {top})")


if __name__ == "__main__":
    main()
