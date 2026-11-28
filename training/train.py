"""Entraîne le 1D-CNN, l'évalue et l'exporte en ONNX float32.

Usage : uv run python training/train.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn

from common import CLASSES, load_dataset, temporal_split
from model import GestureCNN


def augment(x: torch.Tensor) -> torch.Tensor:
    """Variations réalistes : décalage dans le temps, amplitude, bruit."""
    shift = int(torch.randint(-20, 21, (1,)))
    x = torch.roll(x, shifts=shift, dims=2)
    x = x * (1 + 0.1 * torch.randn(x.shape[0], 1, 1))
    return x + 0.05 * torch.randn_like(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("models"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    X, y, files = load_dataset(args.data)
    test = temporal_split(files, y)
    # Normalisation par canal, calculée sur le train uniquement (sinon fuite d'information)
    mean = X[~test].mean(axis=(0, 2), keepdims=True)
    std = X[~test].std(axis=(0, 2), keepdims=True) + 1e-6
    Xn = (X - mean) / std
    print(f"{len(y)} gestes : {(~test).sum()} train / {test.sum()} test")

    xtr, ytr = torch.tensor(Xn[~test]), torch.tensor(y[~test])
    xte, yte = torch.tensor(Xn[test]), torch.tensor(y[test])
    model = GestureCNN()
    print(f"Paramètres : {sum(p.numel() for p in model.parameters())}")
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(args.epochs):
        model.train()
        for idx in torch.randperm(len(ytr)).split(32):
            opt.zero_grad()
            loss = loss_fn(model(augment(xtr[idx])), ytr[idx])
            loss.backward()
            opt.step()
        sched.step()
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                acc = (model(xte).argmax(1) == yte).float().mean().item()
            print(f"epoch {epoch + 1:3d}  loss {loss.item():.3f}  test acc {acc:.3f}")

    model.eval()
    with torch.no_grad():
        pred = model(xte).argmax(1).numpy()
    print(classification_report(yte.numpy(), pred, labels=range(len(CLASSES)),
                                target_names=CLASSES, zero_division=0))
    print("Matrice de confusion (lignes = vrai, colonnes = prédit) :")
    print(confusion_matrix(yte.numpy(), pred, labels=range(len(CLASSES))))

    args.out.mkdir(exist_ok=True)
    torch.save(model.state_dict(), args.out / "gesture_fp32.pt")
    norm = {"mean": mean.ravel().tolist(), "std": std.ravel().tolist(), "classes": CLASSES}
    (args.out / "norm.json").write_text(json.dumps(norm, indent=2))
    np.savez_compressed(args.out / "test_set.npz", x=Xn[test], y=y[test], x_train=Xn[~test])
    torch.onnx.export(model, xte[:1], args.out / "gesture_fp32.onnx", input_names=["imu"],
                      output_names=["logits"], opset_version=13, dynamo=False)
    print(f"Modèles enregistrés dans {args.out}/")


if __name__ == "__main__":
    main()
