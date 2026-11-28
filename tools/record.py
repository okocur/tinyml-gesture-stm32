"""Enregistre des gestes étiquetés depuis la Nucleo (flux série CSV).

Protocole attendu (firmware) : une ligne par échantillon, à 100 Hz, 115200 bauds :
    t_ms,ax,ay,az,gx,gy,gz
Usage :
    uv run python tools/record.py --port COM5
"""
import argparse
import csv
import time
from pathlib import Path

import serial

GESTURES = {"c": "circle", "h": "left_right", "v": "up_down", "t": "tap", "r": "rest"}
FIELDS = ["t_ms", "ax", "ay", "az", "gx", "gy", "gz"]


def read_sample(ser: serial.Serial) -> list[str] | None:
    line = ser.readline().decode(errors="ignore").strip()
    parts = line.split(",")
    return parts if len(parts) == len(FIELDS) else None


def record(ser: serial.Serial, n_samples: int) -> list[list[str]]:
    ser.reset_input_buffer()
    rows = []
    while len(rows) < n_samples:
        s = read_sample(ser)
        if s:
            rows.append(s)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True, help="ex. COM5 (Windows) ou /dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--rate", type=int, default=100, help="Hz, doit correspondre au firmware")
    ap.add_argument("--out", type=Path, default=Path("data/raw"))
    args = ap.parse_args()

    n = int(args.seconds * args.rate)
    menu = "  ".join(f"[{k}] {v}" for k, v in GESTURES.items())
    with serial.Serial(args.port, args.baud, timeout=1) as ser:
        print(f"Connecté à {args.port}. {menu}  [q] quitter")
        while (key := input("Geste ? ").strip().lower()) != "q":
            if key not in GESTURES:
                continue
            label = GESTURES[key]
            for i in (3, 2, 1):
                print(f"  {i}…", end=" ", flush=True)
                time.sleep(0.5)
            print("GO")
            rows = record(ser, n)
            folder = args.out / label
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{label}_{time.strftime('%Y%m%d-%H%M%S')}.csv"
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(FIELDS)
                w.writerows(rows)
            count = len(list(folder.glob("*.csv")))
            print(f"  ✓ {path.name} ({count} exemples pour '{label}')")


if __name__ == "__main__":
    main()
