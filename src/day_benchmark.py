"""Пакетное сравнение дневных методов OpenCV на снимках с ESP32."""

import argparse
import csv
import time
from pathlib import Path
import cv2
import numpy as np

from day_metrics import compute_metrics
from day_methods import SINGLE_FRAME_METHODS


def save_grid(raw: np.ndarray, results: dict[str, np.ndarray], out_path: Path) -> None:
    tiles = []
    for name, img in [("original", raw), *results.items()]:
        tile = img.copy()
        cv2.putText(
            tile, name, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2, cv2.LINE_AA
        )
        tiles.append(tile)
    h, w = raw.shape[:2]
    while len(tiles) < 6:
        tiles.append(np.zeros((h, w, 3), dtype=np.uint8))
    grid = np.vstack((np.hstack(tiles[:3]), np.hstack(tiles[3:6])))
    cv2.imwrite(str(out_path), grid)


def run_benchmark(input_dir: str, output_dir: str) -> None:
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in in_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        print(f"В папке {in_path} не найдено изображений.")
        return

    rows = []
    for f in files:
        raw = cv2.imread(str(f))
        if raw is None:
            continue
        m0 = compute_metrics(raw)
        rows.append([f.name, "original", 0.0, m0["brightness"], m0["rms_contrast"], m0["weber_contrast"], m0["entropy"]])

        res: dict[str, np.ndarray] = {}
        for name, fn in SINGLE_FRAME_METHODS.items():
            mdir = out_path / name
            mdir.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            out = fn(raw)
            ms = (time.perf_counter() - t0) * 1000.0
            res[name] = out
            cv2.imwrite(str(mdir / f.name), out)
            m = compute_metrics(out)
            rows.append([f.name, name, round(ms, 1), m["brightness"], m["rms_contrast"], m["weber_contrast"], m["entropy"]])

        cdir = out_path / "comparisons"
        cdir.mkdir(parents=True, exist_ok=True)
        save_grid(raw, res, cdir / f"compare_{f.stem}.jpg")

    csv_path = out_path / "day_benchmark_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["file", "method", "time_ms", "brightness", "rms_contrast", "weber_contrast", "entropy"])
        w.writerows(rows)
    print(f"Готово! Файлов: {len(files)}. Метрики: {csv_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Сравнение дневных методов OpenCV.")
    ap.add_argument("--input", default="sd_card_photos")
    ap.add_argument("--output", default="results")
    args = ap.parse_args()
    run_benchmark(args.input, args.output)
