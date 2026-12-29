"""Пакетное сравнение 4 методов OpenCV на снимках с microSD-карты ESP32."""

import argparse
import csv
import time
from pathlib import Path
import cv2
import numpy as np

from metrics import compute_metrics
from methods import METHODS


def save_comparison_grid(
    raw_img: np.ndarray,
    results: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Сохраняет коллаж (исходник + 4 метода) для наглядной оценки и отчёта."""
    tiles = []
    labeled_items = [("original", raw_img), *results.items()]
    for name, img in labeled_items:
        tile = img.copy()
        cv2.putText(
            tile,
            name,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    # Сетка: верхняя строка (3 кадра), нижняя строка (2 кадра + чёрный заполнитель)
    h, w = raw_img.shape[:2]
    blank = np.zeros((h, w, 3), dtype=np.uint8)
    while len(tiles) < 6:
        tiles.append(blank)

    row1 = np.hstack(tiles[:3])
    row2 = np.hstack(tiles[3:6])
    grid = np.vstack((row1, row2))
    cv2.imwrite(str(out_path), grid)


def run_benchmark(input_dir: str, output_dir: str) -> None:
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        p for p in in_path.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_files:
        print(f"В папке {in_path} не найдено изображений (.jpg, .jpeg, .png).")
        return

    rows = []
    for img_file in image_files:
        raw = cv2.imread(str(img_file))
        if raw is None:
            continue

        base_m = compute_metrics(raw)
        rows.append([
            img_file.name,
            "original",
            0.0,
            base_m["brightness"],
            base_m["rms_contrast"],
            base_m["weber_contrast"],
            base_m["entropy"],
        ])

        results: dict[str, np.ndarray] = {}
        for method_name, func in METHODS.items():
            method_dir = out_path / method_name
            method_dir.mkdir(parents=True, exist_ok=True)

            t0 = time.perf_counter()
            enhanced = func(raw)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            results[method_name] = enhanced
            cv2.imwrite(str(method_dir / img_file.name), enhanced)

            m = compute_metrics(enhanced)
            rows.append([
                img_file.name,
                method_name,
                round(elapsed_ms, 1),
                m["brightness"],
                m["rms_contrast"],
                m["weber_contrast"],
                m["entropy"],
            ])

        grid_dir = out_path / "comparisons"
        grid_dir.mkdir(parents=True, exist_ok=True)
        save_comparison_grid(raw, results, grid_dir / f"compare_{img_file.stem}.jpg")

    csv_path = out_path / "benchmark_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow([
            "file",
            "method",
            "time_ms",
            "brightness",
            "rms_contrast",
            "weber_contrast",
            "entropy",
        ])
        writer.writerows(rows)

    print(f"Готово! Обработано файлов: {len(image_files)}. Таблица метрик: {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Сравнение методов улучшения ночных фото с ESP32 (OpenCV)."
    )
    parser.add_argument(
        "--input",
        default="sd_card_photos",
        help="Папка со снимками с microSD-карты",
    )
    parser.add_argument(
        "--output",
        default="results",
        help="Папка для сохранения результатов и benchmark_metrics.csv",
    )
    args = parser.parse_args()
    run_benchmark(args.input, args.output)
