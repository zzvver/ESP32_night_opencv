"""Объективные метрики качества для сравнения методов дневной обработки."""

import cv2
import numpy as np


def compute_metrics(img_bgr: np.ndarray) -> dict[str, float]:
    """Считает среднюю яркость, RMS-контраст, контраст Вебера и энтропию."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean_br = float(np.mean(gray))
    rms_c = float(np.std(gray))

    p5, p95 = np.percentile(gray, (5, 95))
    weber_c = float((p95 - p5) / max(p5 + 1.0, 1.0))

    hist = cv2.calcHist([gray.astype(np.uint8)], [0], None, [256], [0, 256]).ravel()
    prob = hist / max(float(hist.sum()), 1.0)
    prob = prob[prob > 0]
    entropy = float(-np.sum(prob * np.log2(prob)))

    return {
        "brightness": round(mean_br, 2),
        "rms_contrast": round(rms_c, 2),
        "weber_contrast": round(weber_c, 2),
        "entropy": round(entropy, 4),
    }
