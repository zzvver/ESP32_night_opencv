"""Реализации классических методов улучшения ночных кадров на базе OpenCV.

Архитектура проекта: ESP32 + камера OV2640 (без ИК-подсветки) + PIR-датчик
-> сохранение JPEG на microSD -> пакетная постобработка на ПК.
"""

import cv2
import numpy as np


def enhance_clahe_bilateral(
    img_bgr: np.ndarray,
    clip_limit: float = 2.5,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Метод 1: CLAHE в пространстве LAB + билатеральный фильтр.

    Источник: Zuiderveld (1994), Шарма Вед (КиберЛенинка, 2017).
    """
    denoised = cv2.bilateralFilter(img_bgr, d=7, sigmaColor=50, sigmaSpace=50)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)

    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def enhance_fast_retinex_hsv(
    img_bgr: np.ndarray,
    sigma: float = 35.0,
    sat_gain: float = 0.15,
) -> np.ndarray:
    """Метод 2: Быстрый алгоритм Retinex в HSV с адаптивной гаммой (RBFA).

    Источник: Liu S. et al., Entropy, 2021 (PMC8231777).
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    v_norm = v / 255.0
    v_min, v_max = np.percentile(v_norm, (1, 99))
    v_stretch = np.clip((v_norm - v_min) / max(float(v_max - v_min), 1e-4), 0.0, 1.0).astype(np.float32)

    illum = cv2.GaussianBlur(v_stretch, (0, 0), sigmaX=sigma, sigmaY=sigma)
    mean_v = float(np.mean(v_stretch))
    gamma = float(np.clip(np.log(0.5) / np.log(max(mean_v, 1e-4)), 0.3, 1.0))
    illum_corr = np.power(np.clip(illum, 1e-4, 1.0), gamma).astype(np.float32)

    v_retinex = v_stretch / (illum_corr + 0.15)
    v_out = np.clip(v_retinex / max(float(np.max(v_retinex)), 1e-4), 0.0, 1.0).astype(np.float32)

    # Коррекция насыщенности S, чтобы осветлённый кадр не выглядел блёклым
    s_out = np.clip(s * (1.0 + sat_gain * (v_out - v_norm)), 0.0, 255.0).astype(np.float32)
    v_scaled = np.clip(v_out * 255.0, 0.0, 255.0).astype(np.float32)
    hsv_out = cv2.merge((h, s_out, v_scaled)).astype(np.uint8)
    return cv2.cvtColor(hsv_out, cv2.COLOR_HSV2BGR)


def enhance_zotin_proskurin(
    img_bgr: np.ndarray,
    clip_limit: float = 2.0,
) -> np.ndarray:
    """Метод 3: Адаптивная коррекция освещённости для таёжных фотоловушек.

    HSV + многомасштабный Retinex + LUT для log + статистическая нормализация + CLAHE.
    Источник: Zotin A. G., Proskurin A. V., ISPRS Archives, 2023.
    """
    clean = cv2.bilateralFilter(img_bgr, d=5, sigmaColor=35, sigmaSpace=35)
    hsv = cv2.cvtColor(clean, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    lut_log = np.log1p(np.arange(256, dtype=np.float32))
    v_log = cv2.LUT(v, lut_log)

    diag = float(np.hypot(*v.shape))
    sigmas = (max(3.0, 0.015 * diag), max(10.0, 0.06 * diag), max(25.0, 0.18 * diag))

    msr = np.zeros_like(v_log, dtype=np.float32)
    v_float = v.astype(np.float32) + 1.0
    weight = 1.0 / len(sigmas)
    for sigma in sigmas:
        blur = cv2.GaussianBlur(v_float, (0, 0), sigmaX=sigma, sigmaY=sigma)
        msr += weight * (v_log - np.log(blur))

    mean_val = float(np.mean(msr))
    std_val = float(np.std(msr))
    low_q, high_q = np.percentile(msr, (1.5, 98.5))
    low_thr = max(float(low_q), mean_val - 2.2 * std_val)
    high_thr = min(float(high_q), mean_val + 2.2 * std_val)

    v_norm = np.clip((msr - low_thr) / max(high_thr - low_thr, 1e-5), 0.0, 1.0)
    v_u8 = (v_norm * 255.0).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    v_final = clahe.apply(v_u8)

    return cv2.cvtColor(cv2.merge((h, s, v_final)), cv2.COLOR_HSV2BGR)


def enhance_lime_simplified(
    img_bgr: np.ndarray,
    gamma: float = 0.7,
    denoise_h: int = 6,
) -> np.ndarray:
    """Метод 4: Упрощённая схема LIME с краесохраняющим сглаживанием и шумоподавлением.

    Источник: Guo et al. (IEEE TIP, 2017); оптимизированная схема PMC9522496 (2022).
    """
    img = img_bgr.astype(np.float32) / 255.0

    # Начальная оценка освещённости как максимум по B, G, R
    t_init = np.max(img, axis=2)

    # Структурное сглаживание без ореолов на границах
    t_refined = cv2.bilateralFilter(t_init, d=15, sigmaColor=0.2, sigmaSpace=15)
    t_refined = np.clip(t_refined, 0.05, 1.0).astype(np.float32)

    t_gamma = np.power(t_refined, gamma)[:, :, np.newaxis]
    enhanced = np.clip(img / t_gamma, 0.0, 1.0)
    out_u8 = (enhanced * 255.0).astype(np.uint8)

    # Постобработка шума после осветления тёмных областей
    return cv2.fastNlMeansDenoisingColored(
        out_u8,
        None,
        h=denoise_h,
        hColor=denoise_h,
        templateWindowSize=7,
        searchWindowSize=21,
    )


METHODS = {
    "clahe_bilateral": enhance_clahe_bilateral,
    "fast_retinex_hsv": enhance_fast_retinex_hsv,
    "zotin_proskurin": enhance_zotin_proskurin,
    "lime_simplified": enhance_lime_simplified,
}
