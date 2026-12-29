"""Методы улучшения дневных лесных изображений на базе OpenCV.

Основано на обзоре Obzor_OpenCV_ESP32_Day.docx:
1. MSR в канале V (Zotin & Proskurin, 2019, 2023; Jobson et al., 1997)
2. Удаление дымки — метод тёмного канала (He et al., 2011)
3. Баланс белого — Shades of Gray / Grey-World (Finlayson & Trezzi, 2004)
4. Локальное выравнивание контраста CLAHE (Zuiderveld, 1994; Reza, 2004)
5. Слияние экспозиций — Exposure Fusion (Mertens et al., 2007) — для серии кадров
"""

import cv2
import numpy as np


def enhance_msr_hsv(img_bgr: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """MSR в канале V пространства HSV с LUT и статистической нормализацией."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    lut_log = np.log1p(np.arange(256, dtype=np.float32))
    v_log = cv2.LUT(v, lut_log)

    area_sqrt = float(np.sqrt(v.shape[0] * v.shape[1]))
    sigmas = (max(3.0, 0.05 * area_sqrt), max(8.0, 0.10 * area_sqrt), max(15.0, 0.15 * area_sqrt))

    msr = np.zeros_like(v_log, dtype=np.float32)
    v_float = v.astype(np.float32) + 1.0
    for sigma in sigmas:
        blur = cv2.GaussianBlur(v_float, (0, 0), sigmaX=sigma, sigmaY=sigma)
        msr += (1.0 / len(sigmas)) * (v_log - np.log(blur))

    mean_val = float(np.mean(msr))
    std_val = float(np.std(msr))
    low_thr = mean_val - 2.0 * std_val
    high_thr = mean_val + 2.0 * std_val
    v_norm = np.clip((msr - low_thr) / max(high_thr - low_thr, 1e-5), 0.0, 1.0)
    v_u8 = (v_norm * 255.0).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    v_out = clahe.apply(v_u8)
    return cv2.cvtColor(cv2.merge((h, s, v_out)), cv2.COLOR_HSV2BGR)


def enhance_dark_channel_dehaze(
    img_bgr: np.ndarray,
    patch_size: int = 15,
    omega: float = 0.85,
    t_min: float = 0.2,
) -> np.ndarray:
    """Удаление дымки методом тёмного канала (He et al., 2011)."""
    img = img_bgr.astype(np.float32) / 255.0
    min_ch = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(min_ch, kernel)

    # Оценка атмосферного света по самым ярким 0.1% пикселей тёмного канала
    flat_dark = dark.ravel()
    num_top = max(1, int(flat_dark.size * 0.001))
    top_idx = np.argpartition(flat_dark, -num_top)[-num_top:]
    flat_img = img.reshape(-1, 3)
    atm = np.max(flat_img[top_idx], axis=0)
    atm = np.clip(atm, 0.2, 1.0).astype(np.float32)

    norm_img = img / atm[np.newaxis, np.newaxis, :]
    dark_norm = cv2.erode(np.min(norm_img, axis=2), kernel)
    trans = 1.0 - omega * dark_norm

    # Краесохраняющее уточнение карты пропускания (замена guidedFilter без opencv-contrib)
    trans_refined = cv2.bilateralFilter(trans.astype(np.float32), d=9, sigmaColor=0.1, sigmaSpace=9)
    trans_refined = np.clip(trans_refined, t_min, 1.0)[:, :, np.newaxis]

    recovered = (img - atm[np.newaxis, np.newaxis, :]) / trans_refined + atm[np.newaxis, np.newaxis, :]
    return np.clip(recovered * 255.0, 0, 255).astype(np.uint8)


def enhance_shades_of_gray(
    img_bgr: np.ndarray,
    power: int = 6,
    max_gain: float = 1.35,
) -> np.ndarray:
    """Коррекция баланса белого методом Shades of Gray (норма Минковского L_p)."""
    img = img_bgr.astype(np.float32) / 255.0
    means = np.power(np.mean(np.power(np.clip(img, 1e-4, 1.0), power), axis=(0, 1)), 1.0 / power)
    ref = float(np.mean(means))
    gains = ref / np.maximum(means, 1e-4)
    # Ограничение усиления каналов, чтобы зелень леса не уводила кадр в пурпурный оттенок
    gains = np.clip(gains, 1.0 / max_gain, max_gain).astype(np.float32)
    balanced = img * gains[np.newaxis, np.newaxis, :]
    return np.clip(balanced * 255.0, 0, 255).astype(np.uint8)


def enhance_clahe_lab(
    img_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Локальное выравнивание контраста CLAHE в пространстве LAB по каналу L."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def fuse_exposures_mertens(images_bgr: list[np.ndarray]) -> np.ndarray:
    """Слияние серии кадров с разной экспозицией (Mertens et al., 2007)."""
    if len(images_bgr) < 2:
        raise ValueError("Для Exposure Fusion требуется минимум 2 кадра с разной экспозицией.")
    align = cv2.createAlignMTB()
    aligned = [img.copy() for img in images_bgr]
    align.process(aligned, aligned)
    merge = cv2.createMergeMertens()
    fused = merge.process(aligned)
    return np.clip(fused * 255.0, 0, 255).astype(np.uint8)


SINGLE_FRAME_METHODS = {
    "msr_hsv": enhance_msr_hsv,
    "dark_channel_dehaze": enhance_dark_channel_dehaze,
    "shades_of_gray": enhance_shades_of_gray,
    "clahe_lab": enhance_clahe_lab,
}
