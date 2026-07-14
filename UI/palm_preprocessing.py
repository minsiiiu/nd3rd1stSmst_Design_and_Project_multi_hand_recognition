# ============================================================
# palm_preprocessing.py
# MediapipeFinal_ver_2.ipynb 에서 추출한 RGB 전처리 모듈
# webcam/파일 이미지 → ROI → overlay_rgb 변환
# ============================================================
import os
import glob
import random
import time
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ── MediaPipe Hand Landmarker 초기화 ──
import urllib.request
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = Path("hand_landmarker.task").resolve()

def init_detector():
    if not MODEL_PATH.exists():
        print("MediaPipe 모델 다운로드 중...")
        urllib.request.urlretrieve(MODEL_URL, str(MODEL_PATH))
    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)

detector = init_detector()
print("Hand Landmarker 준비 완료")

def crop_quad_to_square(img_bgr, quad_pts, out_size=224):
    """
    quad_pts 순서: [TL, TR, BR, BL]
    """
    src = np.array(quad_pts, dtype=np.float32)
    dst = np.array([
        [0, 0],
        [out_size - 1, 0],
        [out_size - 1, out_size - 1],
        [0, out_size - 1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src, dst)
    crop = cv2.warpPerspective(
        img_bgr,
        M,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )
    return crop, M


def remove_small_components(binary_img, min_area=18):
    binary01 = (binary_img > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary01, connectivity=8)

    cleaned = np.zeros_like(binary_img)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            cleaned[labels == i] = 255

    return cleaned


def make_inner_palm_mask(roi_shape, center_y_ratio=0.56, axis_x_ratio=0.38, axis_y_ratio=0.31):
    """
    중앙 손바닥 쪽만 남기기 위한 부드러운 마스크
    """
    h, w = roi_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    center = (int(w * 0.50), int(h * center_y_ratio))
    axes = (
        max(1, int(w * axis_x_ratio)),
        max(1, int(h * axis_y_ratio))
    )

    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (25, 25), 0)
    return mask

#수정된셀 fallback 추가
import cv2
import numpy as np
import mediapipe as mp

# -------------------------------------------------
# MediaPipe 보조 전처리
# -------------------------------------------------
def _enhance_for_mediapipe(img_bgr):
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    y_eq = clahe.apply(y)
    ycrcb[:, :, 0] = y_eq

    out = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    return out


def _detect_hand_landmarks_multi(img_bgr, detector):
    """
    MediaPipe를 한 번만 믿지 않고
    원본 / CLAHE / 확대 버전까지 순서대로 시도
    """
    H0, W0 = img_bgr.shape[:2]

    variants = []
    variants.append(("orig_1.0", img_bgr, 1.0))
    variants.append(("clahe_1.0", _enhance_for_mediapipe(img_bgr), 1.0))

    # 작은 이미지일수록 약간 확대해서 시도
    if min(H0, W0) < 500:
        scale = 1.4
        up = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        up_clahe = _enhance_for_mediapipe(up)
        variants.append(("orig_1.4", up, scale))
        variants.append(("clahe_1.4", up_clahe, scale))

    for name, work_bgr, scale in variants:
        work_rgb = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=work_rgb)

        result = detector.detect(mp_image)
        if result.hand_landmarks:
            pts = np.array(
                [[lm.x * work_bgr.shape[1], lm.y * work_bgr.shape[0]] for lm in result.hand_landmarks[0]],
                dtype=np.float32
            )
            # 원본 좌표계로 복원
            pts = pts / scale

            return {
                "ok": True,
                "result": result,
                "pts": pts,
                "variant": name,
                "scale": scale
            }

    return {
        "ok": False,
        "result": None,
        "pts": None,
        "variant": None,
        "scale": None
    }


# -------------------------------------------------
# Test1 방식 quad 생성
# -------------------------------------------------
def _build_test1_quad_from_pts(pts, h_scale=0.65):
    WRIST = 0
    INDEX_MCP = 5
    MIDDLE_MCP = 9
    RING_MCP = 13
    PINKY_MCP = 17

    wrist = pts[WRIST]
    index_mcp = pts[INDEX_MCP]
    pinky_mcp = pts[PINKY_MCP]

    mcp_pts = pts[[INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]]
    mcp_center = mcp_pts.mean(axis=0)

    x_axis = pinky_mcp - index_mcp
    x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-6)

    y1 = np.array([-x_axis[1], x_axis[0]], dtype=np.float32)
    y2 = -y1
    wrist_dir = wrist - mcp_center
    y_axis = y1 if np.dot(y1, wrist_dir) > np.dot(y2, wrist_dir) else y2
    y_axis = y_axis / (np.linalg.norm(y_axis) + 1e-6)

    palm_height = float(np.linalg.norm(wrist - mcp_center))
    roi_h = h_scale * palm_height

    TL = index_mcp
    TR = pinky_mcp
    BR = TR + y_axis * roi_h
    BL = TL + y_axis * roi_h

    quad = np.array([TL, TR, BR, BL], dtype=np.float32)

    meta = {
        "h_scale": h_scale,
        "palm_height": palm_height,
        "roi_h": roi_h,
        "mcp_center": mcp_center,
        "wrist": wrist,
        "method_detail": "mediapipe_test1"
    }
    return quad, meta


# -------------------------------------------------
# fallback용 손 마스크
# -------------------------------------------------
def _make_skin_mask(img_bgr):
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # classic skin range in YCrCb
    mask_ycc = cv2.inRange(ycrcb, (0, 133, 77), (255, 180, 135))

    # warm hue range
    mask_hsv1 = cv2.inRange(hsv, (0, 20, 40), (25, 255, 255))
    mask_hsv2 = cv2.inRange(hsv, (160, 20, 40), (180, 255, 255))
    mask_hsv = cv2.bitwise_or(mask_hsv1, mask_hsv2)

    # red dominance 보조
    b, g, r = cv2.split(img_bgr)
    mask_rgb = ((r > 50) & (r > g * 0.95) & (r > b * 0.95)).astype(np.uint8) * 255

    # 너무 빡세면 손이 끊길 수 있으므로 OR 섞음
    mask = cv2.bitwise_or(cv2.bitwise_and(mask_ycc, mask_hsv), mask_rgb)

    k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k1, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k2, iterations=2)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    return mask


def _largest_hand_mask(img_bgr):
    mask = _make_skin_mask(img_bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, None

    img_area = img_bgr.shape[0] * img_bgr.shape[1]
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.03:
            continue

        hull = cv2.convexHull(cnt)
        hand_mask = np.zeros(mask.shape, dtype=np.uint8)
        cv2.drawContours(hand_mask, [hull], -1, 255, -1)
        return hand_mask, hull

    return None, None


# -------------------------------------------------
# fallback ROI : contour + distance transform
# -------------------------------------------------
def _fallback_palm_roi_from_contour(img_bgr, out_size=224):
    H, W = img_bgr.shape[:2]

    hand_mask, hull = _largest_hand_mask(img_bgr)
    if hand_mask is None:
        return None

    dist = cv2.distanceTransform(hand_mask, cv2.DIST_L2, 5)
    _, max_val, _, max_loc = cv2.minMaxLoc(dist)

    if max_val < 8:
        return None

    x, y, w, h = cv2.boundingRect(hull)

    # palm center 후보
    cx, cy = max_loc
    # 살짝 아래로 내려서 palm line 쪽을 조금 더 포함
    cy = int(round(cy + 0.05 * max_val * 4.2))

    # side 길이: palm radius 기반
    side = int(round(4.2 * max_val))
    side = max(side, int(0.42 * w), int(0.28 * h))
    side = min(side, int(0.90 * max(w, h)))
    side = min(side, min(H, W) - 2)

    if side < 40:
        return None

    half = side // 2

    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(W - 1, x1 + side)
    y2 = min(H - 1, y1 + side)

    # 경계 보정
    side2 = min(x2 - x1, y2 - y1)
    x2 = x1 + side2
    y2 = y1 + side2

    if side2 < 40:
        return None

    quad = np.array([
        [x1, y1],
        [x2, y1],
        [x2, y2],
        [x1, y2]
    ], dtype=np.float32)

    roi_bgr, M = crop_quad_to_square(img_bgr, quad, out_size=out_size)

    meta = {
        "h_scale": None,
        "palm_height": None,
        "roi_h": side2,
        "mcp_center": None,
        "wrist": None,
        "method_detail": "fallback_contour_dist",
        "dist_max": float(max_val),
        "bbox_xywh": (int(x), int(y), int(w), int(h)),
        "palm_center": (int(cx), int(cy)),
        "quad_side": int(side2),
        "hand_mask": hand_mask
    }

    return {
        "quad": quad,
        "roi_bgr": roi_bgr,
        "warp_M": M,
        "meta": meta
    }


# -------------------------------------------------
# 최종 ROI 함수
# 이름은 그대로 유지해서 아래 셀들 안 깨지게 함
# -------------------------------------------------
def extract_palm_roi_test1(image_path, detector, out_size=224, h_scale=0.65):
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return {"status": "imread failed", "image_path": image_path}

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    H, W = img_rgb.shape[:2]

    # 1차: MediaPipe multi-try
    t0 = time.perf_counter()
    det_out = _detect_hand_landmarks_multi(img_bgr, detector)
    detect_ms = (time.perf_counter() - t0) * 1000.0

    if det_out["ok"]:
        pts = det_out["pts"]
        quad, meta = _build_test1_quad_from_pts(pts, h_scale=h_scale)
        roi_bgr, M = crop_quad_to_square(img_bgr, quad, out_size=out_size)

        meta["mediapipe_variant"] = det_out["variant"]
        meta["mediapipe_scale"] = det_out["scale"]

        return {
            "status": "ok",
            "image_path": image_path,
            "img_bgr": img_bgr,
            "img_rgb": img_rgb,
            "result": det_out["result"],
            "pts": pts,
            "quad": quad,
            "roi_bgr": roi_bgr,
            "warp_M": M,
            "detect_ms": detect_ms,
            "roi_method": "mediapipe",
            "meta": meta,
        }

    # 2차: fallback contour/distance transform
    fb = _fallback_palm_roi_from_contour(img_bgr, out_size=out_size)
    if fb is not None:
        return {
            "status": "ok",
            "image_path": image_path,
            "img_bgr": img_bgr,
            "img_rgb": img_rgb,
            "result": None,
            "pts": None,
            "quad": fb["quad"],
            "roi_bgr": fb["roi_bgr"],
            "warp_M": fb["warp_M"],
            "detect_ms": detect_ms,
            "roi_method": "fallback_contour",
            "meta": fb["meta"],
        }

    return {
        "status": "no hand detected",
        "image_path": image_path,
        "img_bgr": img_bgr,
        "img_rgb": img_rgb,
        "result": None,
        "detect_ms": detect_ms,
        "roi_method": "failed",
    }



import cv2
import numpy as np

# -------------------------------------------------
# 사각형 palm mask helper
# -------------------------------------------------
def _rect_inner_palm_mask(
    roi_shape,
    x_margin_ratio=0.10,
    top_ratio=0.12,
    bottom_ratio=0.88,
    blur_ksize=25
):
    h, w = roi_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    x1 = int(round(w * x_margin_ratio))
    x2 = int(round(w * (1.0 - x_margin_ratio)))
    y1 = int(round(h * top_ratio))
    y2 = int(round(h * bottom_ratio))

    x1 = np.clip(x1, 0, max(0, w - 1))
    x2 = np.clip(x2, x1 + 1, w)
    y1 = np.clip(y1, 0, max(0, h - 1))
    y2 = np.clip(y2, y1 + 1, h)

    cv2.rectangle(mask, (x1, y1), (x2 - 1, y2 - 1), 255, -1)

    if blur_ksize is not None and blur_ksize > 1:
        if blur_ksize % 2 == 0:
            blur_ksize += 1
        mask = cv2.GaussianBlur(mask, (blur_ksize, blur_ksize), 0)

    return mask


def make_inner_palm_mask(roi_shape, center_y_ratio=0.56, axis_x_ratio=0.38, axis_y_ratio=0.31):
    return _rect_inner_palm_mask(
        roi_shape,
        x_margin_ratio=0.10,
        top_ratio=0.12,
        bottom_ratio=0.88,
        blur_ksize=25
    )


def _make_inner_palm_mask_local(roi_shape, center_y_ratio=0.56, axis_x_ratio=0.38, axis_y_ratio=0.31):
    return _rect_inner_palm_mask(
        roi_shape,
        x_margin_ratio=0.10,
        top_ratio=0.12,
        bottom_ratio=0.88,
        blur_ksize=25
    )


def _remove_small_components_local(binary_img, min_area=18):
    binary01 = (binary_img > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary01, connectivity=8)

    cleaned = np.zeros_like(binary_img)
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_area:
            cleaned[labels == i] = 255
    return cleaned


def _normalize_uint8_in_mask(img_u8, mask_u8=None, low_pct=2.0, high_pct=98.0, outside_value=0):
    img_u8 = np.asarray(img_u8, dtype=np.uint8)

    if mask_u8 is None:
        mask_bool = np.ones_like(img_u8, dtype=bool)
    else:
        mask_bool = mask_u8 > 0

    vals = img_u8[mask_bool]
    vals = vals[np.isfinite(vals)]

    out = np.full_like(img_u8, outside_value, dtype=np.uint8)
    if vals.size == 0:
        return out

    lo = float(np.percentile(vals, low_pct))
    hi = float(np.percentile(vals, high_pct))
    if hi <= lo + 1e-6:
        out[mask_bool] = img_u8[mask_bool]
        return out

    scaled = (img_u8.astype(np.float32) - lo) * (255.0 / (hi - lo))
    scaled = np.clip(scaled, 0, 255).astype(np.uint8)
    out[mask_bool] = scaled[mask_bool]
    return out


def _normalize_float_to_uint8_in_mask(arr_f, mask_u8=None, low_pct=1.0, high_pct=99.0, outside_value=0):
    arr_f = np.asarray(arr_f, dtype=np.float32)

    if mask_u8 is None:
        mask_bool = np.isfinite(arr_f)
    else:
        mask_bool = (mask_u8 > 0) & np.isfinite(arr_f)

    vals = arr_f[mask_bool]
    out = np.full(arr_f.shape, outside_value, dtype=np.uint8)

    if vals.size == 0:
        return out

    lo = float(np.percentile(vals, low_pct))
    hi = float(np.percentile(vals, high_pct))

    if hi <= lo + 1e-6:
        clipped = np.clip(arr_f, 0, 255).astype(np.uint8)
        out[mask_bool] = clipped[mask_bool]
        return out

    scaled = (arr_f - lo) * (255.0 / (hi - lo))
    scaled = np.clip(scaled, 0, 255).astype(np.uint8)
    out[mask_bool] = scaled[mask_bool]
    return out


def _apply_clahe_in_mask(gray_u8, mask_u8=None, clip_limit=2.0, grid_size=(8, 8), outside_value=0):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
    eq = clahe.apply(gray_u8)

    if mask_u8 is None:
        return eq

    out = np.full_like(eq, outside_value, dtype=np.uint8)
    out[mask_u8 > 0] = eq[mask_u8 > 0]
    return out


def _homomorphic_flatten_local(gray_u8, mask_u8=None, sigma=15.0, blend=0.55, outside_value=0):
    gray_u8 = np.asarray(gray_u8, dtype=np.uint8)
    gray_f = gray_u8.astype(np.float32) + 1.0

    log_img = np.log(gray_f)
    illum = cv2.GaussianBlur(log_img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    refl = log_img - illum

    refl_u8 = _normalize_float_to_uint8_in_mask(
        refl,
        mask_u8=mask_u8,
        low_pct=1.0,
        high_pct=99.0,
        outside_value=outside_value
    )

    flat = cv2.addWeighted(gray_u8, 1.0 - blend, refl_u8, blend, 0)

    if mask_u8 is not None:
        flat = cv2.bitwise_and(flat, flat, mask=mask_u8)

    return flat, refl_u8


def _build_gabor_response_local(
    gray_u8,
    mask_u8=None,
    ksize_list=(9, 13),
    lambda_list=(6.5, 10.5),
    sigma_list=(3.0, 4.5),
    gamma_list=(0.45, 0.55),
    thetas=(0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
):
    gray_f = np.asarray(gray_u8, dtype=np.float32) / 255.0

    n_scales = min(len(ksize_list), len(lambda_list), len(sigma_list), len(gamma_list))
    if n_scales == 0:
        return np.zeros_like(gray_u8, dtype=np.uint8)

    per_scale = []
    for i in range(n_scales):
        ksize = int(ksize_list[i])
        if ksize % 2 == 0:
            ksize += 1

        lam = float(lambda_list[i])
        sigma = float(sigma_list[i])
        gamma = float(gamma_list[i])

        orient_responses = []
        for theta in thetas:
            kernel = cv2.getGaborKernel(
                (ksize, ksize),
                sigma,
                theta,
                lam,
                gamma,
                psi=0,
                ktype=cv2.CV_32F
            )
            kernel = kernel - kernel.mean()
            denom = float(np.sum(np.abs(kernel)))
            if denom > 1e-6:
                kernel = kernel / denom

            resp = cv2.filter2D(gray_f, cv2.CV_32F, kernel)
            orient_responses.append(np.abs(resp))

        scale_resp = np.max(np.stack(orient_responses, axis=0), axis=0)
        per_scale.append(scale_resp)

    gabor_f = np.mean(np.stack(per_scale, axis=0), axis=0)

    gabor_u8 = _normalize_float_to_uint8_in_mask(
        gabor_f,
        mask_u8=mask_u8,
        low_pct=2.0,
        high_pct=99.0,
        outside_value=0
    )

    if mask_u8 is not None:
        gabor_u8 = cv2.bitwise_and(gabor_u8, gabor_u8, mask=mask_u8)

    return gabor_u8


def _make_line_confidence_soft_mask_local(
    line_map_u8,
    mask_u8=None,
    percentile=65.0,
    blur_sigma=2.0,
    floor=0.18
):
    line_f = np.asarray(line_map_u8, dtype=np.float32)

    if mask_u8 is None:
        mask_bool = np.ones_like(line_map_u8, dtype=bool)
    else:
        mask_bool = mask_u8 > 0

    vals = line_f[mask_bool]
    vals = vals[vals > 0]

    if vals.size == 0:
        conf = np.zeros_like(line_f, dtype=np.float32)
    else:
        thr = float(np.percentile(vals, percentile))
        conf = (line_f - thr) / max(1.0, 255.0 - thr)
        conf = np.clip(conf, 0.0, 1.0)

    if blur_sigma is not None and blur_sigma > 0:
        conf = cv2.GaussianBlur(conf, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    conf = np.clip(floor + (1.0 - floor) * conf, 0.0, 1.0)

    if mask_u8 is not None:
        conf[~mask_bool] = 0.0

    return conf.astype(np.float32)


def _make_core_soft_mask_local(mask_u8, blur_sigma=5.0):
    mask01 = (np.asarray(mask_u8) > 0).astype(np.uint8)
    if mask01.max() == 0:
        return np.zeros(mask01.shape, dtype=np.float32)

    dist = cv2.distanceTransform(mask01, cv2.DIST_L2, 5)
    if float(dist.max()) > 1e-6:
        dist = dist / float(dist.max())

    dist = np.sqrt(np.clip(dist, 0.0, 1.0)).astype(np.float32)

    if blur_sigma is not None and blur_sigma > 0:
        dist = cv2.GaussianBlur(dist, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    return np.clip(dist, 0.0, 1.0).astype(np.float32)


def enhance_palm_lines_and_overlay(
    roi_bgr,
    channel_mode="Y",              # "Y", "L", "GRAY"
    clahe_clip=2.0,
    clahe_grid=(8, 8),
    bilateral_d=7,
    bilateral_sigma_color=35,
    bilateral_sigma_space=35,
    blackhat_ksize=13,
    soft_weight=0.32,
    binary_percentile=96.5,
    min_component_area=20,
    use_palm_mask=True,
    overlay_alpha=0.75,
    darken_strength=0.55,
    fg_norm_low=2.0,
    fg_norm_high=98.0,
    zero_outside_mask=True,
    use_homomorphic=True,
    homo_sigma=15.0,
    homo_blend=0.55,
    use_gabor=True,
    blackhat_mix_weight=0.45,
    gabor_mix_weight=0.35,
    local_mix_weight=0.20,
    line_conf_percentile=65.0,
    line_conf_blur_sigma=2.0,
    line_conf_floor=0.18,
    attention_floor=0.35,
    attention_conf_weight=0.35,
    attention_core_weight=0.30,
    preproc_norm_low=1.0,
    preproc_norm_high=99.0
):
    palm_mask = None
    if use_palm_mask:
        palm_mask = _make_inner_palm_mask_local(roi_bgr.shape)
        valid_mask = (palm_mask > 10).astype(np.uint8) * 255
    else:
        valid_mask = np.ones(roi_bgr.shape[:2], dtype=np.uint8) * 255

    mode = channel_mode.upper()
    if mode == "Y":
        base = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    elif mode == "L":
        base = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    else:
        base = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    if use_homomorphic:
        base_flat, illum_flat = _homomorphic_flatten_local(
            base,
            mask_u8=valid_mask if use_palm_mask else None,
            sigma=homo_sigma,
            blend=homo_blend,
            outside_value=0
        )
    else:
        base_flat = base.copy()
        illum_flat = base.copy()

    if use_palm_mask:
        base_norm = _normalize_uint8_in_mask(
            base_flat,
            valid_mask,
            low_pct=fg_norm_low,
            high_pct=fg_norm_high,
            outside_value=0
        )
        base_eq = _apply_clahe_in_mask(
            base_norm,
            valid_mask,
            clip_limit=clahe_clip,
            grid_size=clahe_grid,
            outside_value=0
        )
    else:
        base_norm = cv2.normalize(base_flat, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=clahe_grid)
        base_eq = clahe.apply(base_norm)

    if bilateral_d > 1:
        base_smooth = cv2.bilateralFilter(
            base_eq,
            d=bilateral_d,
            sigmaColor=bilateral_sigma_color,
            sigmaSpace=bilateral_sigma_space
        )
    else:
        base_smooth = base_eq.copy()

    if use_palm_mask and zero_outside_mask:
        base_smooth = cv2.bitwise_and(base_smooth, base_smooth, mask=valid_mask)

    if blackhat_ksize % 2 == 0:
        blackhat_ksize += 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (blackhat_ksize, blackhat_ksize))
    blackhat = cv2.morphologyEx(base_smooth, cv2.MORPH_BLACKHAT, kernel)
    blackhat_norm = _normalize_uint8_in_mask(
        blackhat,
        valid_mask if use_palm_mask else None,
        low_pct=1.0,
        high_pct=99.0,
        outside_value=0
    )

    local_bg = cv2.GaussianBlur(base_smooth, (0, 0), 3.0)
    local_contrast = cv2.absdiff(base_smooth, local_bg)
    local_contrast = _normalize_uint8_in_mask(
        local_contrast,
        valid_mask if use_palm_mask else None,
        low_pct=1.0,
        high_pct=99.0,
        outside_value=0
    )

    if use_gabor:
        gabor_response = _build_gabor_response_local(
            base_smooth,
            mask_u8=valid_mask if use_palm_mask else None
        )
    else:
        gabor_response = np.zeros_like(base_smooth, dtype=np.uint8)

    mix_b = float(max(0.0, blackhat_mix_weight))
    mix_g = float(max(0.0, gabor_mix_weight if use_gabor else 0.0))
    mix_l = float(max(0.0, local_mix_weight))
    mix_sum = mix_b + mix_g + mix_l
    if mix_sum <= 1e-8:
        mix_b, mix_g, mix_l, mix_sum = 1.0, 0.0, 0.0, 1.0

    raw_line_f = (
        mix_b * blackhat_norm.astype(np.float32) +
        mix_g * gabor_response.astype(np.float32) +
        mix_l * local_contrast.astype(np.float32)
    ) / mix_sum

    raw_line = _normalize_float_to_uint8_in_mask(
        raw_line_f,
        mask_u8=valid_mask if use_palm_mask else None,
        low_pct=1.0,
        high_pct=99.0,
        outside_value=0
    )

    line_conf_soft = _make_line_confidence_soft_mask_local(
        raw_line,
        mask_u8=valid_mask if use_palm_mask else None,
        percentile=line_conf_percentile,
        blur_sigma=line_conf_blur_sigma,
        floor=line_conf_floor
    )

    if use_palm_mask:
        core_soft = _make_core_soft_mask_local(valid_mask, blur_sigma=5.0)
    else:
        core_soft = np.ones_like(raw_line, dtype=np.float32)

    attention = (
        float(attention_floor) +
        float(attention_conf_weight) * line_conf_soft +
        float(attention_core_weight) * core_soft
    )
    attention = np.clip(attention, 0.0, 1.0).astype(np.float32)

    if use_palm_mask:
        attention[valid_mask == 0] = 0.0

    line_strength_f = raw_line.astype(np.float32) * attention
    line_strength = _normalize_float_to_uint8_in_mask(
        line_strength_f,
        mask_u8=valid_mask if use_palm_mask else None,
        low_pct=1.0,
        high_pct=99.0,
        outside_value=0
    )

    if use_palm_mask:
        line_strength = cv2.bitwise_and(line_strength, line_strength, mask=valid_mask)

    preproc_gray_f = base_smooth.astype(np.float32) + soft_weight * line_strength.astype(np.float32)
    preproc_gray = _normalize_float_to_uint8_in_mask(
        preproc_gray_f,
        mask_u8=valid_mask if use_palm_mask else None,
        low_pct=preproc_norm_low,
        high_pct=preproc_norm_high,
        outside_value=0 if zero_outside_mask else 0
    )

    if use_palm_mask and zero_outside_mask:
        preproc_gray = cv2.bitwise_and(preproc_gray, preproc_gray, mask=valid_mask)

    preproc_bgr = cv2.cvtColor(preproc_gray, cv2.COLOR_GRAY2BGR)

    valid_values = line_strength[valid_mask > 0]
    valid_values = valid_values[valid_values > 0]

    otsu_val, _ = cv2.threshold(
        line_strength, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    if len(valid_values) == 0:
        threshold_used = 255
        line_binary = np.zeros_like(line_strength)
    else:
        p_th = np.percentile(valid_values, binary_percentile)
        threshold_used = int(max(otsu_val, p_th))
        _, line_binary = cv2.threshold(line_strength, threshold_used, 255, cv2.THRESH_BINARY)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    line_binary = cv2.morphologyEx(line_binary, cv2.MORPH_OPEN, k3, iterations=1)
    line_binary = cv2.medianBlur(line_binary, 3)

    if use_palm_mask:
        line_binary = cv2.bitwise_and(line_binary, line_binary, mask=valid_mask)

    line_binary = _remove_small_components_local(line_binary, min_area=min_component_area)

    overlay_bgr = roi_bgr.copy().astype(np.float32)

    strength_norm = line_strength.astype(np.float32) / 255.0
    if palm_mask is not None:
        soft_mask = palm_mask.astype(np.float32) / 255.0
        strength_norm *= soft_mask

    final_mask = strength_norm[..., np.newaxis]

    overlay_dark = overlay_bgr * (1.0 - darken_strength * final_mask)
    overlay_bgr = roi_bgr.astype(np.float32) * (1 - overlay_alpha) + overlay_dark * overlay_alpha
    overlay_bgr = np.clip(overlay_bgr, 0, 255).astype(np.uint8)

    return {
        "base_eq": base_eq,
        "base_norm": base_norm,
        "illum_flat": illum_flat,
        "gabor_response": gabor_response,
        "line_confidence": np.clip(line_conf_soft * 255.0, 0, 255).astype(np.uint8),
        "core_soft_mask": np.clip(core_soft * 255.0, 0, 255).astype(np.uint8),
        "attention_mask": np.clip(attention * 255.0, 0, 255).astype(np.uint8),
        "line_strength_raw": raw_line,
        "line_strength": line_strength,
        "direction_coherence": preproc_gray,
        "line_binary": line_binary,
        "overlay_bgr": overlay_bgr,
        "palm_mask": palm_mask,
        "foreground_mask": valid_mask,
        "threshold_used": float(threshold_used),
        "otsu_val": float(otsu_val),
        "preproc_gray": preproc_gray,
        "preproc_bgr": preproc_bgr,
    }


# ============================================================
# UI용 wrapper: 이미지 배열(BGR) → overlay_rgb 직접 반환
# ============================================================
def _extract_roi_from_array(img_bgr, out_size=224, h_scale=0.65):
    """extract_palm_roi_test1의 배열 입력 버전"""
    if img_bgr is None:
        return None

    det_out = _detect_hand_landmarks_multi(img_bgr, detector)

    if det_out["ok"]:
        pts = det_out["pts"]
        quad, meta = _build_test1_quad_from_pts(pts, h_scale=h_scale)
        roi_bgr, M = crop_quad_to_square(img_bgr, quad, out_size=out_size)
        return {"roi_bgr": roi_bgr, "method": "mediapipe", "quad": quad}

    fb = _fallback_palm_roi_from_contour(img_bgr, out_size=out_size)
    if fb is not None:
        return {"roi_bgr": fb["roi_bgr"], "method": "fallback", "quad": fb["quad"]}

    return None


def process_rgb_to_overlay(img_bgr):
    """
    UI 진입점: 원본 BGR 이미지 → overlay_rgb (BGR) + ROI 반환
    실패 시 (None, None, error_msg)
    """
    roi_result = _extract_roi_from_array(img_bgr)
    if roi_result is None:
        return None, None, "손바닥 검출 실패 — 손바닥이 화면에 잘 보이게 다시 촬영하세요"

    roi_bgr = roi_result["roi_bgr"]
    enh = enhance_palm_lines_and_overlay(roi_bgr)
    overlay_bgr  = enh["overlay_bgr"]
    preproc_gray = enh.get("preproc_gray", cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY))

    return overlay_bgr, preproc_gray, roi_bgr, roi_result["method"]
