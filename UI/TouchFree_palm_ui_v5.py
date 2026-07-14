# ============================================================
# TouchFree_palm_ui_v5.py
# RGB / RGB+NIR 멀티모달 생체인식 UI (Gradio)
#
# [탭 1: RGB 모드]
#   - 데이터셋 자동 등록: overlay_rgb 폴더 전체 → enroll_db 일괄 등록
#   - 개별 등록: 웹캠/파일 + 이름 입력
#   - 판별: 웹캠/파일 → 등록 DB와 비교 → 결과 오버레이
#
# [탭 2: RGB+NIR 모드 - 데이터셋]
#   - 번호 입력 → RGB/NIR raw 표시
#   - 판별 → 결과 오버레이
# ============================================================

import os, sys, math, pickle, shutil, time, subprocess, re
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

import gradio as gr

from palm_preprocessing import process_rgb_to_overlay

# ============================================================
# 경로 설정
# - 현재 .py 파일이 있는 UI 폴더를 기준으로 자동 탐색
# - 예전 ui_last_final 폴더가 남아 있으면 마지막 후보로 사용
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
LEGACY_ROOT = Path.home() / "Desktop" / "ui_last_final"

def first_existing(*candidates):
    """후보 중 실제로 존재하는 첫 경로를 반환. 없으면 첫 후보를 반환."""
    paths = [Path(p) for p in candidates]
    for path in paths:
        if path.exists():
            return path
    return paths[0]

MODEL_PATH = first_existing(
    BASE_DIR / "best_open_elasticface.pth",
    PROJECT_ROOT / "best_open_elasticface.pth",
    LEGACY_ROOT / "UI" / "best_open_elasticface.pth",
)

RGB_MODEL_PATH = first_existing(
    BASE_DIR / "openset_model_seed3.pt",
    PROJECT_ROOT / "openset_model_seed3.pt",
    LEGACY_ROOT / "UI" / "openset_model_seed3.pt",
)

RGB_DATASET_DIR = first_existing(
    PROJECT_ROOT / "exported_palm_dataset_test1" / "overlay_rgb",
    BASE_DIR / "exported_palm_dataset_test1" / "overlay_rgb",
    LEGACY_ROOT / "exported_palm_dataset_test1" / "overlay_rgb",
)

RGB_PREPROC_DIR = first_existing(
    PROJECT_ROOT / "exported_palm_dataset_test1" / "preproc_gray",
    BASE_DIR / "exported_palm_dataset_test1" / "preproc_gray",
    LEGACY_ROOT / "exported_palm_dataset_test1" / "preproc_gray",
)

NIR_DATASET_DIR = first_existing(
    PROJECT_ROOT / "DB_Vein_frangi_final_nosupport_patched_minfix" / "final",
    BASE_DIR / "DB_Vein_frangi_final_nosupport_patched_minfix" / "final",
    LEGACY_ROOT / "DB_Vein_frangi_final_nosupport_patched_minfix" / "final",
)

ENROLL_DB_PATH = BASE_DIR / "enroll_db.pkl"
RGB_THRESHOLD = 0.60
MULTI_THRESHOLD = 0.80
AUTO_ENROLL_SAMPLES = 3
IMG_SIZE = 224
EMBED_DIM = 512
EXTS = (".png", ".jpg", ".jpeg", ".bmp")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATASET_ROOT = RGB_DATASET_DIR.parent
REGISTERED_USERS_DIR = DATASET_ROOT / "registered_users"

print(f"[실행 장치] {device}")
print(f"[RGB 모델] {RGB_MODEL_PATH}")
print(f"[RGB 데이터셋] {RGB_DATASET_DIR}")
print(f"[RGB 전처리] {RGB_PREPROC_DIR}")
print(f"[NIR 데이터셋] {NIR_DATASET_DIR}")

# ── 모델 정의 ──────────────────────────────────────────────
class DualStreamResNet18(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()
        rgb_base        = models.resnet18(weights=None)
        self.rgb_stream = nn.Sequential(*list(rgb_base.children())[:-1])
        nir_base        = models.resnet18(weights=None)
        nir_base.conv1  = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.nir_stream = nn.Sequential(*list(nir_base.children())[:-1])
        self.fusion = nn.Sequential(
            nn.Linear(512*2, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )
    def forward(self, rgb, nir):
        r = self.rgb_stream(rgb).flatten(1)
        n = self.nir_stream(nir).flatten(1)
        return self.fusion(torch.cat([r, n], 1))
    def get_embedding(self, rgb, nir):
        return F.normalize(self.forward(rgb, nir), p=2, dim=1)
    def get_rgb_embedding(self, rgb):
        r = self.rgb_stream(rgb).flatten(1)
        return F.normalize(r, p=2, dim=1)

# ── RGB 전용 모델 정의 ──────────────────────────────────────
# 학습 노트북 구조와 동일하게 유지
class RGBResNet18(nn.Module):
    def __init__(self, embed_dim=256, num_classes=69, dropout=0.10, bnneck_use_bias=False):
        super().__init__()
        base = models.resnet18(weights=None)
        base.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        base.fc = nn.Identity()
        self.backbone = base
        self.fc_embed = nn.Sequential(
            nn.Linear(512, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.bnneck = nn.BatchNorm1d(embed_dim)
        if not bnneck_use_bias:
            self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(embed_dim, num_classes, bias=False)

    def get_embedding(self, x):
        feat = self.backbone(x)
        feat = self.fc_embed(feat)
        feat = self.bnneck(feat)
        return F.normalize(feat, p=2, dim=1)

def load_torch_checkpoint(path):
    """PyTorch 버전 차이를 고려한 체크포인트 로더."""
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)

# ── 멀티모달 모델 로딩 (Tab 2 전용)
# 파일이 없으면 RGB 탭은 정상 실행하고, 멀티모달 탭만 비활성 처리
model = None
multi_model_error = ""
if MODEL_PATH.exists():
    try:
        print("멀티모달 모델 로딩 중...")
        model = DualStreamResNet18(EMBED_DIM).to(device)
        ckpt = load_torch_checkpoint(MODEL_PATH)
        model.load_state_dict(ckpt["model"])
        model.eval()
        print(f"멀티모달 모델 로드 완료 (epoch {ckpt.get('epoch', '?')})")
    except Exception as e:
        model = None
        multi_model_error = f"{type(e).__name__}: {e}"
        print(f"[경고] 멀티모달 모델 로드 실패: {multi_model_error}")
else:
    multi_model_error = f"모델 파일 없음: {MODEL_PATH}"
    print(f"[경고] {multi_model_error}")

# ── RGB 전용 모델 로딩 (Tab 1 전용)
if not RGB_MODEL_PATH.exists():
    raise FileNotFoundError(
        "RGB 모델 파일을 찾을 수 없습니다.\n"
        f"확인 경로: {RGB_MODEL_PATH}\n"
        "openset_model_seed3.pt를 TouchFree_palm_ui_v5.py와 같은 UI 폴더에 넣으세요."
    )

print("RGB 모델 로딩 중...")
rgb_ckpt = load_torch_checkpoint(RGB_MODEL_PATH)
rgb_num_classes = len(rgb_ckpt.get("class_names", [])) or 69
rgb_embed_dim = int(rgb_ckpt.get("embed_dim", 256))
rgb_model = RGBResNet18(
    embed_dim=rgb_embed_dim,
    num_classes=rgb_num_classes
).to(device)
missing, unexpected = rgb_model.load_state_dict(
    rgb_ckpt["model_state_dict"],
    strict=True
)
rgb_model.eval()
print(f"RGB 모델 로드 완료: classes={rgb_num_classes}, embed_dim={rgb_embed_dim}")
if missing:
    print(f"  missing keys : {missing}")
if unexpected:
    print(f"  unexpected   : {unexpected}")

# ── Transform ───────────────────────────────────────────────
rgb_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])
nir_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5],[0.5]),
])
# RGB 전용 모델 transform (preproc_gray 입력용 — 이미 grayscale)
rgb_gray_tf = transforms.Compose([
    transforms.Grayscale(1),   # overlay_rgb 직접 입력 시 fallback
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5],[0.5]),
])
# preproc_gray (np.ndarray grayscale) → tensor
rgb_preproc_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5],[0.5]),
])

# ── 등록 DB ─────────────────────────────────────────────────
def load_db():
    if ENROLL_DB_PATH.exists():
        with ENROLL_DB_PATH.open("rb") as f:
            return pickle.load(f)
    return {}

def save_db(db):
    ENROLL_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ENROLL_DB_PATH.open("wb") as f:
        pickle.dump(db, f)

enroll_db = load_db()

def ensure_registered_dir():
    REGISTERED_USERS_DIR.mkdir(parents=True, exist_ok=True)

def safe_user_name(name):
    name = str(name).strip()
    name = re.sub(r'[<>:"/\\|?*]+', '_', name)
    name = name.strip().strip('.')
    return name or "user"

def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    """Windows 한글 경로에서도 안정적으로 이미지를 읽음."""
    path = Path(path)
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None

def imwrite_unicode(path, img):
    """
    Windows에서 cv2.imwrite는 한글 경로에서 실패할 수 있음.
    imencode + tofile 방식으로 저장하면 한글 폴더명도 안정적으로 저장됨.
    """
    path = Path(path)
    ext = path.suffix if path.suffix else ".png"
    ok, encoded = cv2.imencode(ext, img)
    if not ok:
        return False
    encoded.tofile(str(path))
    return path.exists() and path.stat().st_size > 0

def save_registered_sample(key, image_rgb, overlay_bgr, preproc_gray):
    """새 등록자의 원본/전처리 이미지를 exported_palm_dataset_test1/registered_users 아래에 저장"""
    ensure_registered_dir()
    user_dir = REGISTERED_USERS_DIR / safe_user_name(key)
    raw_dir = user_dir / "raw"
    overlay_dir = user_dir / "overlay"
    preproc_dir = user_dir / "preproc_gray"
    raw_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    preproc_dir.mkdir(parents=True, exist_ok=True)

    ts = time.strftime("%Y%m%d_%H%M%S")
    idx = len(list(raw_dir.glob("*.png"))) + 1
    stem = f"{safe_user_name(key)}_{ts}_{idx:03d}"

    raw_path = raw_dir / f"{stem}_raw.png"
    overlay_path = overlay_dir / f"{stem}_overlay.png"
    preproc_path = preproc_dir / f"{stem}_preproc.png"

    raw_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    saved = {
        "raw": imwrite_unicode(raw_path, raw_bgr),
        "overlay": imwrite_unicode(overlay_path, overlay_bgr),
        "preproc_gray": imwrite_unicode(preproc_path, preproc_gray),
    }

    if not all(saved.values()):
        failed = [k for k, v in saved.items() if not v]
        raise RuntimeError(f"등록 이미지 저장 실패: {', '.join(failed)}")

    return str(user_dir)

def open_dataset_folder():
    ensure_registered_dir()
    try:
        if os.name == "nt":
            os.startfile(str(DATASET_ROOT))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(DATASET_ROOT)])
        else:
            subprocess.Popen(["xdg-open", str(DATASET_ROOT)])
        return f"데이터셋 폴더 열기: {DATASET_ROOT}"
    except Exception as e:
        return f"폴더 열기 실패: {e}"

def clear_registered_folder():
    if REGISTERED_USERS_DIR.exists():
        shutil.rmtree(REGISTERED_USERS_DIR, ignore_errors=True)
    ensure_registered_dir()

def normalize_gradio_image(image):
    """Gradio numpy 입력을 uint8 RGB 형식으로 정규화."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGBA2RGB)

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
            arr = arr * 255.0
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr

def preprocess_rgb_input(image):
    """
    원본 손바닥 사진만 정식 전처리.
    손 랜드마크/ROI 검출 실패 시 단순 grayscale로 강행하지 않고 실패 처리한다.
    """
    image_rgb = normalize_gradio_image(image)
    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    try:
        overlay, preproc_gray, roi, method = process_rgb_to_overlay(img_bgr)
    except Exception as e:
        print(f"[전처리 실패] {type(e).__name__}: {e}")
        return None, None, "hand_detection_failed"

    if overlay is None or preproc_gray is None:
        print("[전처리 실패] overlay 또는 preproc_gray가 None입니다.")
        return None, None, "hand_detection_failed"

    if preproc_gray.ndim == 3:
        preproc_gray = cv2.cvtColor(preproc_gray, cv2.COLOR_BGR2GRAY)

    preproc_gray = np.clip(preproc_gray, 0, 255).astype(np.uint8)
    return overlay, preproc_gray, str(method)

# ── 임베딩 함수 ──────────────────────────────────────────────
@torch.no_grad()
def preproc_to_emb(preproc_gray):
    """preproc_gray (np.ndarray uint8 grayscale) → RGB 모델 임베딩"""
    pil = Image.fromarray(preproc_gray)
    t   = rgb_preproc_tf(pil).unsqueeze(0).to(device)
    return rgb_model.get_embedding(t).cpu().numpy()[0]

@torch.no_grad()
def overlay_to_rgb_emb(overlay_bgr):
    """fallback: overlay_bgr → grayscale → 임베딩 (preproc_gray 없을 때)"""
    pil = Image.fromarray(cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB))
    t   = rgb_gray_tf(pil).unsqueeze(0).to(device)
    return rgb_model.get_embedding(t).cpu().numpy()[0]

@torch.no_grad()
def dual_emb(rgb_bgr, nir_gray):
    """RGB(BGR) + NIR(gray) → 멀티모달 임베딩"""
    if model is None:
        raise RuntimeError(multi_model_error or "멀티모달 모델이 로드되지 않았습니다.")
    rgb_t = rgb_tf(Image.fromarray(cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
    nir_t = nir_tf(Image.fromarray(nir_gray)).unsqueeze(0).to(device)
    return model.get_embedding(rgb_t, nir_t).cpu().numpy()[0]

def cosine_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a)*np.linalg.norm(b) + 1e-8))

def is_dataset_id(name):
    return isinstance(name, str) and name.isdigit() and 1 <= int(name) <= 98

def get_manual_user_keys():
    return sorted([k for k in enroll_db.keys() if not is_dataset_id(k)])

def get_manual_user_display_map():
    # 등록현황에서는 사용자가 입력한 이름/ID를 그대로 보여줌
    return {k: k for k in get_manual_user_keys()}

def display_name(name):
    return str(name) if name is not None else ""

# ── 결과 오버레이 그리기 ────────────────────────────────────
def put_text_with_outline(img, text, pos, font, scale, color, thickness, outline_color=(0,0,0), outline=2):
    """텍스트 외곽선(검정) 먼저 그려서 가독성 향상"""
    cv2.putText(img, text, pos, font, scale, outline_color, thickness + outline, cv2.LINE_AA)
    cv2.putText(img, text, pos, font, scale, color,         thickness,           cv2.LINE_AA)

def draw_result(img_bgr, label, score, accepted, status_text=None):
    img    = img_bgr.copy()
    h, w   = img.shape[:2]
    scale  = max(w, h) / 400.0

    GREEN  = (34, 197, 94)
    RED    = (239, 68, 68)
    WHITE  = (255, 255, 255)
    color  = GREEN if accepted else RED

    # 외곽 테두리
    bw = max(4, int(8 * scale))
    cv2.rectangle(img, (2, 2), (w-2, h-2), WHITE, max(2, bw//3))
    cv2.rectangle(img, (2, 2), (w-2, h-2), color, bw)

    # 상단 결과 배너만 표시
    # OpenCV putText는 한글을 지원하지 않아 등록자 이름은 오버레이에 표시하지 않음
    banner_h = max(36, int(44 * scale))
    overlay  = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), color, -1)
    img = cv2.addWeighted(overlay, 0.85, img, 0.15, 0)

    status = status_text or ("REGISTERED" if accepted else "REJECTED")
    put_text_with_outline(img, status,
                          (10, int(banner_h * 0.72)),
                          cv2.FONT_HERSHEY_DUPLEX,
                          max(0.55, 0.7 * scale), WHITE, max(1, int(2*scale)))

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def _db_summary():
    if not enroll_db:
        return "등록된 사용자 없음"

    total_people = len(enroll_db)
    total_embs = sum(len(v) for v in enroll_db.values())
    lines = [f"등록 인원: {total_people}명 / 총 임베딩: {total_embs}개"]

    dataset_keys = sorted([k for k in enroll_db.keys() if is_dataset_id(k)], key=lambda x: int(x))
    if dataset_keys:
        lines.append(f"  · 1-98명: {len(dataset_keys)}명")

    for key in get_manual_user_keys():
        lines.append(f"  · {key}: {len(enroll_db[key])}장")

    return "\n".join(lines)

# ── 최고 유사도 찾기 ─────────────────────────────────────────
def find_best(query_emb):
    best_name, best_score = None, -1.0
    for name, emb_list in enroll_db.items():
        if len(emb_list) == 0:
            continue
        embs = np.stack(emb_list).astype(np.float32)
        proto = embs.mean(axis=0)
        proto = proto / (np.linalg.norm(proto) + 1e-12)
        s = cosine_sim(query_emb, proto)
        if s > best_score:
            best_score, best_name = s, name
    return best_name, best_score

# ============================================================
# 탭 1: RGB 모드 콜백
# ============================================================

def dataset_enroll_all():
    """
    기존 데이터셋 1~98명을 정식 preproc_gray 이미지로 자동 등록.
    등록과 판별의 입력 형식을 맞추기 위해 overlay 단순 grayscale fallback은 사용하지 않는다.
    """
    root = Path(RGB_DATASET_DIR)
    preproc_root = Path(RGB_PREPROC_DIR)

    if not root.exists():
        return f"RGB 데이터셋 폴더 없음: {root}", _db_summary()
    if not preproc_root.exists():
        return f"전처리 데이터 폴더 없음: {preproc_root}", _db_summary()

    enrolled, failed = 0, 0
    failed_ids = []

    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue

        pid = folder.name
        if not is_dataset_id(pid):
            continue

        preproc_folder = preproc_root / pid
        if not preproc_folder.is_dir():
            failed += 1
            failed_ids.append(pid)
            continue

        preproc_imgs = sorted(
            p for p in preproc_folder.iterdir()
            if p.suffix.lower() in EXTS
        )[:AUTO_ENROLL_SAMPLES]

        if not preproc_imgs:
            failed += 1
            failed_ids.append(pid)
            continue

        emb_list = []
        for img_path in preproc_imgs:
            gray = imread_unicode(img_path, cv2.IMREAD_GRAYSCALE)
            if gray is None:
                continue
            try:
                emb_list.append(preproc_to_emb(gray))
            except Exception as e:
                print(f"[자동등록 실패] ID={pid}, 파일={img_path.name}: {e}")

        if not emb_list:
            failed += 1
            failed_ids.append(pid)
            continue

        enroll_db[pid] = emb_list
        enrolled += 1

    ensure_registered_dir()
    save_db(enroll_db)

    msg = (
        f"자동 등록 완료: {enrolled}명 성공 / {failed}명 실패 "
        f"(1인당 최대 {AUTO_ENROLL_SAMPLES}장)"
    )
    if failed_ids:
        msg += f"\n실패 ID: {', '.join(failed_ids)}"

    return msg, _db_summary()


def rgb_identify(image):
    """판별: 원본 손바닥 이미지 → 정식 전처리 → 등록 DB 비교"""
    if image is None:
        return (
            "이미지를 먼저 촬영/업로드하세요.",
            None,
            None,
            gr.update(visible=False),
            None,
            "",
        )

    if not enroll_db:
        return (
            "등록된 사용자가 없습니다. 먼저 데이터셋 자동 등록을 실행하세요.",
            None,
            None,
            gr.update(visible=False),
            None,
            "",
        )

    image_rgb = normalize_gradio_image(image)
    overlay, preproc_gray, method = preprocess_rgb_input(image_rgb)

    if overlay is None or preproc_gray is None:
        original_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        result = draw_result(
            original_bgr,
            None,
            0.0,
            False,
            status_text="NO HAND",
        )
        return (
            "손바닥 감지 실패: 손 전체와 손가락 사이가 보이는 원본 사진을 사용하세요.",
            result,
            None,
            gr.update(visible=False),
            None,
            "",
        )

    query_emb = preproc_to_emb(preproc_gray)
    best_name, best_score = find_best(query_emb)
    accepted = best_name is not None and best_score >= RGB_THRESHOLD

    print(
        f"[판별 DEBUG] method={method}, best_name={best_name}, "
        f"score={best_score:.4f}, threshold={RGB_THRESHOLD:.4f}, "
        f"accepted={accepted}"
    )

    result = draw_result(overlay, best_name, best_score, accepted)
    preproc_preview = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    if accepted:
        verdict = f"등록자 판단: {display_name(best_name)}"
        return (
            verdict,
            result,
            preproc_preview,
            gr.update(visible=False),
            None,
            "",
        )

    pending = {
        "image_rgb": image_rgb,
        "overlay_bgr": overlay,
        "preproc_gray": preproc_gray,
    }
    return (
        "미등록자 판단",
        result,
        preproc_preview,
        gr.update(visible=True),
        pending,
        "새로 등록하시겠습니까?",
    )


def register_pending_user(name, pending):
    """미등록자 판단 후, 현재 판별 이미지를 새 사용자로 등록"""
    if pending is None:
        return "등록할 이미지가 없습니다.", _db_summary(), gr.update(visible=False), None, gr.update(value="")
    if not name or str(name).strip() == "":
        return "이름 또는 ID를 입력하세요.", _db_summary(), gr.update(visible=True), pending, gr.update()

    key = str(name).strip()
    emb = preproc_to_emb(pending["preproc_gray"])
    enroll_db.setdefault(key, []).append(emb)
    save_db(enroll_db)
    try:
        saved_dir = save_registered_sample(key, pending["image_rgb"], pending["overlay_bgr"], pending["preproc_gray"])
    except Exception as e:
        return f"DB 등록은 완료됐지만 이미지 저장 실패: {e}", _db_summary(), gr.update(visible=True), pending, gr.update()

    return f"'{key}' 등록 완료 / 저장 위치: {saved_dir}", _db_summary(), gr.update(visible=False), None, gr.update(value="")


def cancel_pending_register():
    return gr.update(visible=False), "등록 취소", None, gr.update(value="")


def reset_db():
    """DB 초기화 + 새 등록자 폴더만 비우기. 기존 1~98 데이터셋은 삭제하지 않음."""
    enroll_db.clear()
    save_db(enroll_db)
    clear_registered_folder()
    return "초기화 완료", _db_summary()

# ============================================================
# 탭 2: RGB+NIR 콜백
# ============================================================
def get_person_images(pid):
    """특정 사람의 RGB 이미지 목록 반환"""
    pid3       = str(pid).zfill(3)
    rgb_folder = Path(RGB_DATASET_DIR) / pid3
    if not rgb_folder.is_dir():
        return []
    return sorted([p for p in rgb_folder.iterdir() if p.suffix.lower() in EXTS])

def get_all_nir_by_pid(pid):
    """특정 사람의 NIR 이미지 목록 반환 (flat 구조)"""
    pid3 = str(pid).zfill(3)
    return sorted([p for p in Path(NIR_DATASET_DIR).rglob("*")
                   if p.suffix.lower() in EXTS and p.stem[:3] == pid3])

def create_nir_rgb_blend(rgb_bgr, nir_gray):
    """
    RGB + NIR 시각적 오버레이
    NIR 정맥 패턴을 청록 계열로 색칠해 RGB 위에 blend
    """
    h, w      = rgb_bgr.shape[:2]
    nir_r     = cv2.resize(nir_gray, (w, h))
    nir_color = cv2.applyColorMap(nir_r, cv2.COLORMAP_COOL)
    _, mask   = cv2.threshold(nir_r, 30, 255, cv2.THRESH_BINARY)
    mask3     = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
    blend     = (rgb_bgr.astype(np.float32) * (1 - 0.5*mask3) +
                 nir_color.astype(np.float32) * 0.5*mask3)
    return np.clip(blend, 0, 255).astype(np.uint8)

def nir_load(pid):
    rg_imgs = get_person_images(pid)
    ni_imgs = get_all_nir_by_pid(pid)
    pid3    = str(pid).zfill(3)
    if not rg_imgs or not ni_imgs:
        miss = ([] + (["RGB"] if not rg_imgs else []) + (["NIR"] if not ni_imgs else []))
        return None, None, None, f"데이터 없음: {', '.join(miss)} (번호 {pid})"
    rgb_img  = cv2.cvtColor(imread_unicode(rg_imgs[0]), cv2.COLOR_BGR2RGB)
    nir_gray = imread_unicode(ni_imgs[0], cv2.IMREAD_GRAYSCALE)
    blend    = cv2.cvtColor(
                   create_nir_rgb_blend(imread_unicode(rg_imgs[0]), nir_gray),
                   cv2.COLOR_BGR2RGB)
    return rgb_img, nir_gray, blend, f"번호 {pid3} 로드 완료"

def draw_rank_overlay(img_bgr, rank, pid):
    """RGB+NIR Top-3 표시용 오버레이. OpenCV 한글 깨짐 방지를 위해 영문/숫자만 사용."""
    img = img_bgr.copy()
    h, w = img.shape[:2]
    scale = max(w, h) / 400.0
    GREEN = (34, 197, 94)
    BLUE = (59, 130, 246)
    BLACK = (0, 0, 0)
    WHITE = (255, 255, 255)
    color = GREEN if rank == 1 else BLUE

    bw = max(4, int(7 * scale))
    cv2.rectangle(img, (2, 2), (w-2, h-2), WHITE, max(2, bw//3))
    cv2.rectangle(img, (2, 2), (w-2, h-2), color, bw)

    banner_h = max(34, int(42 * scale))
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), color, -1)
    img = cv2.addWeighted(overlay, 0.85, img, 0.15, 0)
    put_text_with_outline(img, f"TOP {rank}", (10, int(banner_h * 0.72)),
                          cv2.FONT_HERSHEY_DUPLEX, max(0.55, 0.7 * scale),
                          WHITE, max(1, int(2*scale)))

    info_h = max(42, int(52 * scale))
    overlay2 = img.copy()
    cv2.rectangle(overlay2, (0, h-info_h), (w, h), BLACK, -1)
    img = cv2.addWeighted(overlay2, 0.72, img, 0.28, 0)
    put_text_with_outline(img, f"ID {pid}", (12, h-info_h + int(info_h * 0.68)),
                          cv2.FONT_HERSHEY_DUPLEX, max(0.55, 0.72 * scale),
                          WHITE, max(1, int(2*scale)))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def nir_identify(pid):
    """RGB+NIR 판별: Top-3 후보 이미지를 Gallery로 반환"""
    if model is None:
        return f"멀티모달 모델 사용 불가: {multi_model_error}", []

    pid3 = str(pid).zfill(3)
    rg_imgs = get_person_images(pid)
    ni_imgs = get_all_nir_by_pid(pid)
    if len(rg_imgs) < 2 or len(ni_imgs) < 2:
        return f"번호 {pid3} 이미지 부족", []

    q_rgb = imread_unicode(rg_imgs[1])
    q_nir = imread_unicode(ni_imgs[1], cv2.IMREAD_GRAYSCALE)
    query_emb = dual_emb(q_rgb, q_nir)

    scores = []
    rgb_root = Path(RGB_DATASET_DIR)
    for folder in sorted(rgb_root.iterdir()):
        if not folder.is_dir() or not is_dataset_id(folder.name):
            continue
        gpid = folder.name
        gi_rgb = get_person_images(int(gpid))
        gi_nir = get_all_nir_by_pid(int(gpid))
        if not gi_rgb or not gi_nir:
            continue

        g_rgb = imread_unicode(gi_rgb[0])
        g_nir = imread_unicode(gi_nir[0], cv2.IMREAD_GRAYSCALE)
        if g_rgb is None or g_nir is None:
            continue

        s = cosine_sim(query_emb, dual_emb(g_rgb, g_nir))
        scores.append((gpid, s, g_rgb, g_nir))

    if not scores:
        return f"번호 {pid3} 비교 대상 없음", []

    scores.sort(key=lambda x: x[1], reverse=True)
    top3 = scores[:3]
    best_pid = top3[0][0]
    correct = (best_pid == pid3)
    verdict = f"입력 {pid3} → 매칭 {best_pid} / {'일치' if correct else '불일치'}"

    gallery_items = []
    for rank, (gpid, score, g_rgb, g_nir) in enumerate(top3, start=1):
        blend = create_nir_rgb_blend(g_rgb, g_nir)
        overlay = draw_rank_overlay(blend, rank, gpid)
        gallery_items.append((overlay, f"{rank}위: {gpid}"))

    return verdict, gallery_items


def nir_identify_with_load(pid):
    rgb_img, nir_gray, blend, load_msg = nir_load(pid)
    if rgb_img is None or nir_gray is None or blend is None:
        return rgb_img, nir_gray, blend, load_msg, []
    verdict, gallery_items = nir_identify(pid)
    return rgb_img, nir_gray, blend, verdict, gallery_items

# ============================================================
# Gradio UI
# ============================================================
with gr.Blocks(title="TouchFree", theme=gr.themes.Default()) as demo:
    gr.Markdown("# 🖐 TouchFree\nRGB(손금) + NIR(정맥) 기반 비접촉 사용자 인증")

    pending_register_state = gr.State(None)

    # ── 탭 1: RGB 모드 ──────────────────────────────────────
    with gr.Tab("RGB 모드 (웹캠/파일)"):
        with gr.Group():
            gr.Markdown("### 📂 데이터셋 관리")
            gr.Markdown("데이터셋 자동 등록은 기존 1~98명 데이터를 불러오고, 새 등록자는 별도 폴더에 저장합니다.")
            with gr.Row():
                auto_btn = gr.Button("🚀 데이터셋 전체 자동 등록", variant="primary", size="lg")
                reset_btn = gr.Button("🗑 DB 초기화", variant="secondary")
                folder_btn = gr.Button("📁 데이터셋 폴더 확인", variant="secondary")
            auto_msg = gr.Textbox(label="등록 결과", interactive=False)

        gr.Markdown("---")

        with gr.Group():
            gr.Markdown("### 🔍 판별")
            gr.Markdown("원본 손바닥 사진을 사용하세요. 전처리 이미지·손이 아닌 이미지는 판별하지 않습니다.")
            with gr.Row():
                with gr.Column(scale=1):
                    id_input = gr.Image(sources=["webcam", "upload"], type="numpy",
                                        label="판별할 손바닥 이미지", height=430)
                    id_btn = gr.Button("판별하기", variant="primary", size="lg")
                    id_msg = gr.Textbox(label="판별 결과", interactive=False)
                with gr.Column(scale=1):
                    id_result = gr.Image(label="결과 오버레이", interactive=False, height=430)

        with gr.Group(visible=False) as register_panel:
            gr.Markdown("### 새로 등록하시겠습니까?")
            register_msg = gr.Textbox(label="등록 상태", interactive=False)
            register_name = gr.Textbox(label="이름 또는 ID")
            with gr.Row():
                register_yes_btn = gr.Button("예, 등록", variant="primary")
                register_no_btn = gr.Button("아니오", variant="secondary")

        with gr.Row():
            preprocess_view = gr.Image(label="전처리 결과", interactive=False, height=280)
            db_view = gr.Textbox(label="📋 등록 현황", value=_db_summary(), interactive=False, lines=10)

        auto_btn.click(dataset_enroll_all, [], [auto_msg, db_view])
        reset_btn.click(reset_db, [], [auto_msg, db_view])
        folder_btn.click(open_dataset_folder, [], [auto_msg])
        id_btn.click(rgb_identify, [id_input],
                     [id_msg, id_result, preprocess_view, register_panel, pending_register_state, register_msg])
        register_yes_btn.click(register_pending_user, [register_name, pending_register_state],
                               [register_msg, db_view, register_panel, pending_register_state, register_name])
        register_no_btn.click(cancel_pending_register, [],
                              [register_panel, register_msg, pending_register_state, register_name])

    # ── 탭 2: RGB+NIR 모드 ──────────────────────────────────
    with gr.Tab("RGB+NIR 모드 (데이터셋)"):
        gr.Markdown("### NIR 전용 카메라가 없어 데이터셋 번호로 테스트합니다")
        if model is None:
            gr.Markdown(f"⚠️ 멀티모달 모델 사용 불가: `{multi_model_error}`")
        gr.Markdown("판별 시 Gallery는 1번째 이미지, Query는 2번째 이미지를 사용합니다")
        with gr.Row():
            ds_num = gr.Number(label="데이터셋 번호 (예: 1, 5, 23)", value=1, precision=0)
            load_btn = gr.Button("📁 데이터 불러오기")
            nir_btn = gr.Button("🔍 판별하기", variant="primary")
        with gr.Row():
            ds_rgb = gr.Image(label="RGB raw (overlay_rgb)", interactive=False)
            ds_nir = gr.Image(label="NIR raw (Frangi 전처리)", interactive=False)
            ds_blend = gr.Image(label="RGB+NIR 오버레이 미리보기", interactive=False)
        ds_msg = gr.Textbox(label="상태", interactive=False)
        nir_gallery = gr.Gallery(label="판별 결과 Top-3", columns=3, rows=1, height=1000)

        load_btn.click(nir_load, [ds_num], [ds_rgb, ds_nir, ds_blend, ds_msg])
        nir_btn.click(nir_identify_with_load, [ds_num], [ds_rgb, ds_nir, ds_blend, ds_msg, nir_gallery])

if __name__ == "__main__":
    demo.launch(inbrowser=True, show_error=True)
