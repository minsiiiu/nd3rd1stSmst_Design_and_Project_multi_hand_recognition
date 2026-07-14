# ============================================================
# config.py
# 경로 설정 파일 - 팀원은 이 파일만 수정하면 됩니다
# ============================================================
import os

# ── 모델 파일 경로 ──────────────────────────────────────────
# 학습 완료된 멀티모달 모델 (.pth 파일)
# best_open_elasticface.pth (EER 5.42%, AUC 0.990, Open-set)
# 체크포인트 파일은 저장소에 포함되어 있지 않으므로, 환경변수로 로컬 경로를 지정하세요.
MODEL_PATH = os.environ.get("TOUCHFREE_MODEL_PATH", "./models/best_open_elasticface.pth")

# ── 데이터셋 경로 ─────────────────────────────────────────────
# RGB overlay_rgb 폴더 (서브폴더 구조: 001/, 002/, ...)
RGB_DATASET_DIR = os.environ.get("TOUCHFREE_RGB_DIR", "./data/overlay_rgb")

# NIR Frangi 전처리 완료 폴더 (flat 구조: 001O_VL01.png ...)
NIR_DATASET_DIR = os.environ.get("TOUCHFREE_NIR_DIR", "./data/nir_frangi_final")

# ── 등록 DB 저장 경로 ──────────────────────────────────────────
# 등록(Enrollment)한 사용자 정보가 저장되는 파일
ENROLL_DB_PATH = "enroll_db.pkl"

# ── 판별 임계값 ──────────────────────────────────────────────
# cosine similarity 이 값 이상이면 같은 사람으로 판단 (0~1)
THRESHOLD = 0.45

