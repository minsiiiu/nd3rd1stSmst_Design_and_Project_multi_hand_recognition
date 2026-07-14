# TouchFree - 멀티모달 손바닥 생체인식 시스템

## 개요
3학년 1학기 캡스톤 설계 프로젝트. 손바닥 정맥(NIR) + 손금(RGB) 멀티모달 생체인식
시스템으로, Lap-corps 연구(단일모달 NIR)를 기반으로 확장했습니다.

- **평가 방식**: Open-set / Subject-disjoint (학습에 없던 인물로 테스트)
- **최종 성능**: EER 5.42%, AUC 0.990

## Lap-corps와의 관계
본 프로젝트는 랩실 연구 프로젝트인 [Lap-corps](https://github.com/minsiiiu/Lap-corps_NIR_Vein)에서
구현한 단일모달(NIR) ROI-전처리-ResNet18 파이프라인을 기반으로,
- 팀원이 개발한 RGB(손금) 인식 모듈과 결합해 **멀티모달**로 확장
- ArcFace에 더해 **ElasticFace** 손실 함수 도입
- 평가 방식을 **세션 단위 분할 → Open-set(Subject-disjoint) 평가**로 변경
- Windows 데스크톱 **UI** 추가

## 담당 파트
- **본인 담당**: NIR(정맥) 인식 파이프라인, 멀티모달 융합 모델(Dual-Stream ResNet18),
  ElasticFace 학습, Open-set 평가, UI 개발
- **팀원 담당**: RGB(손금) 인식 모듈 (본 저장소에는 결과 데이터 참조 경로만 포함되어 있으며,
  팀원의 소스 코드는 포함하지 않음)

## 사용 기술
- Python, PyTorch, OpenCV
- ResNet18 Dual-Stream Fusion + ArcFace / ElasticFace
- MediaPipe (hand landmark 검출)
- Tkinter 기반 데스크톱 UI

## 폴더 구조
- `training/roi.ipynb` : ROI(손바닥 중심 영역) 추출
- `training/preprocessing.ipynb` : CLAHE + Frangi filter 전처리
- `training/DB_Vein_resnet18_openset.py` : NIR 단일모달 ResNet18, Open-set 평가
- `training/Multimodal_elasticface_m_0.5.ipynb` : RGB+NIR 멀티모달 융합 학습 (ArcFace/ElasticFace)
- `UI/config.py` : 경로/임계값 설정
- `UI/palm_preprocessing.py` : 실시간 손바닥 전처리 모듈
- `UI/TouchFree_palm_ui_v5.py` : 데스크톱 UI 메인 프로그램
- `UI/hand_landmarker.task` : MediaPipe 공식 사전학습 모델
- `docs/` : 실행 매뉴얼(docx), 발표자료(pptx)

## 실행 방법
1. 환경변수로 데이터/모델 경로 지정
   ```bash
   export DESIGN_DATA_ROOT="/your/local/data/path"
   export TOUCHFREE_MODEL_PATH="/your/local/model/best_open_elasticface.pth"
   export TOUCHFREE_RGB_DIR="/your/local/data/overlay_rgb"
   export TOUCHFREE_NIR_DIR="/your/local/data/nir_frangi_final"
   ```
2. `training/` 노트북·스크립트를 순서대로 실행해 모델 학습
3. `UI/TouchFree_palm_ui_v5.py` 실행 (모델 체크포인트 필요)

## 참고
- 모델 체크포인트(.pth/.pt), 등록 생체정보(enroll_db.pkl), 원본 데이터는 용량 및
  개인정보 보호를 위해 저장소에 포함하지 않았습니다.
- 노트북 실행 결과(전처리/평가 시각화 이미지)는 연구 참가자 생체정보 보호를 위해
  커밋 전 모두 제거했습니다.
- `docs/`의 실행 매뉴얼은 ROI 추출부터 Open-set 평가까지 전체 과정과 파라미터를
  상세히 설명합니다.
