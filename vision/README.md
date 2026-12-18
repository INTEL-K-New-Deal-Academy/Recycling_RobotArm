# vision — AI 비전

담당: **D (승준, @5Color)**

> **핵심 요약 (2026-12-04 최신):** PyTorch·GPU·Docker·서브모듈 없이 **39.3 KB 고정 망막 필터(Stage 0) + 배경 무관 Object-Centric 컵 공명**으로 노트북 CPU `~10~13 ms` 실시간 동작합니다. (`numpy`, `opencv-python`, `pyyaml`만 있으면 즉시 실행, `GET /cup` 평탄 12키 JSON 유지, 15fps 무드리프트 녹화 지원)

---

## 1. 현재 카메라 및 실행 환경 구성 (#54, #87 반영)

- **실행 환경**: **노트북 (Python 3.12 가상환경)** — Docker를 사용하지 않습니다 (`#54` 결정).
- **로봇팔 포트 소유권**: 평상시 로봇팔 USB 포트는 **라즈베리파이 팔 시험 패널(`arm/arm_ui.py :8001`)만** 엽니다 (#127, 팀 패널 `panel/panel.py :8000`은 점검용). 비전 모듈은 팔 포트를 열지 않고 HTTP(`GET /cup`)로만 결과를 제공합니다.

| 카메라 | 기본 인덱스 (`config.yaml`) | HTTP 포트 / 뱅크 | 역할 |
|---|---|---|---|
| **CAM 1 (웹캠 1)** | `2` (`640×480 @ 15fps`) | `:8765` / `robot_state/memory/cup_bank.npz` | 컵 도착 감지 · 등록 컵/뚜껑 O·X · 미등록 이물질(OOD) 차단 |
| **로봇팔 카메라 (`arm_cam`)** | `3` (`320×240 @ 15fps`) | `:8766` / `robot_state/memory/arm_bank.npz` | 파지 확인(`is_cup`) · 위치 차이(`ref_center_norm`) · 선택 뚜껑 확인 |

*(※ 웹캠 2는 사용하지 않습니다.)*

---

## ⚡ 팀원 바로 실행 가이드 (30초 퀵스타트)

### 1) 비전 패널 실행 (터미널 1줄)
```powershell
# 벨트 카메라 (CAM 1, :8765 — 배경 무관 공명 기본 ON, 15fps)
python -m vision.launch panel --role cam1

# 로봇팔 카메라 (암캠, :8766 — 파지 확인 전용 버튼 자동 표시, 15fps)
python -m vision.launch panel --role arm_cam

# 카메라 없이 화면·API만 테스트할 때
python -m vision.cam_panel --fake-cam --port 8765
```
- **카메라 번호가 PC마다 다를 때**: 코드 수정 없이 브라우저 상단 **`카메라 번호: [0][1][2][3][4]`** 버튼만 클릭하면 즉시 전환됩니다. (고정 변경은 [`vision/config.yaml`](config.yaml)의 `vision_runtime.<role>.camera`)
- **같은 네트워크 다른 기기 접속**: 기본 `host: "0.0.0.0"`이므로 `http://<비전PC IP>:8765/cup`으로 바로 접속됩니다.

### 2) 10초 1클릭 컵·오답 등록 (패널 끄지 않고 즉시 반영)
1. 브라우저에서 **`판별 구역 지정`** 클릭 → 픽업 자리 왼쪽 위·오른쪽 아래 클릭 (노란 ROI 박스).
2. **`[배경 무관 공명: ON]`** 상태 확인 (기본 ON — 빈 화면 대기 불필요).
3. **CAM 1 (`:8765`)**: 컵을 올려두고 **`[+ 뚜껑O 컵]`** / **`[+ 뚜껑X 컵]`** 1~3번 클릭, 헷갈리는 이물질은 **`[✕ 컵 아님 (오답)]`** 1~2번 클릭.
4. **암캠 (`:8766`)**: 컵을 잡은 상태에서 **`[+ 컵 있음 (파지 O)]`** 2~3번 클릭, 빈 그리퍼에서 **`[✕ 컵 없음 (빈손)]`** 2~3번 클릭.
   - *(기존 기억을 완전히 갈아엎을 때만 `☑ 기존 슬롯 덮어쓰기` 체크)*

### 3) 메인 제어팀(C) 연동 코드 (`interfaces/README.md` 12키 계약)
```python
from vision.vision_client import VisionClient

cam1 = VisionClient.from_config("cam1")       # http://<host>:8765/cup
arm_cam = VisionClient.from_config("arm_cam") # http://<host>:8766/cup

last_seq = 0
snap = cam1.poll_cup()  # 단일 GET /cup 원자적 스냅샷 (평탄 12키, TOCTOU 방지)
if snap["is_cup"] and snap["seq"] != last_seq:
    last_seq = snap["seq"]
    # snap["has_lid"] -> True(뚜껑 제거 포함) / False(뚜껑 단계 생략)
    # snap["offset"], snap["offset_ok"] -> 기준점 대비 오차 및 허용 범위 여부
```
- 실시간 터미널 모니터링: `python -m vision.launch watch --role cam1`
- 단위 테스트 검증 (`vision/tests/` 8개 파일 84 tests, 2026-12-11 기준):
  ```powershell
  python -m pytest -q vision/tests --ignore=vision/tests/test_vision_dtra.py
  ```
  `test_vision_dtra.py`(레거시 ResNet-18 어댑터)는 PyTorch가 있어야 돌아가므로 노트북 기본 환경에서는 뺍니다.

---

## 2. 모듈 구성

### 핵심 실전 비전 모듈
- [`cup_classifier.py`](cup_classifier.py): **DTRA Stage 0 컵·뚜껑·OOD 판별기** (`39.3 KB` ONNX / 순수 NumPy, PyTorch 0). 배경 없이 판별하는 기본 경로(`bg_free`)는 `cup_manifold.py`의 140D VB6+Global + PCA 잔차 + 닫힌해 Ridge를 먼저 쓰고(#137), 매니폴드가 준비되지 않았을 때만 적분영상 `rect_260` 3-스케일 공명·중심와 Row 0~1 뚜껑 판별로 넘어갑니다.
- [`cup_manifold.py`](cup_manifold.py): 140D VB6+Global 단일 컵 매니폴드(PCA 잔차로 컵 찾기·OOD) + 닫힌해 균형 Ridge 상태 판별 + `[✕ 컵 아님]` 오답 1-NN 차단 (#137)
- [`check_lid_head.py`](check_lid_head.py): CAM 1 보조 `check_lid` 구역의 뚜껑 열림 판별기 v4 (컵 찾기·OOD 뒤 닫힘/열림 Ridge, 지속 명도 ON/OFF + 중심와 동심원·채널 공분산, #137·#156)
- [`cam_panel.py`](cam_panel.py): **실시간 웹 패널 + `GET /cup` 12키 HTTP 서버** (`StableVoter(n=3)`, 1클릭 온라인 학습 `POST /enroll`, 15fps 무드리프트 3종 동시 녹화 `.mp4`/`_annot.mp4`/`.jsonl`, 역할별 UI 분기)
- [`vision_client.py`](vision_client.py): **메인/팀원 공용 표준 HTTP 클라이언트** (`VisionClient`, `FakeVisionClient`, `poll_cup()` 원자적 스냅샷)
- [`launch.py`](launch.py): [`config.yaml`](config.yaml)의 `vision_runtime` 설정 기반 통합 실행기 (`panel`, `enroll`, `enroll-menu`, `watch`)
- [`camera.py`](camera.py) / [`roi.py`](roi.py): USB 웹캠 추상화(`OpenCVCameraSource`/`FakeCameraSource`) 및 카메라별 ROI 저장(`robot_state/roi_cam<N>.json`)
- [`config.yaml`](config.yaml): 카메라 인덱스(`cam1=2`, `arm_cam=3`), 해상도·FPS, 뱅크 경로 등 실측 설정 모음

### 보조·실험 모듈 (단독 테스트 및 확장용)
- [`adaptive_hook.py`](adaptive_hook.py): 무게 변화 대응 걸쇠 보정(`WeightCompRLS`) + 실패 시 시행착오 자가학습 + DTRA 단조 3차 B-스플라인(걸쇠 → 거름망 쏟기 흐름, `--loop` 통합 루프 포함, `arm/` 무수정. 판자 모드는 #157에서 뺐고 `--no-board`·`--with-board`는 호환용으로 무시). 단, 무게 보정 부분(`AdaptiveHookConfig`·`WeightCompRLS`·`measure_cup_weight`·`compute_joint_lift_deltas`)은 Pi 팔 경로의 `arm/weight_comp.py`가 실제로 씁니다 (#131).
- [`dtra_skills.py`](dtra_skills.py) / [`so101_kinematics_np.py`](so101_kinematics_np.py): 순수 NumPy 단조 3차 스플라인(`MonotoneJointSpline`) 및 SO-101 기구학(FK/Jacobian)
- [`enroll_cups.py`](enroll_cups.py) / [`cup_detector.py`](cup_detector.py) / [`dtra_see.py`](dtra_see.py): 터미널 CLI 컵 등록, 그림자를 뺀 배경 차이 함수(`shadow_free_diff`, `cup_classifier.py`가 씀), `StableVoter`·좌표 변환 헬퍼
- [`teach_dtra.py`](teach_dtra.py) / [`run_dtra_arm.py`](run_dtra_arm.py) / [`babble_learn.py`](babble_learn.py) / [`handeye_calib.py`](handeye_calib.py): DTRA 단독 팔 구동·바블링·핸드아이 보정 실험 스크립트
- [`dtra_adapter.py`](dtra_adapter.py) / [`enroll.py`](enroll.py) / [`infer.py`](infer.py) / [`export_onnx.py`](export_onnx.py): 초기 `5Color/dtra@v3.1.0` ResNet-18 기반 레거시 어댑터 (현재 경량 Stage 0 채택으로 비교·백업용)

---

## 3. CLI 컵 등록 (웹 패널 1클릭 대신 터미널 사용 시)

웹 패널(`cam_panel.py`)의 1클릭 학습을 권장하지만, 터미널에서 등록할 수도 있습니다.

```powershell
# 현재 CAM 1 웹캠(인덱스 2) 기준 등록 및 확인
python -m vision.enroll_cups --side 2 --only paper_cup_with_lid
python -m vision.enroll_cups --side 2 --only paper_cup_no_lid
python -m vision.enroll_cups --side 2 --test        # 실시간 확인 (Ctrl+C 종료)
python -m vision.enroll_cups --fake                 # 카메라 없이 연습
```

---

## 4. 단독 팔 제어·자가학습 실험용 CLI (선택)

> **주의 (포트 소유권):** 평상시 로봇팔 USB는 라즈베리파이 팔 시험 패널(`arm/arm_ui.py :8001`)만 엽니다 (#127). 아래 `--port COM*` 직접 실행 명령은 **팔 USB를 노트북으로 옮기고 라즈베리파이 패널을 끈 단독 실험용**입니다. (가상 팔 연습은 `--port fake`)

```powershell
# 1) 무게 대응 걸쇠 자가학습 + 거름망 모드 (arm/ 무수정)
python -m vision.adaptive_hook --port fake                                  # 가상 팔 시행착오 시연
python -m vision.adaptive_hook --port COM4 --slow --calibrate-empty         # 빈 컵 영점 1회
python -m vision.adaptive_hook --port COM4 --slow --manual-check            # 수동(y/n) 무게 학습
python -m vision.adaptive_hook --port COM4 --slow --loop --arm-cam --pi-host <Pi IP>

# 2) DTRA 스킬 등록·단독 구동 및 바블링 실험 (단독 실험용)
python -m vision.teach_dtra --port fake
python -m vision.run_dtra_arm --port fake
python -m vision.babble_learn --port fake
```

---

## 5. 실영상 비교 벤치마크 (이슈 #77)
- 실제 컨베이어 웹캠 녹화 영상(시뮬레이션 0%) 기반 **DTRA Stage 0 vs YOLOv8n / YOLOv5n** 공정 비교 결과: [`docs/experiments/2026-12-04-dtra-vs-yolo/README.md`](../docs/experiments/2026-12-04-dtra-vs-yolo/README.md)
- 학습 원본 데이터·녹화 영상(`raw_data/`) 및 현장별 뱅크(`robot_state/`)는 Git에 올리지 않습니다.
