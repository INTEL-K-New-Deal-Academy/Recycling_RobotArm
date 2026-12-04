# vision — AI 비전

담당: **D (승준, @5Color)**

> **핵심 요약 (2026-12-04 최신):** PyTorch·GPU·서브모듈 없이 **39.3 KB 고정 망막 필터(Stage 0) + 배경 무관 Object-Centric 컵 공명**으로 CPU `~10.5 ms` 실시간 동작합니다. (`numpy`, `opencv-python`, `pyyaml`만 있으면 즉시 실행, `GET /cup` 평탄 12키 JSON 유지, 15fps 드리프트 없는 녹화 및 무게 적응형 걸쇠 자가학습 [`adaptive_hook.py`](adaptive_hook.py) 포함)

---

## ⚡ 팀원 바로 실행 가이드 (30초 퀵스타트)

### 1) 비전 패널 실행 (터미널 1줄)
```powershell
# 벨트 카메라 (CAM 1, :8765 — 배경 무관 공명 기본 ON, 빈 화면 대기 없이 즉시 판별)
python -m vision.launch panel --role cam1

# 로봇팔 카메라 (암캠, :8766 — 배경 무관 공명 자동 ON, 빈 화면 기억 불필요)
python -m vision.launch panel --role arm_cam

# 카메라 없이 화면·API만 테스트할 때
python -m vision.cam_panel --fake-cam --port 8765
```
- **카메라 번호가 PC마다 다를 때**: 코드 수정 없이 브라우저 상단 **`카메라 번호: [0][1][2][3][4]`** 버튼만 클릭하면 즉시 전환됩니다. (고정 변경은 `vision/config.yaml`의 `vision_runtime.<role>.camera`)
- **같은 와이파이 다른 노트북 접속**: 기본 `host: "0.0.0.0"`이므로 `http://<비전PC IP>:8765/` 또는 `/cup`으로 바로 접속됩니다.

### 2) 10초 1클릭 컵·오답 등록 (패널 끄지 않고 즉시 반영)
1. 브라우저에서 **`판별 구역 지정`** 클릭 → 픽업 자리 왼쪽 위·오른쪽 아래 클릭 (노란 ROI 박스).
2. **`[배경 무관 공명: ON]`** 버튼 클릭 (또는 하이브리드 모드에서 컵 치우고 24장 빈 화면 기억 완료 대기).
3. 컵을 올려두고 **`[+ 뚜껑O 컵]`** / **`[+ 뚜껑X 컵]`** 버튼 1~3번 클릭 (처음 갈아엎을 때만 `☑ 기존 슬롯 덮어쓰기` 체크).
4. 헷갈리는 이물질(캔·쓰러진 컵 등)은 올려두고 **`[✕ 컵 아님 (오답)]`** 1~2번 클릭 → `robot_state/memory/cup_bank.npz`에 즉시 자동 저장!
   - *화면에는 등록 컵(`is_cup=true`)만 초록 박스로 표시되고, 비컵(`OTHER_TRASH`)은 우측 상태창·`GET /cup`·녹화 `.jsonl`에만 깔끔하게 기록됩니다.*

### 3) 메인 제어팀(C) 연동 코드 (복붙용)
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
- 무게 적응형 뚜껑 걸쇠 + 실패 시 시행착오 자가학습 (`arm/` 무수정):
  ```powershell
  python -m vision.adaptive_hook --port COM4 --slow --calibrate-empty  # 빈 컵 영점 보정
  python -m vision.adaptive_hook --port COM4 --slow --manual-check     # 수동(y/n) 무게 학습
  python -m vision.adaptive_hook --port COM4 --arm-cam                 # 암캠(:8766) 자동 폐루프
  ```
- 단위 테스트 검증 (38 tests): `python -m unittest vision/tests/test_adaptive_hook.py vision/tests/test_cup_classifier.py vision/tests/test_vision_client.py vision/tests/test_cup_detector.py -v`

---

## (참고) 레거시 ResNet 서브모듈 & 상세 문서

[5Color/dtra](https://github.com/5Color/dtra) `v3.1.0` 태그를 `git submodule`로 연결해 사용합니다 (`vision/third_party/dtra`, 코드 복제 없음).

| 카메라 | 역할 |
|---|---|
| CAM 1 상단 웹캠 | 벨트 전체, 컵 위치·분포·밀집도 |
| CAM 2 로봇팔 카메라 (`icSpring`) | 컵 위치·자세, 로봇팔 기준 좌표 |
| CAM 3 작업 위치 카메라 | 컵 도착 감지 및 음료 컵/기타 쓰레기 판별 |

## 모델 요약

- 고정된 ResNet 백본 + 물체별 기억 슬롯. 샘플 몇 장과 자연어 라벨로 등록하고, 등록이 끝난 슬롯은 잠근다.
- 배경·조명을 빼고 유사도로 판별: 기준선 안 → 음료 컵(뚜껑 유/무, 집을 위치), 밖 → 기타 쓰레기(통과).
- 컵 하나가 끝날 때마다 상태 초기화. 로봇팔 궤적도 B-spline으로 생성 가능.
- 자세한 설명은 [README 5절](../README.md#ai-비전-모델--dtra-v31).

## 1. 설치 및 서브모듈 받기

```bash
git submodule update --init --recursive
```

> **버전 주의 (`CLAUDE.md` 5절):** Pi 5 및 Docker 환경에서는 `numpy 1.26.4`, `protobuf 3.20.3`, `onnxruntime 1.19.2`, `onnx 1.16.2 (opset 17)` 버전을 유지합니다.

## 2. 모듈 구성

- [dtra_adapter.py](dtra_adapter.py): `5Color/dtra@v3.1.0` 직접 참조 어댑터 (동결 `ResNet-18 GAP` 특징, 소량 등록 `No-Encroachment`, 슬롯당 `<=96` 대표 벡터 매칭, `U_geom` OOD 거절, `episode_snap_back`)
- [camera.py](camera.py): 실제 USB 카메라(`OpenCVCameraSource`) 및 하드웨어 없는 테스트용 합성 카메라(`FakeCameraSource`)
- [enroll.py](enroll.py): 1~30장 샘플(동영상/폴더/웹캠/fake)만으로 기존 슬롯을 건드리지 않고 새 물체를 등록하는 CLI
- [infer.py](infer.py): PyTorch / ONNX Runtime 공용 실시간 추론 CLI
- [export_onnx.py](export_onnx.py): `ResNet-18 GAP` 특징 추출기를 `opset 17` ONNX로 변환 및 오차 검증
- [teach_dtra.py](teach_dtra.py) / [run_dtra_arm.py](run_dtra_arm.py) / [dtra_skills.py](dtra_skills.py): 로봇팔 티칭 자세 → DTRA 스킬 1-shot 등록 → 곡선 구동 + 온라인 보정 (아래 "로봇팔 티칭" 절)
- [config.yaml](config.yaml): 카메라 인덱스, `U_geom` 임계치 등 실측 설정값 모음

## 3. 실행 방법

저장소에 사전 등록 컵 슬롯(`vision/weights/dtra_bank.npz`, 124 KB)과 ONNX 백본(`vision/models/dtra_visual_encoder_opset17.onnx`, 42.6 MB)이 포함되어 있어 **별도 데이터 수집·학습 없이 바로 실행**할 수 있습니다.

```bash
# 0) [가장 빠름] git pull 후 바로 실시간 웹캠 화면 창으로 시연하기 (q 또는 ESC 로 종료)
python -m vision.infer --onnx vision/models/dtra_visual_encoder_opset17.onnx --camera-index 0 --show --max-frames 0

# 1) 새 컵/물체를 추가로 등록하거나 처음부터 등록할 때
python -m vision.enroll --fake
python -m vision.enroll --label lid_clear_straw --has-lid --video raw_data/영상.mp4

# 2) ONNX (opset 17) 재변환 및 PyTorch vs ONNX 오차·용량 확인
python -m vision.export_onnx

# 3) ONNX 백엔드로 가짜 카메라 추론 테스트 (화면 띄우려면 --show 추가)
python -m vision.infer --onnx vision/models/dtra_visual_encoder_opset17.onnx --fake --max-frames 4

# 4) 촬영 동영상(.mp4)으로 시연하거나 결과 영상 저장하기
python -m vision.infer --video raw_data/영상.mp4 --show --loop --max-frames 0
python -m vision.infer --video raw_data/영상.mp4 --save-out demo_out.mp4 --max-frames 0

# 5) 단위 테스트 실행
python -m unittest discover -s vision/tests -v
```

## 컵 등록하기 (학습 없음, 약 5분)

`arm/teach.py`처럼 안내를 따라 Enter만 누르면 됩니다. GPU·PyTorch가 필요 없습니다.

```powershell
# 카메라 번호 확인: 옆(주) 카메라 = --side, 위 카메라 = --top (없으면 --top 생략)
python -m vision.enroll_cups --side 0 --top 2          # 등록
python -m vision.enroll_cups --side 0 --top 2 --test   # 확인 (Ctrl+C로 종료)
python -m vision.enroll_cups --fake                    # 카메라 없이 흐름만 연습
```

1. 벨트를 비우고 팔은 대기 자세 → Enter (빈 벨트 화면을 기억)
2. 4종류(종이컵 뚜껑 O/X, 투명컵 뚜껑 O/X)마다 픽업 자리에 놓고 Enter → 2~3 cm 옮기고 Enter
3. 기억 파일이 `robot_state/memory/cup_bank.npz`에 저장됨 (현장마다 다르므로 Git에 올리지 않음)

- 팝콘통은 등록하지 않습니다. 등록한 컵과 다르면 자동으로 `OTHER_TRASH`(집지 않음)가 됩니다.
- 한 종류만 다시 하려면 `--only clear_pet_with_lid`처럼 이름을 붙입니다.
- 조명이나 카메라 위치가 크게 바뀌면 다시 등록합니다(5분).

## 로봇팔 티칭 → DTRA 등록 → 구동 (처음부터 끝까지, 학습 없음)

팔 담당이 `arm/teach.py`로 저장한 자세를 DTRA가 **한 번 보고 외워(1-shot 등록)**, 자세 사이를 부드러운 곡선으로 이어 움직입니다.
움직일 때마다 "어깨가 늘 2° 덜 올라가네" 같은 버릇을 조금씩 기억해 다음 동작에서 미리 보정합니다(온라인 RLS, 최대 ±3°).
GPU·PyTorch·학습 데이터가 필요 없고, 명령은 두 줄입니다. 저장소 루트에서 실행하세요.

```powershell
# 0) 팔 없이 연습 (가짜 자세로 전체 흐름 확인, arm/data/poses.json 은 건드리지 않음)
python -m vision.teach_dtra --port fake
python -m vision.run_dtra_arm --port fake

# 1) 티칭 + 등록: 빠진 자세만 차례로 안내 → 팔을 손으로 옮기고 Enter → 끝나면 바로 등록
python -m vision.teach_dtra --port COM4            # 라즈베리파이는 /dev/ttyACM0
python -m vision.teach_dtra --check                # 자세 저장 상태만 보기
python -m vision.teach_dtra --port COM4 --reteach hook_pull   # 자세 하나만 다시

# 2) 구동: 처음엔 느리게, 물로 시험 (CLAUDE.md 4.3)
python -m vision.run_dtra_arm --port COM4 --slow
python -m vision.run_dtra_arm --port COM4 --step lid          # 한 단계만 (pick, lid, pour, drop, home)
python -m vision.run_dtra_arm --port COM4 --count 10          # 10회 연속 (성공률 기록용)
python -m vision.run_dtra_arm --port COM4 --reset-adapt       # 보정 지우고 티칭 그대로 (스냅백)
```

| 상황 | 하는 일 |
|---|---|
| 자세를 `arm/teach.py`로 다시 저장함 | `python -m vision.teach_dtra` 한 번 더 (1초). 이전 보정값은 자동으로 지워짐 |
| DTRA 동작 중 오류 | 그 단계만 `arm/cup_arm.py` 자세 재생으로 자동 전환 (로그에 "자세 재생") |
| 부딪힘·손 개입으로 크게 어긋남 | 오차 8° 이상은 보정에 반영하지 않음 (잘못 배우지 않음) |
| Ctrl+C | 대기 자세 → 토크 끄기 |

- 동작 순서·속도·그리퍼 값은 `arm/config.yaml`을 그대로 씁니다. 순서를 바꾸려면 `vision/config.yaml`의 `dtra_teach.skills`만 고칩니다.
- 곡선은 모든 티칭 자세를 정확히 지나고, 자세 사이에서 관절이 두 자세의 범위를 넘지 않습니다(오버슈트 없음 → 고리·벨트에 부딪히지 않음).
- 컵 위치 이송(`--cup-offset DX DY`, 컵이 옮겨진 만큼 집기 자세만 이동)은 실기 관절 영점·부호를 arm 담당과 맞춘 뒤 켭니다 (`dtra_teach.cup_transport.enabled`, 팀 합의 필요).
- 등록·보정 파일은 `robot_state/memory/dtra_skills.npz`, `dtra_rls.json`에 저장되며 Git에 올리지 않습니다.
- 시험: `python -m unittest vision/tests/test_dtra_teach.py -v` (가상 팔, 약 25초)

### 보고 판단해서 움직이기 · 실시간 패널 · 옹알이 학습 증명

```powershell
# 보고 판단: 영화관 컵+뚜껑 → 전체 단계 / 뚜껑 없음 → 뚜껑 단계 생략 / 모르는 물건 → 집지 않음
python -m vision.enroll_cups --side 2 --only paper_cup_with_lid    # 먼저 영화관 컵 2종 등록
python -m vision.enroll_cups --side 2 --only paper_cup_no_lid
python -m vision.run_dtra_arm --port COM8 --see                    # --count 0 이면 계속

# 실시간 패널 (브라우저 http://127.0.0.1:8765): ① 카메라 화면 ② 인식·판단 ③ 팔이 하는 일
python -m vision.cam_panel --follow          # run_dtra_arm --see 와 같이 쓸 때 (카메라는 구동 프로그램이 엶)
python -m vision.cam_panel --camera 2        # 패널 혼자 쓸 때
# 판별 구역: 패널의 "판별 구역 지정" → 화면에서 픽업 자리 왼쪽 위·오른쪽 아래 클릭 (구역 밖 사람·물건은 무시)
#   구역은 robot_state/roi_cam<번호>.json 에 저장, enroll_cups·run_dtra_arm --see 가 같은 구역을 씀. 바꾸면 컵 재등록
# 메인 프로그램용 인식 결과: GET http://127.0.0.1:8765/cup  ("stable": true 일 때만 명령)

# 옹알이: 작게 무작위로 움직이며 스스로 처짐을 배우고, 배운 것을 쓰면 더 정확해지는지 그래프로 증명 (약 5~8분)
python -m vision.babble_learn --port fake    # 팔 없이 연습
python -m vision.babble_learn --port COM8    # 실물. 결과: robot_state/babble/<시각>/report.png, summary.txt
```

## 남은 실기 할 일
- 실제 벨트·컵 샘플 촬영 및 기준선(`u_geom_threshold`) 실측 조정
- 이 프로젝트 환경에서 정확도·처리 시간 측정 (`test` 이슈로 `docs/experiments/` 기록)

> 학습 원본 데이터·실패 사진·영상(`raw_data/`)은 Git에 올리지 않고 팀 공유 드라이브에 보관합니다.
