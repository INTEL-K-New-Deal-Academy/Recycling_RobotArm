# arm — 로봇팔 제어

담당: **A (예은, @ye2un96-tech)**, **C (이름, @yooneerum)** 공동 (2026-11-30부터)

SO-ARM101(Feetech STS3215) 조립과 동작을 맡습니다.

## 할 일
- 로봇팔 조립, 서보 모터 각도 조정, 캘리브레이션
- 대기 자세, 컵 집기·옮기기, 뚜껑·빨대 분리, 음료 기울여 붓기, 빈 컵 버리기 동작
- 그리퍼 힘 조절
- 자세·좌표·속도·그리퍼 힘은 설정 파일에 모으기 (CLAUDE.md 4.2)
- 실제 장치 / fake 장치를 바꿔 쓸 수 있게 만들기 (CLAUDE.md 4.4)

## 동작 순서

```text
home → 컵 잡기(open → approach_cup → approach_grip → grip_cup → hold, 컵 중간~아래를 잡음) → lift_cup
     → hook_ready → hook_engage → hook_pull → hook_clear
                                        (3D 프린트 걸쇠에 뚜껑 가장자리를 걸고, 내리며 기울여 연다)
     → CAM 1 보조 구역으로 뚜껑이 열렸는지 확인 (안 열렸으면 걸쇠 단계를 다시, 최대 3회, #134)
     → pour_pre_ready → pour_ready → pour_tilt → pour_ready (가상 거름망 통 위에서 한 번 쏟음 — 뚜껑·빨대·얼음·음료 함께)
     → paper_bin, 그리퍼 열기 → cup_drop → come_back_home (가상 쓰레기통에 빈 컵)
     → home
```

> 위는 `run_cup.py` `STEP_POSES` 기본 순서이고, Pi 팔 시험 패널에서 쓰는 순서(`data/step_sequence.json`, 12/11 확인)와 같습니다. 팔 시험 패널에서 자세를 더하거나 빼면 그 파일에 저장된 순서가 쓰입니다.

> 쓰레기통(거름망 통·쓰레기통)은 실물 없이 **가상 위치**입니다 (2026-12-01 결정, CLAUDE.md). 팔은 그 위치에 저장한 자세로 가서 놓거나 기울이는 동작만 합니다.

**재시도는 두 곳뿐입니다.** 컵 잡기와 뚜껑 열기만 최대 3회(횟수는 설정값)까지 다시 하고, 그래도 안 되면 작업자에게 알립니다 (CLAUDE.md 1절). 쏟기는 한 번만 합니다.

### 뚜껑 열기: 3D 프린트 걸쇠 + 거름망 통 (2026-12-01 회의, 12/4 판자 뺌)

2026-11-27 실제 영화관 컵으로 시험한 결과, 컵 윗부분을 눌러 뚜껑을 헐겁게 하는 방식은 실패했습니다. 그래서 3D 프린터로 뽑은 **걸쇠**(고리)를 고정해 두고 뚜껑을 여는 방식으로 바꿨습니다. 다이소 갈고리는 쓰지 않습니다.
뚜껑을 연 뒤에는 컵을 **거름망 통 위에서 한 번 뒤집어** 뚜껑·빨대·얼음·음료를 함께 쏟습니다. 거름망이 뚜껑·빨대·얼음을 걸러 냅니다.

#### 1단계: 걸쇠로 뚜껑 열기

1. `hook_ready`: 고리 끝이 뚜껑 가장자리(스커트)보다 1~2cm 아래, 컵 벽 바로 옆에 오게 합니다.
2. `hook_engage`: 컵을 살짝 내려 스커트 아래 가장자리를 고리 끝에 얹습니다.
3. `hook_pull`: 컵을 더 내리면서 고리 반대쪽으로 기울입니다. 병따개처럼 뚜껑이 한쪽부터 벗겨집니다.
4. `hook_clear`: 컵을 고리에서 뗍니다.
5. 사용자 콘솔이 CAM 1 보조 구역(뚜껑 확인 구역)으로 뚜껑이 열렸는지 봅니다. 안 열렸으면 1번부터 다시 합니다 (최대 3회, #134).

고리 설계안은 다음과 같습니다. 정확한 치수는 실제 컵을 재서 정합니다.
- 고리 끝은 컵 벽 쪽으로 얇아지는 쐐기 모양입니다.
- 컵 둘레를 따라 휜 원호 모양입니다.
- 받침대에 긴 구멍(슬롯)을 내서 높이를 조절합니다.

걸고 당기는 구간은 `speed.hook` 으로 느리게 움직입니다. 방법이 또 바뀌면 `cup_arm.py` 의 `remove_lid` 만 고칩니다.

> 12/1안의 고정 판자 밑 통과는 12/4 시험에서 뚜껑·빨대가 떨어지지 않아 뺐고(#96·#97), 12/11 코드·설정·자세도 지웠습니다 (#157). IK 변환 함수만 컵 위치 보정(#111)이 쓰므로 `board_pass.py` 에 남겨 두었습니다.

## 파일

| 파일 | 내용 |
|---|---|
| `config.yaml` | 포트, 속도, 그리퍼 %, 기다리는 시간, 자세 이름 — **실측값은 모두 여기** |
| `cup_arm.py` | 단계별 동작 함수 (`pick_cup`, `remove_lid`, `pour`, `drop_cup`, `process_cup`, `safe_stop`) |
| `board_pass.py` | 서보값 ↔ URDF 각도 변환과 손끝 위치·기울기 IK. 컵 위치 보정(#111)이 씀 (판자 경로 계산은 #157 에서 지움) |
| `run_cup.py` | 실행. Ctrl+C 로 멈추면 대기 자세 → 토크 끄기 |
| `teach.py` | 자세 저장: 토크를 끄고 손으로 옮긴 뒤 Enter |
| `pick_offset.py` | 팔캠 위치 차이만큼 집기 자세 보정 (#111, 기본 꺼짐): `approach_grip` 에서 팔캠을 읽고 `grip_cup`·`lift_cup` 을 기준 자세와 ±2 cm 자세 사이에서 관절 각도 보간. 팔캠 `/offset` 은 `vision/cam_panel.py` (D) |
| `pick_offset_ik.py` | 컵 위치 보정 IK 방식 (#167, 기본 꺼짐, 티칭 보간과 둘 중 하나): `approach_grip` 에서 팔캠 차이만큼 손끝을 IK 로 수평 이동(옮기고 다시 보기), `grip_cup`·`lift_cup` 도 같이 옮김. ±2 cm 자세 티칭 필요 없음 |
| `weight_comp.py` | 컵 무게 보정 (#131): `lift_cup` 에서 무게만 재고, 무거운 컵이면 `hook_ready` 도착 뒤 처진 관절만 맞춤 (12/9). 무게 측정·학습은 `vision/adaptive_hook.py` (D) |
| `check_arm.py` | 연결 점검: 모터 6개 응답·각도·전압·온도 읽기, `--move` 로 관절마다 약 5° 움직여 보기 |
| `data/poses.json` | 저장된 자세 (팔 시험 패널·teach.py 가 만듦). Pi 실측값이라 `.gitignore` 로 뺌 (#122) — 세트는 `data/pose_sets/` |
| `soarm/`, `model/` | 로봇팔 SDK — 아래 "가져온 코드" 참고 |
| `tests/` | 가상 팔로 돌리는 시험 |

## 사용법

필요한 패키지: `pyserial`, `numpy==1.26.4`, `pyyaml` (시험은 `pytest`)

```bash
cd arm
python run_cup.py --port fake              # 가상 팔로 흐름 확인 (자세가 없으면 건너뜀)

# Pi: 팔 포트는 by-id 경로로 (ttyACM 번호는 꽂는 순서에 따라 바뀜)
PORT=/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B3D041078-if00
sudo systemctl stop arm-ui                # 팔을 잡은 프로그램을 먼저 끈다 (팔과 벨트는 한 번에 한 프로그램만 잡는다, 팀 패널을 켰다면 recycle-panel 도)
python check_arm.py --port $PORT          # 모터 6개 응답 확인 (팔이 움직이지 않음)
python teach.py --port $PORT              # config.yaml 의 자세를 차례로 저장
python teach.py --port $PORT --list       # 저장 상태 보기
python run_cup.py --port $PORT --slow                   # 처음엔 느리게
python run_cup.py --port $PORT --step lid               # 한 단계만 (home, pick, lid, pour, drop)
python run_cup.py --port $PORT --step pick,lid --slow   # 여러 단계를 이어서 (컵을 쥔 채 뚜껑 열기 시험)
python run_cup.py --port $PORT --count 10               # 10회 연속 (성공률 기록용)
sudo systemctl start arm-ui               # 끝나면 팔 시험 패널을 다시 켠다 (팀 패널은 부팅 때 켜지 않음, #127)
python -m pytest tests -q                  # 시험
```

> **팔 시험 패널(arm-ui)이나 팀 패널을 켠 채 `teach.py`·`run_cup.py`·`check_arm.py` 를 실행하지 마세요.** 두 프로그램이 같은 팔 포트를 열면 명령이 섞여 팔이 이상하게 움직입니다. Windows 노트북에 팔을 직접 꽂을 때는 `--port COM4` 같은 이름을 씁니다.
> 실물로 처음 돌릴 때는 물로 시험하고, Pi·배선을 거름망 통에서 멀리 두세요 (CLAUDE.md 4.3).
> `safe_stop` 은 토크를 끄므로 팔이 힘이 빠져 내려옵니다. 대기 자세(home)를 팔이 내려와도 안전한 자세로 저장하세요.

### 시험 화면 (`arm_ui.py`, 브라우저 :8001)

`teach.py`·`run_cup.py` 와 같은 일을 브라우저 버튼으로 합니다 (#89, #100, #102).

| 파일 | 내용 |
|---|---|
| `arm_ui.py`, `arm_ui.html` | 시험 화면. 화면 파일은 요청마다 다시 읽으므로 화면만 고칠 때는 다시 켤 필요가 없습니다 |
| `arm-ui.service` | Pi 가 켜질 때 시험 화면을 자동으로 켜는 systemd 서비스. 저장소 checkout `~/Recycling_RobotArm/arm` 에서 돈다 (#122) |
| `restart_ui.sh` | Pi 에서 시험 화면 다시 켜기 (토크가 켜져 있거나 실행 중이면 하지 않음) |

```bash
python arm_ui.py --port fake --leader fake   # 노트북에서 가상 팔로 화면만 확인 → http://localhost:8001
# Pi: 처음 한 번 서비스 등록. 이후 Pi 가 켜지면 자동으로 켜지고, 같은 와이파이에서 http://192.168.0.114:8001
sudo cp arm-ui.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now arm-ui
./restart_ui.sh                              # 코드를 고친 뒤 다시 켜기
```

> Pi 는 저장소 checkout 에서 바로 돕니다 (#122). 코드를 바꿀 때는 Pi 에서 직접 고치지 말고 브랜치·PR 로 올린 뒤 Pi 에서 `git pull` → `./restart_ui.sh` 합니다. 자세·속도·순서 같은 실측값(`data/poses.json`, `data/pose_sets/` 등)은 `.gitignore` 로 빠져 있어 `git pull` 이 덮지 않습니다.

- **팔 연결/놓기**: 켜질 때는 팔 포트를 잡지 않습니다. 「팔 연결」을 누르면 팀 패널(`recycle-panel`)을 잠시 멈추고 팔을 잡습니다. 「팔 놓기」를 누르면 토크를 끄고 포트를 놓습니다 (팀 패널은 다시 켜지 않음, #127). 다른 프로그램이 포트를 쓰고 있으면 연결하지 않습니다.
- **자세 저장(티칭)**: 토크를 끄고 손으로 옮기거나, 리드암 따라하기·관절 미세 조정으로 맞춘 뒤 「지금 자세 저장」. 토크가 켜져 있으면 모터 목표 위치를 저장해서, 다시 갈 때 처짐까지 같게 재현됩니다.
- **자세 세트**: 지금 자세들을 이름 붙여 `data/pose_sets/` 에 저장하고 불러옵니다. 불러오기 전 자세는 자동으로 백업합니다.
- **세트 자세 관절각 고치기** (#130): 고른 세트의 자세마다 관절 각도를 직접 고쳐 새 이름(또는 덮어쓰기, 이전 파일은 `.bak-edit-…`)으로 저장합니다. 지금 동작에 쓰려면 저장한 세트를 「불러오기」 합니다. 「새시도4_2단계_후크_개선_」 세트는 덮어쓰지 않습니다.
- **컵 위치 보정** (#111, 기본 꺼짐): `config.yaml` `pick_offset.enabled: true` 면 pick 중 `approach_grip` 에 도착했을 때 팔캠 `GET /offset` 의 `dx_cm`(벨트 진행 방향 +)을 읽고, 그 뒤 `grip_cup`·`lift_cup` 을 기준 자세와 `_p2`(+2 cm)·`_m2`(−2 cm) 자세 사이에서 그 비율만큼 보간해 갑니다 (+1 cm 면 가운데). 결과가 없거나(ok=false·컵 못 찾음) `max_cm` 를 넘으면 집지 않고 멈추고 이유를 로그·「마지막 실행」에 남깁니다. 켜기 전에 팔 시험 패널 1-1 에서 ±2 cm 자세 4개(`grip_cup_p2`·`lift_cup_p2`·`grip_cup_m2`·`lift_cup_m2`)를 티칭하고, 팔캠 기준점은 `approach_grip` 자세에서 정합니다 (D). ±2 cm 자세는 `config.yaml` `poses:` 에 넣지 않습니다.
- **컵 위치 보정 — IK 방식** (#167, 12/11, 기본 꺼짐): 위 티칭 보간 대신 쓰는 방식입니다 (둘 다 켜면 잡지 않고 멈춤). `approach_grip` 에 도착하면 팔캠(노트북 `vision/cam_panel.py` :8766 `GET /offset`)이 컵을 기준 사진과 같은 자리에 보도록 손끝을 수평으로 옮기고(IK, 높이·기울기·손목 회전 그대로, 최대 4번 다시 보기), 옮긴 만큼 `grip_cup`·`lift_cup` 도 옮깁니다. 벨트 방향 하나만 맞춥니다 (12/16 실기: approach_grip 에서는 팔캠이 컵에 가까워 화면 좌우만 읽을 수 있음). ±2 cm 자세 티칭이 필요 없습니다. 「축 맞추기」로 손끝을 X·Y 로 ±0.4 cm 옮겨 화면 좌우가 가장 많이 바뀌는 방향(=벨트 방향)과 크기를 한 번 재 두고 씁니다. 컵은 진행 반대쪽으로만 어긋나므로, 도착하면 먼저 그쪽으로 당겨서(`pre_shift_cam_cm`) 본 뒤 맞춥니다. 판별 구역은 당긴 화면에서도 컵이 들어오게 넓게 잡습니다. 처음 한 번: 화면 「5. 컵 위치 보정 (IK)」에서 팔캠 주소 → ① 기준 사진(컵을 티칭 자리에) → ② 축 맞추기(컵 그대로) → ③ 보정 시험(컵을 1~2 cm 옮겨서) → 「컵 잡기 때 보정」 켜기. 팔캠이 컵을 확정하지 못하거나, 3 cm 넘게 옮겨야 하거나, 다 옮겨도 1 cm 넘게 남으면 잡지 않고 멈춥니다. 값은 `config.yaml` `pick_offset_ik`, 켜짐·주소·축 맞추기 결과는 `data/pick_offset.json` (Git 에 안 올림).
- **컵 무게 보정** (#131): `lift_cup` 에 도착하면 처짐·부하로 무게 w 를 재고, 배운 보정각 Δθ(w) 를 `lift_cup`·`hook_ready` 에만 더합니다 (`hook_engage` 부터는 티칭값 그대로). **12/9 부터는 비율 보정을 끄고(`weight_comp.poses: []`) 무거운 컵(무게 지수 `hold_min_w` 이상)만 `hook_ready` 에 도착한 뒤 처진 관절을 더 보내 티칭한 자리에 맞춥니다** (`weight_comp.hold_*`). 비율 보정은 컵을 위보다 몸 쪽으로 더 옮겨 보정각이 클수록 실패했습니다. 처음엔 학습값이 0 이라 보정도 0 — 빈 컵을 든 채 「빈 컵 영점」 → 무거운 컵에 시험 보정각(+2° 등)으로 실행 → 뚜껑이 열리면 「성공」으로 배웁니다. 학습값은 `data/hook_rls.json` (Git 에 안 올림), 끄려면 `config.yaml` `weight_comp.enabled: false`.
- **실행**: 고른 단계를 이어서 실행합니다 (`run_cup.py --step` 과 같음). 자세별·구간 속도는 `data/pose_speeds.json` 에 남습니다.
- **결과 기록**: 실행 뒤 뚜껑·빨대가 떨어졌는지, 컵을 놓쳤는지 눌러 `data/trials.jsonl` 에 쌓습니다.
- 그 밖에 그리퍼 버튼, 컨베이어 벨트 버튼, 비전 자동 실행이 있습니다 (#100).
- **두 팔 캘리브레이션** (#112): 두 팔을 같은 자세로 맞춰 「기준 자세 기록」 → 「저장」하면, 따라하기가 기준 자세에서 리드암과 **같은 각도**로 움직입니다 (`data/leader_calibration.json`). 반대로 도는 관절은 「방향 반대」. 시작할 때 두 팔이 30° 넘게 다르면 시작하지 않습니다. 「로봇팔 가동범위도 새로 저장」을 켜면 베이스~손목 굽힘의 `calibration.json` min/max 를 다시 잽니다 (이전 값은 `.bak-…`, 저장된 자세가 달라지니 다시 티칭).
- **전체 속도** (#112): 슬라이더 값이 `data/speed.json` 에 남아 재시작해도 유지됩니다. 슬라이더 아래 "지금 적용 중" 줄이 초록(정한 값)·노랑(기본, 아주 느림)으로 보입니다.
- **자세 추가·삭제** (#112): 「＋ 자세 추가」로 단계(pick·lid·pour·drop)의 원하는 자리에 자세를 넣고, 왼쪽 체크박스 → 「선택 삭제」로 뺍니다 (`data/step_sequence.json`). 실행은 이 목록 순서를 따릅니다. 그리퍼·쏟기가 붙은 `home`, `grip_cup`(잡기), `pour_tilt`(쏟기), `paper_bin`(놓기)은 지울 수 없고, 지운 자세의 값은 `poses.json` 에 남습니다.

## 가져온 코드

`soarm/`(SDK)과 `model/`(kinematics.json, so101.urdf)은 이전 실습 저장소 `th2102da/so101-lab` 의 커밋 `c3c3cec` 에서 수정 없이 복사했습니다 (CLAUDE.md 4.6). 고칠 일이 생기면 이 저장소에서 고친 내용을 커밋 메시지에 적습니다.

캘리브레이션 파일 `data/calibration.json` 은 이 팔에서 직접 만든 값입니다 (2026-11-30 재측정, #27).
