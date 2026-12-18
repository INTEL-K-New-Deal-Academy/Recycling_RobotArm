# interfaces — 신호 약속

담당: **C (이름, @yooneerum)** — 이 폴더는 C만 수정합니다. 바꿔야 하면 "팀 합의 필요"로 C에게 알려 주세요.

장비와 프로그램 사이에 주고받는 명령·결과의 주소와 형식을 한곳에 모읍니다. 다른 폴더의 코드는 이름을 문자열로 직접 쓰지 말고 여기 있는 상수를 가져다 씁니다.

## 장비 구성 (2026-12-01 결정)

```text
노트북 (제어 PC)                                        Raspberry Pi 5
├─ 비전 CAM 1   (vision/, 127.0.0.1:8765) ─┐
├─ 비전 로봇팔캠 (vision/, 127.0.0.1:8766) ─┤ GET /cup
│                                         ▼
└─ 메인 프로그램 (main/)          ── HTTP ──▶          팀 패널 (panel/panel.py, :8000)
                                                       ├─ 컨베이어 (GPIO17 → 릴레이)
                                                       └─ 로봇팔 (USB 시리얼)
```

- 통신은 모두 **HTTP**입니다 (2026-12-01 결정, ROS 2는 쓰지 않음). 노트북이 Windows이고 장비 사이 통신이 노트북 → Pi 한 방향뿐이라 HTTP로 충분합니다.
- 장비 사이: **노트북 → Pi** 한 방향 (아래 "노트북 → Pi").
- 노트북 안: 비전은 메인과 **별도 프로그램**으로 띄우고, 메인이 `127.0.0.1`로 최신 결과를 물어봅니다 (2026-12-03 결정, #74). 카메라는 비전 프로그램만 엽니다.
- 웹캠 2는 쓰지 않습니다 (2026-12-01 결정).

## 팀 패널 (점검용): 노트북 → Pi (HTTP) — 이슈 #40, #43

> 시연에서는 팀 패널이 아니라 **팔 시험 패널(`arm/arm_ui.py`, :8001)** 이 팔·벨트를 잡습니다 (#127). 아래는 점검할 때 손으로 켜는 팀 패널(`panel/panel.py`)의 주소입니다.

- 주소: `http://192.168.0.114:8000` — 바뀌면 환경변수 `PI_HOST`, `PI_PORT`로 덮어씁니다.
- 코드에서는 [pi_http.py](pi_http.py)의 `PiClient`로 상태와 벨트만 다룹니다 (`status()`, `belt_on()`, `belt_off()`). 팔 명령(멈춤·토크·다시 연결)은 팀 패널 화면에서만 씁니다.
- 벨트 속도는 고정입니다. 켜기/끄기만 있습니다.

| 방법 | 주소 | 본문 | 하는 일 |
|---|---|---|---|
| GET | `/api/status` | — | 벨트·팔·Pi 상태 |
| POST | `/api/belt` | `{"on": true\|false}` | 벨트 켜기/끄기 |
| POST | `/api/stop` | `{}` | 팔 그 자리에서 멈춤 |
| POST | `/api/torque` | `{"on": bool, "joint": 1~6\|"all"}` | 토크 켜기/끄기 |
| POST | `/api/reconnect` | `{}` | 팔 다시 연결 |

POST 응답: 성공 `200 {"ok": true, "msg": ...}`, 실패 `400 {"ok": false, "msg": 이유}` (`PiError`로 올라옵니다).

연결 확인 (저장소 루트, Pi에서 팀 패널이 켜져 있어야 함):

```powershell
python -m interfaces.pi_http                # 상태만 읽기 (아무것도 움직이지 않음)
python -m interfaces.pi_http --belt-test 1  # 벨트 1초 켰다 끄기
```

## 정한 것: 노트북 → Pi 팔 시험 패널 (HTTP) — 이슈 #108

사용자 콘솔(`main/console`)은 팔을 **팔 시험 패널**(`arm/arm_ui.py`, `http://192.168.0.114:8001`, A·C 관리)에 단계 이름만 보내 움직입니다. 자세·자세별 속도·그리퍼 힘은 팔 시험 패널에 티칭한 값 그대로 쓰이고, 콘솔에서는 바꿀 수 없습니다 (2026-12-07 C 결정).

- 코드에서는 [pi_http.py](pi_http.py)의 `ArmTestClient`만 씁니다 (`state()`, `connect()`, `run(steps)`, `stop()`, `torque(on, joint=None)`, `belt(on)`). 포트는 환경변수 `ARM_TEST_PORT`로 덮어씁니다.
- 팔 시험 패널이 팔을 잡으면(`connect`) 팀 패널(:8000)은 멈추고, 그동안 벨트(GPIO17)도 팔 시험 패널이 켜고 끕니다. 「팔 놓기」는 팔만 놓고 팀 패널을 켜지 않습니다 (팀 패널은 필요할 때 손으로 켬, #127).

| 방법 | 주소 | 본문 | 하는 일 |
|---|---|---|---|
| GET | `/api/state` | — | 연결·실행 중(`busy`)·관절 토크·단계별 자세(`step_poses`)·마지막 실행 결과(`last_run.end`)·기록(`log`)·벨트(`belt_on`)·벨트 연결 감시(`belt_watch`, #165) |
| POST | `/api/connect` | `{"stop_panel": true}` | 팀 패널을 멈추고 팔 잡기 |
| POST | `/api/run` | `{"steps": ["pick", ...], "slow": false}` | 티칭한 단계 실행 (drop 뒤에는 대기 자세가 붙음) |
| POST | `/api/stop` | `{}` | 그 자리에서 멈춤 (토크 유지) |
| POST | `/api/torque` | `{"on": bool, "joint": 1~6}` (`joint` 없으면 모든 관절) | 토크 켜기/끄기. 콘솔 「컵 꺼내기」는 `joint: 6`(그리퍼만) |
| POST | `/api/belt_set` | `{"on": bool}` | 벨트 켜기/끄기 |

POST 응답: 항상 `200 {"ok": bool, "msg"}` — `ok: false`면 `PiError`로 올라옵니다.

## 정한 것: 비전 → 메인 (노트북 안 HTTP) — 이슈 #74

비전 프로그램(D 관리)이 카메라마다 작은 HTTP 서버를 띄우고, 메인은 최신 판별 결과를 `GET`으로 물어봅니다.

- 코드에서는 [vision/vision_client.py](../vision/vision_client.py)의 `VisionClient`를 씁니다 (D 관리, #76). 비전 없이 흐름을 볼 때는 `FakeVisionClient`를 씁니다.
  - `VisionClient.from_config("cam1")` / `from_config("arm_cam")` — 포트·기준값은 [vision/config.yaml](../vision/config.yaml)의 `vision_runtime`에서 읽습니다.
  - 원본 읽기: `get_cup()` (아래 12키 딕셔너리). 간편 함수: `is_registered_cup()`, `is_other_trash()`, `has_lid()`, `cup_offset()`.
  - 연결 실패는 `VisionError`로 올라옵니다.
- 메인은 `127.0.0.1`로 접속합니다. 비전 서버는 `0.0.0.0`으로 열려 있어 같은 와이파이의 팀원 노트북도 `http://<노트북 IP>:8765/cup`으로 볼 수 있습니다 (`vision/config.yaml`의 `host`).
- 연결 확인: `python -m vision.vision_client --watch` (CAM 1), `--role arm_cam` (로봇팔캠)

| 방법 | 주소 | 카메라 | 하는 일 |
|---|---|---|---|
| GET | `http://127.0.0.1:8765/cup` | CAM 1 웹캠 1 | 컵 도착, 등록한 컵인지 |
| GET | `http://127.0.0.1:8766/cup` | 로봇팔 카메라 | 뚜껑 유무, 컵 위치(티칭 위치와 차이). 응답 형식은 CAM 1과 같은 12키 |
| POST | `http://127.0.0.1:8765/bg` | CAM 1 | (선택) 빈 화면 다시 기억 |

### 응답: 고정 12키 JSON

```json
{
  "status": "paper_cup_with_lid",
  "is_cup": true,
  "has_lid": true,
  "stable": true,
  "confidence": 0.88,
  "bbox": [120, 95, 240, 290],
  "center_px": [180.0, 192.5],
  "center_norm": [0.281, 0.401],
  "width": 120,
  "height": 195,
  "age_sec": 0.12,
  "seq": 7
}
```

| 키 | 형식 | 뜻 |
|---|---|---|
| `status` | `str` | 등록 슬롯 이름(`paper_cup_with_lid`, `paper_cup_no_lid` 등) / `OTHER_TRASH` / `EMPTY` / `UNKNOWN` |
| `is_cup` | `bool` | 등록한 음료 컵이면 `true` |
| `has_lid` | `bool \| null` | `is_cup`이 `true`일 때 뚜껑 유무, 그 외 `null` |
| `stable` | `bool` | 같은 판별이 연속 3회 나오면 `true`. **메인은 `stable`이 `true`일 때만 명령을 보냅니다** |
| `confidence` | `float` | 0.0~1.0 확신도. 0.5 미만은 비전이 자동으로 `OTHER_TRASH` 처리 |
| `bbox` | `[x0, y0, x1, y1] \| null` | 원본 프레임 기준 물체 박스 (px) |
| `center_px` | `[cx, cy] \| null` | 물체 중심 (px) |
| `center_norm` | `[nx, ny] \| null` | 정규화 중심 (0.0~1.0). 로봇팔캠에서 티칭 위치와 차이를 구할 때 씀 |
| `width`, `height` | `int` | 물체 크기 (px, 없으면 `0`) |
| `age_sec` | `float` | 마지막 판별 뒤 지난 시간(초). 1.5초를 넘거나 팔 이동·빈 화면 재기억 중이면 비전이 `UNKNOWN`, `stable: false`로 바꿈 |
| `seq` | `int` | 물체 번호. 새 물체가 확정될 때마다 1 늘어남 (빈 화면 뒤 새 물체, 중심이 0.30 이상 이동, 기타 쓰레기 → 컵으로 바뀜). **같은 물체면 그대로** |

- 떨림 처리(연속 3회)와 오래된 결과 처리(`age_sec`)는 **비전 쪽**에서 합니다. 메인은 받은 값을 그대로 판단에 씁니다.
- 같은 컵을 두 번 세지 않는 것은 `seq`로 합니다 (2026-12-03, #76). 메인은 마지막으로 처리한 `seq`만 기억합니다.

### 로봇팔캠 위치 차이

`cup_offset()`이 `((dx, dy), ok)`를 돌려줍니다.
- `dx`, `dy`: 티칭 때 컵 중심(`ref_center_norm`)과 지금 중심의 차이 (정규화 0~1 단위)
- `ok`: 차이가 `max_offset_norm`(기본 0.15) 이내면 `true`. `false`면 너무 많이 틀어진 것 → 작업자 알림
- 두 기준값은 `vision/config.yaml`의 `vision_runtime.arm_cam`에 있습니다 (`ref_center_norm`은 실기 확인 필요).

### 메인 판단 기준 (CAM 1)

| 조건 | 메인이 하는 일 |
|---|---|
| `stable` 이고 `is_cup` 이고 `seq`가 마지막으로 처리한 번호와 다름 | 벨트 정지(`pi.belt_off()`) → 로봇팔캠으로 `has_lid`·`cup_offset()` 확인 |
| `stable` 이고 `is_cup` 이지만 `seq`가 이미 처리한 번호 | 같은 컵 — 다시 세지 않음 |
| `stable` 이고 `status == "OTHER_TRASH"` | 기타 쓰레기, 벨트 그대로 통과 |
| `status`가 `EMPTY`·`UNKNOWN`, 또는 `stable`이 `false` | 대기 |

### 아직 정하지 않은 것 (TBD)
- **로봇팔캠 잡기 성공·뚜껑 열림:** 비전이 JSON으로 내보내기로 함 (2026-12-03 D 답변). 키 이름·값은 그리퍼 교체(#72) 뒤 정해서 여기 추가합니다. 확정은 #59.
- **`(dx, dy)` → 팔 미세조정 값:** 정규화 차이를 `/api/skill`의 `offset`(관절 각도 또는 mm)으로 바꾸는 방법과 담당을 A·D와 정합니다 (비전 쪽 `dtra_teach.cup_transport`, 팀 합의 필요).

## 지킬 규칙
- GPIO17(벨트)과 로봇팔 USB 포트는 **한 번에 한 프로그램만** 잡습니다 (2026-12-09 변경, #127). 시연에서는 팔 시험 패널(:8001)이 잡고, 팀 패널(:8000)은 점검할 때만 손으로 켭니다. 노트북 프로그램은 위 HTTP 명령으로 부릅니다.
- 팀 패널과 팔 포트를 여는 다른 프로그램(실험용 화면 등)을 같이 켜지 않습니다. 포트를 같이 열면 오류 없이 통신이 섞입니다.
- 카메라는 **비전 프로그램만** 엽니다. 메인은 카메라를 직접 열지 않고 위 `GET /cup`으로 결과를 받습니다.
- 메인은 시작할 때 비전 두 곳(`8765`, `8766`)과 Pi 팀 패널(`8000`)이 응답하는지 먼저 확인하고, 하나라도 안 되면 시작하지 않습니다.
- 메인 프로그램이 Ctrl+C로 끝나면 벨트 정지 명령을 먼저 보낸 뒤 로봇팔을 대기 자세 → 토크 끄기로 멈춥니다.
- **벨트 연결 감시** (#165): `/api/belt_set`으로 밖에서 켠 벨트는, 켠 쪽(주소 + User-Agent가 같은 요청)이 `arm/config.yaml`의 `belt_watchdog_sec`(기본 5초) 동안 아무 요청도 보내지 않으면 팔 시험 패널이 스스로 끕니다. 콘솔은 1초마다 `/api/state`를 묻으므로, 콘솔이 죽거나 와이파이가 끊기면 몇 초 안에 벨트가 멈춥니다.
  - 팔 시험 패널의 「비전 자동 실행」처럼 Pi 안에서 켠 벨트는 감시하지 않습니다.
  - `/api/state`의 `belt_watch`: `sec`(감시 시간, 0이면 끔), `watching`(지금 감시 중), `stops`(스스로 끈 횟수), `last`(마지막으로 끈 시각·이유).
  - 콘솔은 운전 중 `stops`가 늘어난 것을 보면 운전을 멈추고 화면에 이유를 띄웁니다 (벨트가 서 있는데 컵을 계속 기다리지 않게).
  - 같은 노트북 브라우저로 팔 시험 화면(:8001)을 열어 두어도 User-Agent가 달라 콘솔 대신 살아 있다고 치지 않습니다.

## 정할 것
- 노트북 → Pi 로봇팔: **단계 이름만 보낸다**로 결정 (2026-12-01). 예: `POST /api/skill {"name": "pick" | "remove_lid" | "pour" | "drop" | "home", "offset": 미세조정 값}` → 팀 패널이 `arm/cup_arm.py` 함수를 실행하고 끝나면 응답. 주소·본문·응답 형식은 패널 구현(#42)과 함께 확정합니다 (TBD).
- 비전 → 메인: 위 "비전 → 메인"의 TBD 두 가지 (잡기 성공·뚜껑 열림 키, 미세조정 값 변환)
- (정해짐, 2026-12-01) 재시도 횟수: 컵 잡기·뚜껑 열기 최대 3회, 그래도 안 되면 작업자에게 알림. 횟수는 설정값으로 둡니다. 거름망 통에 쏟기는 다시 하지 않습니다 (2026-12-04).
