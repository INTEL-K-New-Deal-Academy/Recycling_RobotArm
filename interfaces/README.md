# interfaces — 신호 약속

담당: **C (이름, @yooneerum)** — 이 폴더는 C만 수정합니다. 바꿔야 하면 "팀 합의 필요"로 C에게 알려 주세요.

장비 사이에 주고받는 명령과 토픽의 이름·형식을 한곳에 모읍니다. 다른 폴더의 코드는 이름을 문자열로 직접 쓰지 말고 여기 있는 상수를 가져다 씁니다.

## 정한 것: 노트북 ↔ Pi (HTTP, 임시) — 이슈 #43

노트북(제어 PC, CAM 1·CAM 2 연결)이 Pi(`recycle-pi`, 로봇팔·컨베이어 연결)에서 실행 중인 패널(`panel/panel.py`)에 HTTP로 명령합니다.
노트북이 Windows라 ROS 2 대신 우선 HTTP를 씁니다. ROS 2로 옮길지는 나중에 정합니다.

- 주소: `http://192.168.0.114:8000` — 바뀌면 환경변수 `PI_HOST`, `PI_PORT`로 덮어씁니다.
- 코드에서는 [pi_http.py](pi_http.py)의 `PiClient`만 씁니다 (`belt_on()`, `belt_off()`, `arm_stop()`, `torque()`, `status()`).

| 방법 | 주소 | 본문 | 하는 일 |
|---|---|---|---|
| GET | `/api/status` | — | 벨트·팔·Pi 상태 |
| POST | `/api/belt` | `{"on": true\|false}` | 벨트 켜기/끄기 |
| POST | `/api/stop` | `{}` | 팔 그 자리에서 멈춤 |
| POST | `/api/torque` | `{"on": bool, "joint": 1~6\|"all"}` | 토크 켜기/끄기 |
| POST | `/api/reconnect` | `{}` | 팔 다시 연결 |
| POST | `/api/sim` | `{"action": "step"\|"reset"\|"cancel", "dir": 1\|-1, "speed": 60\|200}` | 전체 흐름 시뮬레이션 |

POST 응답: 성공 `200 {"ok": true, "msg": ...}`, 실패 `400 {"ok": false, "msg": 이유}` (`PiError`로 올라옵니다).

연결 확인 (저장소 루트, Pi에서 패널이 켜져 있어야 함):

```powershell
python -m interfaces.pi_http                # 상태만 읽기 (아무것도 움직이지 않음)
python -m interfaces.pi_http --belt-test 1  # 벨트 1초 켰다 끄기
```

- 노트북 프로그램이 죽어도 Pi의 벨트는 마지막 상태 그대로입니다. 멈춤 안전장치(일정 시간 명령이 없으면 벨트 끄기)는 아직 없습니다.

## 정할 것 (TBD)
- 제어 PC ↔ 로봇팔: 작업 시작, 작업 완료 신호 (집기·분리 동작 단위 명령)
- 비전 → 제어 PC: 컵 도착, 컵 위치·자세, 뚜껑 유무
- ROS 2 토픽 이름과 QoS (`ROS_DOMAIN_ID=4`)
