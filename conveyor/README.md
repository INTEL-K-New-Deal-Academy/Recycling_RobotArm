# conveyor — 컨베이어·기구

담당: **B (재상, @ijaesang807-tech)**

컨베이어 벨트 조립과 **Raspberry Pi GPIO → 릴레이** 제어 코드를 맡습니다. (아두이노는 쓰지 않음)

## 현재 구성 (2026-11-30 확인)
| 항목 | 내용 |
|---|---|
| 제어 보드 | Raspberry Pi 5 (GPIO17) |
| 릴레이 | 1채널 릴레이 모듈 (JQC-3FF-S-Z, 코일 5VDC) |
| 전원 | VuPOWER K6003D 벤치 전원 P1 채널, 24.0V |
| 모터 | 컨베이어 일체형 DC 모터 (M+ / GND 2선, 정확한 모델 미확인) |

## 배선
- Pi → 릴레이: 5V(2번 핀) → VCC, GND(6번 핀) → GND, GPIO17(11번 핀) → IN
- 24V 쪽: 전원 P1+ → 릴레이 COM → 릴레이 NO → 모터 M+
- 모터 GND → 전원 P1−

## 파일
- `relay.py`: 3초 ON / 2초 OFF 반복 동작 테스트
- `app.py`: 테스트용 웹 제어 페이지 (포트 5000) — 켜기 / 끄기 / 느리게(펄스, 2초 주기)

## 실행
```bash
sudo apt install -y python3-flask   # 처음 한 번
python3 conveyor/relay.py           # 동작 테스트 (Ctrl+C로 정지)
python3 conveyor/app.py             # 브라우저에서 http://<Pi IP>:5000
```

## 주의
- 릴레이는 켜기/끄기만 됨. 펄스 모드는 릴레이 수명 때문에 주기 2초 이상 유지
- 전원장치 24V 넘기지 않기, 선 연결은 OUTPUT OFF 상태에서

## 할 일
- 장비 배치(로봇팔·웹캠과의 위치) 실험
- 벨트 정지·출발을 함수 하나로 정리 (명령 형식 정해지면 맞춤)
- 모터 라벨 확인해서 모델·정격 기록

## 보류
- Pi ↔ 제어 PC 연결 방식, 명령 형식 (C와 `interfaces/`에서 정함)
- 어느 Pi에 연결할지
- 속도 조절 방법
- 컵 도착 감지 방법