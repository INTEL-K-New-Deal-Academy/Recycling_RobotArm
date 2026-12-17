# 발표용 최종 자세 (demo-final)

2026-12-18 발표 시연에 쓴 로봇팔 실측값의 스냅숏입니다 (#197).
Pi의 `arm/data/`에 있는 운전 파일은 `.gitignore`로 빠져 있으므로, 기록과 복구용으로 따로 남깁니다.
이 폴더의 파일은 운전에 직접 쓰이지 않습니다.

| 파일 | Pi 원본 | 내용 |
|---|---|---|
| `poses.json` | `data/pose_sets/찐찐최종_뚜껑없는상황포함_수정_1217.json` (= 12/17 `data/poses.json`) | 자세 18개, 관절 1~6 정규화 값 |
| `step_sequence.json` | `data/step_sequence.json` | 단계별 자세 순서 (pick 4 · lid 4 · pour 3 · drop 3) |
| `speed.json` | `data/speed.json` | 전체 속도 45% |

- 자세별 속도(`data/pose_speeds.json`)는 비어 있어 넣지 않았습니다.
- 그리퍼는 자세의 관절 6 값이 아니라 `arm/config.yaml`의 `gripper` 값(open 90 / hold 44 / release 90 %)으로 움직입니다.
- 자세 세트 이력: 12/8 새시도4 → 12/10 찐최종_임 → 12/11 찐찐최종(`pour_pre_ready` 추가) → 12/17 수정_1217(`hook_engage` 관절 3·4 조정, 그리퍼 값).

## Pi에 되돌려 넣기

팔 토크를 끈 뒤 Pi에서 실행합니다. 지금 운전 파일은 먼저 백업합니다.

```bash
cd ~/Recycling_RobotArm/arm
cp data/poses.json data/poses.json.bak-$(date +%m%d-%H%M)
cp presets/demo-final/poses.json data/poses.json
cp presets/demo-final/step_sequence.json presets/demo-final/speed.json data/
./restart_ui.sh
```
