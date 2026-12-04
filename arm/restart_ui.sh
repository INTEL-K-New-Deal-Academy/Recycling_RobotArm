#!/bin/bash
# 시험 화면 다시 켜기. 토크가 켜져 있거나 실행 중이면 하지 않는다 (끌 때 토크가 꺼져 팔이 처지므로)
cd "$(dirname "$0")"   # 이 스크립트가 있는 폴더 (Pi 시험 복사본: ~/arm-test)
busy=$(curl -s localhost:8001/api/state | python3 -c "import json,sys; d=json.load(sys.stdin); print(int(any(j[\"torque\"] for j in d[\"joints\"]) or bool(d[\"busy\"])))" 2>/dev/null)
if [ "$busy" = "1" ]; then echo "토크가 켜져 있거나 실행 중 — 다시 켜지 않음"; exit 1; fi
pkill -TERM -f "^python3 -u arm_ui.py"
for i in 1 2 3 4 5; do pgrep -f "^python3 -u arm_ui.py" >/dev/null || break; sleep 1; done
nohup python3 -u arm_ui.py > arm_ui.log 2>&1 &
sleep 3; pgrep -af "^python3 -u arm_ui.py" && echo "다시 켬"
