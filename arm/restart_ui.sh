#!/bin/bash
# 시험 화면 다시 켜기 (Pi). 토크가 켜져 있거나 실행 중이면 하지 않는다 — 끌 때 토크가 꺼져 팔이 처지므로
# Pi 에서는 arm-ui systemd 서비스(arm-ui.service)로 돈다
busy=$(curl -s localhost:8001/api/state | python3 -c "import json,sys; d=json.load(sys.stdin); print(int(any(j[\"torque\"] for j in d[\"joints\"]) or bool(d[\"busy\"])))" 2>/dev/null)
if [ "$busy" = "1" ]; then echo "토크가 켜져 있거나 실행 중 — 다시 켜지 않음 (팔을 받친 뒤 화면에서 「팔 놓기」)"; exit 1; fi
sudo systemctl restart arm-ui && sleep 3 && systemctl is-active arm-ui && echo "다시 켬: http://$(hostname -I | cut -d' ' -f1):8001"
