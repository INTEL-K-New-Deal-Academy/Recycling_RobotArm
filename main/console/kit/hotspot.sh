#!/usr/bin/env bash
# Pi 핫스팟 키트 (#177) — Pi 가 Wi-Fi 를 직접 열고, 휴대폰이 QR 로 붙으면 콘솔이 자동으로 뜬다.
#
#   sudo main/console/kit/hotspot.sh install     한 번만: 핫스팟 설정·DNS·80포트·내보내기 도구·콘솔 자동 실행 설치 (Wi-Fi 는 그대로)
#   sudo main/console/kit/hotspot.sh on [분]      지금 핫스팟 켜기. [분]을 주면 그 시간 뒤 원래 Wi-Fi 로 저절로 돌아감 (시험용)
#   sudo main/console/kit/hotspot.sh off         핫스팟 끄고 원래 Wi-Fi 로 돌아가기
#   sudo main/console/kit/hotspot.sh boot-on     Pi 를 켜면 핫스팟으로 시작 (키트 모드)
#   sudo main/console/kit/hotspot.sh boot-off    Pi 를 켜면 원래 Wi-Fi 로 시작
#   main/console/kit/hotspot.sh status | info    상태 / SSID·비밀번호·QR 문자열
#
# 주의: Pi 의 Wi-Fi 칩은 하나라서 핫스팟을 켜면 원래 Wi-Fi(교육장 등)가 끊긴다 → SSH·VS Code 도 끊긴다.
#       핫스팟에 노트북을 붙이면 ssh intel@10.42.0.1 로 다시 들어갈 수 있다.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
CON=cgb-hotspot
IFACE=wlan0
ADDR=10.42.0.1
ENVF="$REPO/robot_state/hotspot.env"          # SSID·비밀번호 — Git 에 올리지 않는다 (robot_state/ 는 .gitignore)
CONSOLE_ENV="$REPO/robot_state/console.env"   # 콘솔 현장 옵션 (카메라 번호 등)
PREV=/run/cgb-prev-wifi                       # 핫스팟 켜기 전 Wi-Fi 연결 이름
OWNER=${SUDO_USER:-$(stat -c %U "$REPO")}

need_root() { [ "$(id -u)" = 0 ] || { echo "sudo 로 실행해 주세요: sudo $0 $*" >&2; exit 1; }; }

kit_no() {
	# 키트 번호 = Pi 고유 일련번호에서 뽑은 숫자 4자리. Wi-Fi 이름(No.)과 콘솔 등록키에 같이 쓴다.
	# 일련번호 끝 4자리가 숫자면 그대로(예: …1435 → 1435), 영문자가 섞이면 끝 8자리를 10진수로 바꾼 뒤 끝 4자리
	local serial tail4
	serial=$(tr -d '\0' </proc/device-tree/serial-number 2>/dev/null || true)
	tail4=${serial: -4}
	if [[ $tail4 =~ ^[0-9]{4}$ ]]; then echo "$tail4"
	elif [[ ${serial: -8} =~ ^[0-9a-fA-F]{8}$ ]]; then printf '%04d\n' $(( 16#${serial: -8} % 10000 ))
	else tr -dc '0-9' </dev/urandom | head -c 4; echo
	fi
}

load_env() {
	if [ ! -f "$ENVF" ]; then
		local kit psk
		kit=$(kit_no)
		psk=$(tr -dc 'abcdefghjkmnpqrstuvwxyz23456789' </dev/urandom | head -c 10 || true)
		mkdir -p "$(dirname "$ENVF")"
		# SSID 는 휴대폰 알림·창 맨 위에 그대로 보인다
		printf "KIT_NO='%s'\nSSID='%s'\nPSK='%s'\n" "$kit" "CGB 콘솔 - No. $kit" "$psk" >"$ENVF"
		chown "$OWNER": "$ENVF"; chmod 600 "$ENVF"
		echo "새 핫스팟 이름·비밀번호를 만들었습니다: $ENVF"
	fi
	# shellcheck disable=SC1090
	. "$ENVF"
	if [ -z "${KIT_NO:-}" ]; then          # 예전 형식(KIT_NO 없음): Wi-Fi 이름 끝 숫자 4자리를 키트 번호로
		KIT_NO=$(grep -oE '[0-9]{4}$' <<<"$SSID" || kit_no)
		printf "KIT_NO='%s'\n" "$KIT_NO" >>"$ENVF"
	fi
}

do_install() {
	need_root install
	load_env
	# 1) 핫스팟 연결 설정 (켜지는 않는다). 2.4GHz·WPA2(AES) — 오래된 휴대폰도 붙게
	nmcli con delete "$CON" >/dev/null 2>&1 || true
	nmcli con add type wifi ifname "$IFACE" con-name "$CON" autoconnect no ssid "$SSID" \
		802-11-wireless.mode ap 802-11-wireless.band bg 802-11-wireless.channel 6 \
		ipv4.method shared ipv4.addresses "$ADDR/24" ipv6.method disabled \
		wifi-sec.key-mgmt wpa-psk wifi-sec.psk "$PSK" wifi-sec.proto rsn \
		wifi-sec.pairwise ccmp wifi-sec.group ccmp \
		connection.autoconnect-priority 100 >/dev/null
	# 2) 핫스팟 DNS: 모든 이름 → Pi. 휴대폰의 인터넷 확인 요청이 콘솔에 닿게 한다
	mkdir -p /etc/NetworkManager/dnsmasq-shared.d
	echo "address=/#/$ADDR" >/etc/NetworkManager/dnsmasq-shared.d/cgb-captive.conf
	# 3) 80 포트 → 콘솔(8080), 내보낸 휴대폰 잠시 막기
	install -m 644 "$HERE/cgb-captive.nft" /etc/cgb-captive.nft
	cat >/etc/systemd/system/cgb-captive.service <<-EOF
	[Unit]
	Description=CGB hotspot captive rules (#177)
	After=network-pre.target
	[Service]
	Type=oneshot
	RemainAfterExit=yes
	ExecStart=/usr/sbin/nft -f /etc/cgb-captive.nft
	ExecStop=/usr/sbin/nft delete table inet cgb_captive
	[Install]
	WantedBy=multi-user.target
	EOF
	# 4) 콘솔이 휴대폰을 내보낼 때 쓰는 도구 (콘솔 사용자에게 이 도구만 sudo 허용)
	install -m 755 "$HERE/cgb-kick" /usr/local/sbin/cgb-kick
	echo "$OWNER ALL=(root) NOPASSWD: /usr/local/sbin/cgb-kick" >/etc/sudoers.d/cgb-kick
	chmod 440 /etc/sudoers.d/cgb-kick
	visudo -cf /etc/sudoers.d/cgb-kick >/dev/null
	# 5) 콘솔 자동 실행
	sed -e "s#@REPO@#$REPO#g" -e "s#@OWNER@#$OWNER#g" "$HERE/cgb-console.service" >/etc/systemd/system/cgb-console.service
	if [ ! -f "$CONSOLE_ENV" ]; then
		cat >"$CONSOLE_ENV" <<-'EOF'
		# 콘솔 현장 옵션 (cgb-console.service 가 읽음). 카메라 번호는 장치를 다시 꽂으면 바뀔 수 있다
		# TODO: 실기 확인 필요 — 2026-12-14 확인 값: CAM 1(C270)=2, 팔캠=0
		CONSOLE_ARGS=--camera 2 --arm-camera 0
		EOF
		chown "$OWNER": "$CONSOLE_ENV"
	fi
	# 콘솔 등록키 = 키트 번호 (Wi-Fi 이름의 No. 뒤 4자리와 같다)
	sed -i '/^CONSOLE_KEY=/d' "$CONSOLE_ENV"
	echo "CONSOLE_KEY=$KIT_NO" >>"$CONSOLE_ENV"
	systemctl daemon-reload
	systemctl enable --now cgb-captive.service >/dev/null
	systemctl enable cgb-console.service >/dev/null
	echo "설치 끝. 콘솔은 다음 부팅부터 자동으로 켜집니다 (지금 켜기: sudo systemctl start cgb-console)."
	echo "핫스팟은 아직 꺼져 있습니다. 켜기: sudo $0 on 10   (10분 뒤 원래 Wi-Fi 로 돌아감)"
	info
}

on() {
	need_root on
	load_env
	local cur
	cur=$(nmcli -t -f NAME,TYPE,DEVICE con show --active | awk -F: -v d="$IFACE" '$3 == d && $2 ~ /wireless/ {print $1}' | head -n 1)
	if [ -n "$cur" ] && [ "$cur" != "$CON" ]; then echo "$cur" >"$PREV"; fi
	if [ -n "${1:-}" ]; then
		systemctl stop cgb-hotspot-revert.timer cgb-hotspot-revert.service >/dev/null 2>&1 || true
		systemctl reset-failed cgb-hotspot-revert.timer cgb-hotspot-revert.service >/dev/null 2>&1 || true
		systemd-run --quiet --unit cgb-hotspot-revert --on-active="${1}m" "$HERE/hotspot.sh" off
		echo "${1}분 뒤 원래 Wi-Fi(${cur:-자동})로 돌아갑니다."
	fi
	echo "핫스팟을 켭니다: $SSID (이 SSH 는 곧 끊깁니다)"
	nmcli con up "$CON" >/dev/null
}

off() {
	need_root off
	nmcli con down "$CON" >/dev/null 2>&1 || true
	if [ -s "$PREV" ] && nmcli con up "$(cat "$PREV")" >/dev/null 2>&1; then
		echo "원래 Wi-Fi 로 돌아갔습니다: $(cat "$PREV")"
	else
		nmcli dev connect "$IFACE" >/dev/null 2>&1 || true
		echo "핫스팟을 껐습니다. 저장된 Wi-Fi 에 자동으로 붙습니다."
	fi
}

boot() {
	need_root "boot-$1"
	nmcli con mod "$CON" connection.autoconnect "$1"
	[ "$1" = yes ] && echo "Pi 를 켜면 핫스팟으로 시작합니다." || echo "Pi 를 켜면 원래 Wi-Fi 로 시작합니다."
}

info() {
	[ -r "$ENVF" ] || { echo "아직 설치 전입니다 (sudo $0 install)" >&2; exit 1; }
	# shellcheck disable=SC1090
	. "$ENVF"
	echo "키트 번호:  ${KIT_NO:-?} (콘솔 등록키)"
	echo "핫스팟 이름: $SSID"
	echo "비밀번호:   $PSK"
	echo "Wi-Fi QR:   WIFI:T:WPA;S:$SSID;P:$PSK;;"
	echo "콘솔 주소:  http://$ADDR/"
}

status() {
	echo "== 지금 Wi-Fi"; nmcli -t -f NAME,TYPE,DEVICE con show --active | grep -E ":$IFACE$" || echo "(없음)"
	echo "== 부팅 때 핫스팟: $(nmcli -g connection.autoconnect con show "$CON" 2>/dev/null || echo 설치 전)"
	echo "== 서비스"; for s in cgb-console cgb-captive arm-ui; do printf '%-12s %s\n' "$s" "$(systemctl is-active $s 2>/dev/null || true)"; done
	echo "== 핫스팟에 붙은 기기"; /usr/sbin/iw dev "$IFACE" station dump 2>/dev/null | awk '/^Station/ {print $2}' || true
}

case "${1:-}" in
	install) do_install ;;
	on) on "${2:-}" ;;
	off) off ;;
	boot-on) boot yes ;;
	boot-off) boot no ;;
	info) info ;;
	status) status ;;
	*) sed -n '2,12p' "$0"; exit 1 ;;
esac
