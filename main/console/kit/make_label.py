"""키트 스티커용 QR (#177) — 휴대폰 카메라로 찍으면 Pi 핫스팟에 붙고, 콘솔이 자동으로 뜬다.

사용 (segno 필요: pip install segno — 순수 파이썬, 다른 의존성 없음)
    python main/console/kit/make_label.py robot_state/hotspot.env            # → robot_state/kit_label.html, kit_wifi_qr.png
    python main/console/kit/make_label.py hotspot.env --out 폴더

hotspot.env 는 Pi 에서 kit/hotspot.sh install 이 만든다 (SSID=…, PSK=…). 비밀번호가 들어 있으므로
만든 스티커 파일도 Git 에 올리지 않는다 (기본 출력 위치 robot_state/ 는 .gitignore).
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

PORTAL_URL = "http://10.42.0.1/"


def wifi_qr_text(ssid: str, psk: str) -> str:
    esc = lambda s: "".join("\\" + c if c in '\\;,:"' else c for c in s)   # noqa: E731 — Wi-Fi QR 규격의 특수문자
    return f"WIFI:T:WPA;S:{esc(ssid)};P:{esc(psk)};;"


def read_env(path: Path) -> dict:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip("'\"")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="키트 스티커 QR 만들기 (#177)")
    ap.add_argument("env", type=Path, help="hotspot.env (SSID=, PSK=)")
    ap.add_argument("--out", type=Path, default=None, help="저장 폴더 (기본: env 파일 폴더)")
    args = ap.parse_args(argv)

    import segno

    env = read_env(args.env)
    ssid, psk = env["SSID"], env["PSK"]
    out = args.out or args.env.parent
    out.mkdir(parents=True, exist_ok=True)

    wifi = segno.make(wifi_qr_text(ssid, psk), error="m")
    url = segno.make(PORTAL_URL, error="m")
    wifi.save(out / "kit_wifi_qr.png", scale=12, border=2)
    page = f"""<!doctype html><meta charset="utf-8"><title>CGB 키트 스티커</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;margin:24px}}.card{{display:inline-block;border:2px solid #16181d;border-radius:16px;padding:20px 24px;text-align:center}}
h1{{font-size:22px;margin:0 0 4px}}.qr svg{{width:220px;height:220px}}.small{{color:#555;font-size:13px}}.row{{display:flex;gap:24px;align-items:flex-start}}</style>
<div class="card"><h1>CGB 분리수거 로봇</h1><div>휴대폰 카메라로 찍으면 콘솔이 열립니다</div>
<div class="row"><div class="qr">{wifi.svg_inline(scale=1)}<div><b>① 로봇 Wi-Fi 연결</b></div></div>
<div class="qr">{url.svg_inline(scale=1)}<div><b>② 안 열리면 이것도</b></div></div></div>
<div class="small">Wi-Fi {html.escape(ssid)} · 비밀번호 {html.escape(psk)} · 주소 {PORTAL_URL}<br>
다 쓰면 화면의 「연결 끝내기」를 누르거나 화면을 닫으세요. 휴대폰이 원래 Wi-Fi·데이터로 돌아갑니다.</div></div>"""
    (out / "kit_label.html").write_text(page, encoding="utf-8")
    print(f"저장: {out / 'kit_label.html'}, {out / 'kit_wifi_qr.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
