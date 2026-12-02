"""로봇팔 카메라 실시간 패널 — 브라우저 한 화면에 ① 카메라 화면 ② 무엇으로 인식했는지 ③ 팔이 무엇을 하는지.

    python -m vision.cam_panel --camera 2            # 노트북에서 (브라우저가 자동으로 열림)
    python -m vision.cam_panel --camera 2 --fake-cam # 카메라 없이 화면 구성만 확인
    python -m vision.cam_panel --camera 0 --host 0.0.0.0   # 라즈베리파이에서 띄우고 노트북 브라우저로 보기

- ① 카메라: MJPEG 실시간 스트림. 인식한 물체에 상자·이름을 겹쳐 그린다.
- ② 인식: `vision.enroll_cups` 로 등록한 컵 기억(robot_state/memory/cup_bank.npz)으로 학습 없이 판별한다.
     팔이 움직이는 동안은 화면 전체가 바뀌어 배경 비교가 의미 없으므로 판별을 쉰다.
- 메인 프로그램용: GET http://<노트북>:8765/cup → {"status": "paper_cup_with_lid", "has_lid": true,
     "confidence": 0.93, "stable": true, ...}  (stable = 같은 판별이 연속 3번, 약 1초)
     카메라 두 대면 패널을 두 개 띄운다: 캠1 --port 8765, 암캠 --port 8766 --bank robot_state/memory/grip_bank.npz
- ③ 행동: `vision.run_dtra_arm` 이 남기는 robot_state/arm_status.json 을 읽어 현재 단계·자세·관절 명령을 보여 준다.
     (팔 포트는 열지 않는다 — 구동 프로그램과 포트를 다투지 않음)
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

STATUS = Path("robot_state/arm_status.json")
CUP_BANK = Path("robot_state/memory/cup_bank.npz")
MOVING_SEC = 1.5          # 상태 파일이 이 시간 안에 바뀌었으면 "움직이는 중"

SKILL_KO = {"pick": "컵 집기", "lid": "뚜껑 벗기기", "pour": "음료 붓기", "drop": "컵 버리기", "home": "대기 자세로", "babble": "옹알이 (스스로 학습 중)", "test": "학습 시험 (그냥 vs 보정)"}
STATUS_KO = {"EMPTY": "비어 있음", "OTHER_TRASH": "기타 쓰레기 (집지 않음)"}


def _unknown_cup() -> dict:
    """GET /cup 평탄 11키 기본/만료(UNKNOWN) 스냅샷 (age_sec 제외 10키)."""
    return {
        "status": "UNKNOWN",
        "is_cup": False,
        "has_lid": None,
        "stable": False,
        "confidence": 0.0,
        "bbox": None,
        "center_px": None,
        "center_norm": None,
        "width": 0,
        "height": 0,
    }


class Panel:
    def __init__(self, cam_index: int, fake: bool, width: int, height: int, bank: Path, follow: bool = False):
        self.follow = follow
        self.lock = threading.Lock()
        self._state_lock = threading.Lock()
        self.jpeg: Optional[bytes] = None
        self.fps = 0.0
        self.recog: dict = {"state": "준비 중"}
        self.want_bg = True
        self.bg_gen = 0
        self.running = True
        from vision.dtra_see import StableVoter
        self.voter = StableVoter(n=3, min_conf=0.5)
        self.cup: dict = _unknown_cup()
        self._cup_ts: float = time.time()
        self.fake = fake
        self.clf = None
        self.bank = bank
        self.bank_error = ""
        self.cam_index = cam_index
        self.roi = None
        self.roi_note = ""
        if follow:                      # 구동 프로그램(run_dtra_arm --see)이 연 카메라 화면·판별을 받아 보여 줌
            self.cam = None
            return
        if fake:
            from vision.camera import FakeCameraSource
            self.cam = FakeCameraSource(width=width, height=height)
        else:
            from vision.camera import OpenCVCameraSource
            self.cam = OpenCVCameraSource(index=cam_index, width=width, height=height)
        if not fake:
            from vision.roi import load_roi
            self.roi = load_roi(cam_index)
        if bank.exists():
            from vision.cup_classifier import Stage0CupClassifier
            clf = Stage0CupClassifier()
            try:
                clf.load_bank(bank)
                self.clf = clf
            except ValueError as e:
                self.bank_error = str(e)
                self.recog = {"state": "구형 기억 파일 — 재등록 필요", "hint": self.bank_error}

    def _invalidate_cup_locked(self) -> None:
        self.voter.reset()
        self.cup = _unknown_cup()
        self._cup_ts = time.time()

    def request_bg_reset(self) -> None:
        """빈 화면 재기억 요청: 진행 중 버스트 폐기 + 투표·/cup 상태 즉시 무효화."""
        with self._state_lock:
            self.bg_gen += 1
            self.want_bg = True
            self._invalidate_cup_locked()

    # ── 팔 상태 (run_dtra_arm 이 쓰는 파일) ──────────────────────────────
    @staticmethod
    def arm_state() -> dict:
        try:
            d = json.loads(STATUS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {"state": "구동 프로그램 꺼짐", "moving": False}
        age = time.time() - float(d.get("time", 0))
        d["moving"] = age < MOVING_SEC
        d["skill_ko"] = SKILL_KO.get(d.get("skill", ""), d.get("skill", ""))
        d["state"] = "움직이는 중" if d["moving"] else f"멈춤 (마지막 동작 {age:.0f}초 전)"
        return d

    # ── 카메라·인식 루프 ────────────────────────────────────────────────
    def follow_loop(self) -> None:
        from vision.dtra_see import CAM_JPEG, SEE_STATE

        n, t_fps, last_mtime, last_res_time = 0, time.time(), 0.0, 0.0
        while self.running:
            try:
                m = CAM_JPEG.stat().st_mtime
                if m != last_mtime:
                    last_mtime = m
                    with self.lock:
                        self.jpeg = CAM_JPEG.read_bytes()
                    n += 1
                d = json.loads(SEE_STATE.read_text(encoding="utf-8"))
                r = d.get("result")
                if time.time() - d.get("time", 0) > 3:
                    with self._state_lock:
                        self._invalidate_cup_locked()
                        self.recog = {"state": "구동 프로그램 카메라 꺼짐", "hint": "python -m vision.run_dtra_arm --port COM8 --see"}
                elif d.get("paused"):
                    with self._state_lock:
                        self._invalidate_cup_locked()
                        self.recog = {"state": "팔이 움직이는 중 — 판별 쉼", "decision": d.get("decision")}
                elif r:
                    res_time = float(d.get("result_time") or d.get("time") or 0.0)
                    if res_time > last_res_time:
                        last_res_time = res_time
                        self._update_cup(
                            r["status"],
                            r["has_lid"],
                            float(r["confidence"]),
                            bool(r["is_cup"]),
                            geom={
                                "bbox": r.get("bbox"),
                                "center_px": r.get("center_px"),
                                "center_norm": r.get("center_norm"),
                                "width": int(r.get("width", 0) or 0),
                                "height": int(r.get("height", 0) or 0),
                            },
                        )
                    with self._state_lock:
                        self.recog = {
                            "state": "판별 중",
                            "label": STATUS_KO.get(r["status"], r["status"]),
                            "cup_type": r.get("cup_type"),
                            "lid": None if r["has_lid"] is None else ("뚜껑 있음" if r["has_lid"] else "뚜껑 없음"),
                            "confidence": r["confidence"],
                            "u_geom": r.get("u_geom"),
                            "margin": r.get("margin"),
                            "latency_ms": r["latency_ms"],
                            "decision": d.get("decision"),
                        }
                else:
                    with self._state_lock:
                        self._invalidate_cup_locked()
                        self.recog = {"state": d.get("decision") or "준비 중", "decision": d.get("decision")}
            except (OSError, ValueError):
                with self._state_lock:
                    self.recog = {"state": "구동 프로그램 기다리는 중", "hint": "python -m vision.run_dtra_arm --port COM8 --see"}
            if time.time() - t_fps >= 1.0:
                self.fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()
            time.sleep(0.05)

    def loop(self) -> None:
        if self.follow:
            return self.follow_loop()
        last_rec, n, t_fps = 0.0, 0, time.time()
        bg_frames: List[np.ndarray] = []
        bg_seen_gen = -1
        res = None
        while self.running:
            ok, bgr = self.cam.read()
            if not ok or bgr is None:
                time.sleep(0.05)
                continue
            from vision.roi import crop
            with self._state_lock:
                cur_roi = self.roi
                cur_want_bg = self.want_bg
                cur_bg_gen = self.bg_gen
            if cur_bg_gen != bg_seen_gen:
                bg_frames = []
                bg_seen_gen = cur_bg_gen
                res = None
            rgb, (ox, oy) = crop(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), cur_roi)   # 판별 구역만
            rgb = np.ascontiguousarray(rgb)
            arm = self.arm_state()
            if self.clf is None:
                with self._state_lock:
                    if self.bank_error:
                        self.recog = {"state": "구형 기억 파일 — 재등록 필요", "hint": self.bank_error}
                    else:
                        self.recog = {"state": "컵 미등록", "hint": "python -m vision.enroll_cups --side <카메라번호> 로 먼저 등록"}
            elif cur_want_bg:
                bg_frames.append(rgb.copy())
                with self._state_lock:
                    self.recog = {"state": f"빈 화면·잡음 기억 중… ({len(bg_frames)}/12, 컵을 치워 주세요)"}
                if len(bg_frames) >= 12:
                    self.clf.reset_background(bg_frames)
                    bg_frames, res = [], None
                    with self._state_lock:
                        if self.bg_gen == cur_bg_gen:
                            self.want_bg = False
            elif arm["moving"]:
                res = None
                with self._state_lock:
                    self._invalidate_cup_locked()
                    self.recog = {"state": "팔이 움직이는 중 — 판별 쉼"}
            elif time.time() - last_rec > 0.3:
                last_rec = time.time()
                try:
                    res = self.clf.predict(rgb)
                    h_f, w_f = bgr.shape[:2]
                    self._update_cup(
                        res.status,
                        res.has_lid,
                        float(res.confidence),
                        bool(res.is_cup),
                        bbox128=res.bbox,
                        center128=res.center_xy,
                        frame_wh=(w_f, h_f),
                        roi_box=(ox, oy, rgb.shape[1], rgb.shape[0]),
                    )
                    with self._state_lock:
                        self.recog = {
                            "state": "판별 중",
                            "label": STATUS_KO.get(res.status, res.status),
                            "cup_type": res.cup_type,
                            "lid": None if res.has_lid is None else ("뚜껑 있음" if res.has_lid else "뚜껑 없음"),
                            "confidence": round(float(res.confidence), 2),
                            "u_geom": round(float(res.u_geom), 3),
                            "margin": round(float(res.margin), 3),
                            "latency_ms": round(float(res.latency_ms), 1),
                            "is_cup": bool(res.is_cup),
                        }
                except Exception as e:  # noqa: BLE001 — 패널은 멈추지 않는다
                    res = None
                    with self._state_lock:
                        self.recog = {"state": "판별 오류", "hint": str(e)}
            self._draw(bgr, res, arm, (ox, oy, rgb.shape[1], rgb.shape[0]), roi=cur_roi)
            n += 1
            if time.time() - t_fps >= 1.0:
                self.fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()

    def _draw(self, bgr: np.ndarray, res, arm: dict, box=None, roi=None) -> None:
        h, w = bgr.shape[:2]
        ox, oy, cw, ch = box if box is not None else (0, 0, w, h)
        if roi is not None:                              # 판별 구역 (노란 테두리)
            cv2.rectangle(bgr, (ox, oy), (ox + cw - 1, oy + ch - 1), (0, 215, 255), 2)
            cv2.putText(bgr, "ROI", (ox + 4, oy + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2)
        if res is not None and res.status != "EMPTY" and any(res.bbox):
            u0, v0, u1, v1 = res.bbox
            sx, sy = cw / 128.0, ch / 128.0
            p0 = (ox + int(u0 * sx), oy + int(v0 * sy))
            p1 = (ox + int(u1 * sx), oy + int(v1 * sy))
            color = (60, 200, 60) if res.is_cup else (40, 40, 230)
            cv2.rectangle(bgr, p0, p1, color, 2)
            cv2.putText(bgr, f"{res.status} {res.confidence:.2f}", (p0[0], max(18, p0[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        tag = f"{arm.get('skill', '-')} {'MOVING' if arm.get('moving') else 'idle'}  {self.fps:.0f} fps"
        cv2.putText(bgr, tag, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.lock:
                self.jpeg = buf.tobytes()

    def _update_cup(
        self,
        status: str,
        has_lid,
        conf: float,
        is_cup: bool,
        bbox128=None,
        center128=None,
        frame_wh=(640, 480),
        roi_box=None,
        geom: Optional[dict] = None,
    ) -> None:
        """메인 프로그램용 평탄 11키 결과. 저신뢰(<min_conf)는 투표 전 OTHER_TRASH로 일관 강등한다."""
        from vision.dtra_see import map_detection_geometry

        conf_f = float(conf)
        eff_status = (
            "OTHER_TRASH"
            if (status not in ("EMPTY", "OTHER_TRASH", "UNKNOWN") and conf_f < self.voter.min_conf)
            else status
        )
        eff_is_cup = bool(is_cup) and eff_status not in ("EMPTY", "OTHER_TRASH", "UNKNOWN")
        eff_has_lid = has_lid if eff_is_cup else None

        if geom is None:
            geom = map_detection_geometry(
                status=eff_status,
                bbox128=bbox128,
                center128=center128,
                frame_wh=frame_wh,
                roi_box=roi_box,
            )
        elif eff_status in ("EMPTY", "UNKNOWN"):
            geom = {"bbox": None, "center_px": None, "center_norm": None, "width": 0, "height": 0}

        with self._state_lock:
            stable_label = self.voter.feed(eff_status, conf_f)
            self.cup = {
                "status": eff_status,
                "is_cup": eff_is_cup,
                "has_lid": eff_has_lid,
                "stable": stable_label is not None,
                "confidence": round(conf_f, 3),
                "bbox": geom.get("bbox"),
                "center_px": geom.get("center_px"),
                "center_norm": geom.get("center_norm"),
                "width": int(geom.get("width", 0) or 0),
                "height": int(geom.get("height", 0) or 0),
            }
            self._cup_ts = time.time()

    def cup_state(self) -> dict:
        """GET /cup (평탄 11키) — 오래된 결과(>1.5초)나 팔 이동·빈 화면 기억 중이면 UNKNOWN."""
        now = time.time()
        with self._state_lock:
            c = dict(self.cup)
            ts = self._cup_ts
        age = max(0.0, now - ts)
        if age > 1.5:
            c = _unknown_cup()
        c["age_sec"] = round(age, 2)
        return c

    def set_roi(self, roi) -> dict:
        """패널에서 구역 지정/해제. 구역이 바뀌면 빈 화면을 다시 기억하고, 컵 재등록을 안내한다."""
        from vision.roi import save_roi

        saved = save_roi(self.cam_index, roi)
        with self._state_lock:
            self.roi = saved
            self.bg_gen += 1
            self.want_bg = True
            self._invalidate_cup_locked()
            self.roi_note = (
                "판별 구역을 바꿨습니다 → 컵을 다시 등록하세요 "
                f"(python -m vision.enroll_cups --side {self.cam_index} ...)"
            )
        return {"roi": saved}

    def state(self) -> dict:
        with self._state_lock:
            recog = dict(self.recog)
            roi = self.roi
            roi_note = self.roi_note
        return {
            "fps": round(self.fps, 1),
            "recog": recog,
            "arm": self.arm_state(),
            "roi": roi,
            "roi_note": roi_note,
            "camera": "구동 프로그램 카메라" if self.follow else ("가짜 카메라" if self.fake else "실제 카메라"),
            "bank": str(self.bank) if self.clf else None,
        }


PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>로봇팔 카메라 패널</title><style>
:root{--bg:#111418;--card:#1b2027;--fg:#e8ecf1;--dim:#8b95a3;--ok:#3ccf6e;--warn:#f0b429;--bad:#ef5350}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,'Malgun Gothic',sans-serif}
main{display:grid;grid-template-columns:minmax(0,2fr) minmax(260px,1fr);gap:16px;padding:16px}
@media(max-width:800px){main{grid-template-columns:1fr}}
.card{background:var(--card);border-radius:12px;padding:14px 16px}
h2{font-size:15px;margin:0 0 10px;color:var(--dim);font-weight:600}
img{width:100%;border-radius:8px;display:block;background:#000}
.big{font-size:26px;font-weight:700;margin:4px 0}.row{display:flex;justify-content:space-between;padding:3px 0;border-bottom:1px solid #262c35}
.dim{color:var(--dim);font-size:13px}button{background:#2b3440;color:var(--fg);border:0;border-radius:8px;padding:8px 12px;cursor:pointer;margin-top:10px}
.side{display:flex;flex-direction:column;gap:16px}.pill{display:inline-block;padding:2px 10px;border-radius:99px;font-size:13px}
</style></head><body><main>
<section class="card"><h2>① 카메라가 보는 것</h2><img id="cam_img" src="/stream" alt="로봇팔 카메라 실시간 화면" style="cursor:crosshair"><div class="dim" id="cam"></div></section>
<div class="side">
<section class="card"><h2>② 무엇으로 인식했나</h2><div class="big" id="label">-</div><div id="recog"></div>
<button onclick="fetch('/bg',{method:'POST'})">빈 화면 다시 기억 (컵 치우고 누르기)</button>
<div><button id="roiBtn" onclick="startRoi()">판별 구역 지정</button> <button onclick="setRoi(null)">구역 해제</button></div>
<div class="dim" id="roiInfo"></div></section>
<section class="card"><h2>③ 로봇팔이 하는 일</h2><div class="big" id="skill">-</div><div id="arm"></div></section>
</div></main><script>
const J=['베이스','어깨','팔꿈치','손목','손목 회전'];
function row(k,v){return `<div class="row"><span class="dim">${k}</span><span>${v}</span></div>`}
async function tick(){try{const s=await (await fetch('/state')).json();const r=s.recog,a=s.arm;
document.getElementById('cam').textContent=`${s.camera} · ${s.fps} fps`+(s.roi?' · 판별 구역 사용 중':' · 화면 전체 판별');
if(s.roi_note&&roiPts===null)document.getElementById('roiInfo').textContent=s.roi_note;
document.getElementById('label').textContent=r.label||r.state;
let h='';if(r.label){h+=row('상태',r.state)+row('종류',r.cup_type)+(r.lid?row('뚜껑',r.lid):'')+row('확신',r.confidence)+row('판별 시간',r.latency_ms+' ms')}
if(r.decision)h+=row('판단',r.decision);if(r.hint)h+=`<div class="dim">${r.hint}</div>`;document.getElementById('recog').innerHTML=h;
document.getElementById('skill').innerHTML=(a.skill_ko||'대기')+` <span class="pill" style="background:${a.moving?'var(--ok)':'#2b3440'}">${a.state}</span>`;
let g='';if(a.progress&&a.progress[1])g+=row('진행',`경유점 ${a.progress[0]}/${a.progress[1]}`);if(a.poses)g+=row('향하는 자세',a.poses.join(' → '));if(a.q_cmd)a.q_cmd.forEach((q,i)=>g+=row(J[i],q+'°'));
if(a.rls_writes!=null)g+=row('온라인 보정 기록',a.rls_writes+'회');if(a.fallbacks&&a.fallbacks.length)g+=row('자세 재생으로 대신한 단계',a.fallbacks.join(', '));
document.getElementById('arm').innerHTML=g;}catch(e){}}
let roiPts=null;
function startRoi(){roiPts=[];document.getElementById('roiInfo').textContent='화면에서 픽업 자리의 왼쪽 위 → 오른쪽 아래를 차례로 클릭하세요';}
async function setRoi(r){const res=await fetch('/roi',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({roi:r})});
document.getElementById('roiInfo').textContent=res.ok?(r?'구역 저장됨':'구역 해제됨 (화면 전체)'):'구역이 너무 작습니다. 다시 지정하세요';roiPts=null;}
document.getElementById('cam_img').addEventListener('click',e=>{if(roiPts===null)return;const b=e.target.getBoundingClientRect();
roiPts.push([(e.clientX-b.left)/b.width,(e.clientY-b.top)/b.height]);
if(roiPts.length===1){document.getElementById('roiInfo').textContent='이제 오른쪽 아래를 클릭하세요';}
else{const[a,c]=roiPts;setRoi([a[0],a[1],c[0],c[1]]);}});
setInterval(tick,300);tick();
</script></body></html>"""


def make_handler(panel: Panel):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path == "/":
                body = PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/cup":
                body = json.dumps(panel.cup_state(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/state":
                body = json.dumps(panel.state(), ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while panel.running:
                        with panel.lock:
                            jpg = panel.jpeg
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.04)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/roi":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}")
                    out = json.dumps(panel.set_roi(body.get("roi")), ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(out)
                except (ValueError, TypeError) as e:
                    self.send_error(400, str(e))
                return
            if self.path == "/bg":
                panel.request_bg_reset()
                self.send_response(204)
                self.end_headers()
            else:
                self.send_error(404)

    return H


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="로봇팔 카메라 실시간 패널")
    ap.add_argument("--camera", type=int, default=2, help="카메라 번호 (노트북 + icspring 팔 카메라 = 2)")  # TODO: 실기 확인 필요 (장비마다 다름)
    ap.add_argument("--fake-cam", action="store_true", help="카메라 없이 화면 구성만 확인")
    ap.add_argument("--follow", action="store_true",
                    help="카메라를 직접 열지 않고 run_dtra_arm --see 의 화면·판단을 보여 줌 (같이 쓸 때)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--bank", default=str(CUP_BANK), help=f"컵 기억 파일 (기본 {CUP_BANK})")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = 같은 네트워크의 다른 기기에서도 보기")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    panel = Panel(args.camera, args.fake_cam, args.width, args.height, Path(args.bank), follow=args.follow)
    worker = threading.Thread(target=panel.loop, daemon=True)
    worker.start()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(panel))
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}/"
    print(f"패널: {url}   (끝내려면 Ctrl+C)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n종료")
    finally:
        panel.running = False
        srv.server_close()
        worker.join(timeout=2.0)
        if panel.cam is not None:
            panel.cam.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
