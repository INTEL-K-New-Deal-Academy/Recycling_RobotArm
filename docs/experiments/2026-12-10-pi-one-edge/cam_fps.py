"""#142 카메라 여러 대 동시 입력 FPS 측정.

  python cam_fps.py --cams 0 2 --seconds 20            # 번호로 (노트북·Pi 공통)
  python cam_fps.py --cams /dev/video0 /dev/video2      # Pi 장치 경로로
  옵션: --width 640 --height 480 --mjpg (MJPEG 요청) --save-dir snaps (카메라별 사진 1장 저장)

카메라 번호·경로는 꽂을 때마다 바뀔 수 있다. # TODO: 실기 확인 필요
"""
from __future__ import annotations

import argparse
import json
import platform
import threading
import time
from pathlib import Path

import cv2


def open_cam(src, w, h, mjpg):
    s = int(src) if str(src).isdigit() else src
    backend = cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY
    cap = cv2.VideoCapture(s, backend)
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    return cap


def worker(src, cap, seconds, out, save_dir):
    n = fails = 0
    last = None
    for _ in range(5):  # 예열
        cap.read()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        ok, f = cap.read()
        if ok and f is not None:
            n += 1
            last = f
        else:
            fails += 1
    dt = time.perf_counter() - t0
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    out[str(src)] = {
        "fps": round(n / dt, 1),
        "frames": n,
        "read_fail": fails,
        "size": None if last is None else f"{last.shape[1]}x{last.shape[0]}",
        "fourcc": "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4)),
    }
    if save_dir and last is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        name = str(src).replace("/", "_")
        cv2.imwrite(str(Path(save_dir) / f"cam{name}.jpg"), last)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", nargs="+", required=True)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--mjpg", action="store_true")
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    caps = {}
    for c in args.cams:
        cap = open_cam(c, args.width, args.height, args.mjpg)
        if not cap.isOpened():
            print(f"[오류] 카메라를 열 수 없습니다: {c}")
            return
        caps[c] = cap

    out = {}
    ths = [threading.Thread(target=worker, args=(c, cap, args.seconds, out, args.save_dir)) for c, cap in caps.items()]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    for cap in caps.values():
        cap.release()

    result = {"host": platform.node(), "mjpg": args.mjpg, "request": f"{args.width}x{args.height}", "cams": out}
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
