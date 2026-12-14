"""#142 비전 추론 시간 측정 — 콘솔이 실제로 쓰는 판별기를 그대로 불러 잰다.

재는 것
  1. Stage0CupClassifier.predict() 한 번 (콘솔 CAM 1 판별 경로, ONNX 39KB 모델)
  2. 같은 판별기를 ONNX 없이 순수 numpy 로 돌렸을 때 (onnxruntime 이 없을 때의 대체 경로)
  3. DTRA 시각 인코더 ONNX(44MB) 한 장 — 콘솔 기본값에서는 꺼져 있는 보조 경로, 참고용

입력은 640x480 합성 화면(배경 + 컵 모양 타원)이다. 계산량은 화면 내용과 거의 관계가 없어서
시간 측정에는 충분하다. 판별 정확도는 이 스크립트로 보지 않는다.

실행 (노트북·Pi 같은 명령)
  python bench_infer.py --repo <저장소 경로> --runs 200
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np


def make_frames(seed: int = 0):
    rng = np.random.default_rng(seed)
    bg = np.full((480, 640, 3), 90, np.uint8)
    bg = np.clip(bg.astype(np.int16) + rng.integers(-6, 7, bg.shape), 0, 255).astype(np.uint8)

    import cv2

    def cup(color, lid):
        f = bg.copy()
        f = np.clip(f.astype(np.int16) + rng.integers(-3, 4, f.shape), 0, 255).astype(np.uint8)
        cv2.ellipse(f, (320, 260), (70, 110), 0, 0, 360, color, -1)
        if lid:
            cv2.ellipse(f, (320, 160), (80, 22), 0, 0, 360, (240, 240, 240), -1)
        return f

    bgs = [np.clip(bg.astype(np.int16) + rng.integers(-3, 4, bg.shape), 0, 255).astype(np.uint8) for _ in range(5)]
    a = [cup((200, 60, 40), True) for _ in range(5)]
    b = [cup((40, 160, 200), False) for _ in range(5)]
    return bgs, a, b


def stats(ms):
    ms = sorted(ms)
    return {
        "mean_ms": round(statistics.fmean(ms), 2),
        "p50_ms": round(ms[len(ms) // 2], 2),
        "p95_ms": round(ms[int(len(ms) * 0.95) - 1], 2),
        "max_ms": round(ms[-1], 2),
        "fps": round(1000.0 / statistics.fmean(ms), 1),
    }


def bench_classifier(use_onnx: bool, runs: int):
    from vision.cup_classifier import Stage0CupClassifier

    kw = {} if use_onnx else {"stage0_onnx_path": None}
    clf = Stage0CupClassifier(**kw)
    bgs, a, b = make_frames()
    clf.reset_background(bgs)
    clf.enroll_class("t_a_lid", a, has_lid=True)
    clf.enroll_class("t_b_nolid", b, has_lid=False)
    frames = a + b
    for f in frames:  # 예열
        clf.predict(f)
    ms = []
    for i in range(runs):
        t = time.perf_counter()
        clf.predict(frames[i % len(frames)])
        ms.append((time.perf_counter() - t) * 1000)
    return {"backend": clf.backend, **stats(ms)}


def bench_encoder(repo: Path, runs: int):
    import onnxruntime as ort

    path = repo / "vision" / "models" / "dtra_visual_encoder_opset17.onnx"
    if not path.exists():
        return {"skipped": f"없음: {path}"}
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).standard_normal((1, 3, 128, 128)).astype(np.float32)
    for _ in range(5):
        s.run(None, {"img_main": x})
    ms = []
    for _ in range(runs):
        t = time.perf_counter()
        s.run(None, {"img_main": x})
        ms.append((time.perf_counter() - t) * 1000)
    return stats(ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    repo = Path(args.repo).resolve()
    sys.path.insert(0, str(repo))

    import cv2
    import onnxruntime as ort

    result = {
        "host": platform.node(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "cpu_count": os.cpu_count(),
        "runs": args.runs,
        "classifier_onnx": bench_classifier(True, args.runs),
        "classifier_numpy": bench_classifier(False, max(20, args.runs // 4)),
        "encoder_onnx_ref": bench_encoder(repo, max(20, args.runs // 4)),
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
