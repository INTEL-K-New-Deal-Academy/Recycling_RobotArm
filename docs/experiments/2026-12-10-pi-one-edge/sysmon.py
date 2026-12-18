"""#142 Pi 부하 기록 — 1초마다 CPU 사용률·온도·스로틀링 상태를 CSV로 남긴다 (Pi 전용).

  python sysmon.py --seconds 600 --out load.csv

get_throttled 값: 0x0 이면 정상. 아래 비트가 켜지면 문제
  0x1 전압 부족(지금) · 0x4 클럭 제한(지금) · 0x8 온도 제한(지금)
  0x10000 / 0x40000 / 0x80000 = 위 항목이 측정 중 한 번이라도 있었음
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import time


def cpu_times():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    idle = v[3] + v[4]
    return idle, sum(v)


def vc(cmd):
    try:
        return subprocess.run(["vcgencmd", cmd], capture_output=True, text=True, timeout=2).stdout.strip().split("=")[-1]
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=600)
    ap.add_argument("--out", default="load.csv")
    args = ap.parse_args()

    i0, t0 = cpu_times()
    start = time.time()
    peak_t = 0.0
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "cpu_pct", "temp_c", "arm_freq_hz", "throttled"])
        while time.time() - start < args.seconds:
            time.sleep(1)
            i1, t1 = cpu_times()
            cpu = 100.0 * (1 - (i1 - i0) / max(1, t1 - t0))
            i0, t0 = i1, t1
            temp = vc("measure_temp").replace("'C", "")
            freq = subprocess.run(["vcgencmd", "measure_clock", "arm"], capture_output=True, text=True).stdout.strip().split("=")[-1]
            thr = vc("get_throttled")
            w.writerow([round(time.time() - start), round(cpu, 1), temp, freq, thr])
            f.flush()
            try:
                peak_t = max(peak_t, float(temp))
            except ValueError:
                pass
    print(f"끝. 최고 온도 {peak_t}'C, 마지막 throttled={vc('get_throttled')} → {args.out}")


if __name__ == "__main__":
    main()
