#!/usr/bin/env python3
"""Continuous Raspberry Pi 5 PMIC power, core voltage/current, temp, and fan RPM monitor."""

import argparse
import glob
import re
import subprocess
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Sampling interval in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=0,
        help="Number of samples to print (0 = run continuously until Ctrl+C).",
    )
    return parser.parse_args()


def read_fan_rpm() -> str:
    paths = glob.glob("/sys/devices/platform/cooling_fan/hwmon/hwmon*/fan1_input")
    if not paths:
        return "N/A"
    try:
        with open(paths[0], "r", encoding="utf-8") as fh:
            return fh.read().strip() or "N/A"
    except OSError:
        return "N/A"


def sample_once() -> str:
    out = subprocess.check_output(["vcgencmd", "pmic_read_adc"], text=True)
    currents = {
        k: float(v)
        for k, v in re.findall(r"([A-Z0-9_]+)_A\s+\w+\(\d+\)=([0-9.]+)", out)
    }
    voltages = {
        k: float(v)
        for k, v in re.findall(r"([A-Z0-9_]+)_V\s+\w+\(\d+\)=([0-9.]+)", out)
    }
    total_w = sum(currents[k] * voltages[k] for k in currents if k in voltages)
    vc = voltages.get("VDD_CORE", 0.0)
    ac = currents.get("VDD_CORE", 0.0)
    v5 = voltages.get("EXT5V", 0.0)
    ts = time.strftime("%H:%M:%S")
    temp_raw = subprocess.check_output(["vcgencmd", "measure_temp"], text=True).strip()
    temp = temp_raw.split("=", 1)[1] if "=" in temp_raw else temp_raw
    rpm = read_fan_rpm()
    return (
        f"{ts} | PMIC={total_w:.2f}W | Core={vc * ac:.2f}W ({vc:.3f}V x {ac:.2f}A)"
        f" | 5V={v5:.2f}V | {temp} | Fan={rpm}RPM"
    )


def main() -> int:
    args = parse_args()
    printed = 0
    try:
        while True:
            print(sample_once(), flush=True)
            printed += 1
            if args.count > 0 and printed >= args.count:
                break
            time.sleep(max(0.1, args.interval))
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
