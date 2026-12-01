#!/usr/bin/env python3
"""tp-fans.py: keep Bob's GPUs cool during training.

* GPU blower fans: each card follows its own temperature on a curve (NVML).
* Case fans: follow the hottest GPU (or the CPU, whichever asks for more),
  through the nct6791 fan controller. The CPU cooler's channel is never touched.
* Fails safe: if temperatures can't be read, everything goes to 100%.
* On exit (Ctrl-C, kill, end of training) it hands every fan back to automatic
  control: the GPUs to the card's own curve, the case fans to the BIOS curve.

Run as root (NVML fan control and /sys writes need it):
    sudo /data/src/trashpanda/.venv/bin/python tp-fans.py            # until Ctrl-C
    sudo .../python tp-fans.py --log /data/runs/NAME/fans.csv        # also log every sample
    sudo .../python tp-fans.py --restore                             # just hand everything back
    .../python tp-fans.py --dry-run                                  # print decisions, change nothing (no root)

Needs nvidia-ml-py in that Python (uv pip install nvidia-ml-py).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

STATE_FILE = Path(os.environ.get("TP_FANS_STATE", "/run/tp-fans.json"))
HWMON_ROOT = Path(os.environ.get("TP_FANS_HWMON", "/sys/class/hwmon"))

# (temperature C, duty %) points; linear in between, flat outside.
GPU_CURVE = [(40, 35), (60, 50), (70, 70), (76, 85), (80, 95), (83, 100)]
CASE_FROM_GPU = [(45, 40), (60, 55), (70, 80), (78, 100)]
CASE_FROM_CPU = [(50, 40), (65, 60), (75, 100)]
CASE_FLOOR_PWM = 100   # ~40%: pwmconfig showed Bob's case fans stall below ~60/255


def interp(points: list[tuple[float, float]], x: float) -> float:
    if x <= points[0][0]:
        return points[0][1]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S ") + message, flush=True)


# ------------------------------------------------------------------ GPUs
class Gpus:
    def __init__(self, fake: bool = False):
        self.fake = fake
        if fake:
            self.handles = [0, 1]
            self.fans = {0: 1, 1: 1}
            self.speeds = {0: None, 1: None}
            return
        import pynvml
        self.nv = pynvml
        pynvml.nvmlInit()
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
        self.fans = {i: pynvml.nvmlDeviceGetNumFans(h) for i, h in enumerate(self.handles)}

    def temps(self) -> list[int]:
        if self.fake:
            return [int(x) for x in os.environ.get("TP_FANS_FAKE_GPU", "70,72").split(",")]
        return [self.nv.nvmlDeviceGetTemperature(h, self.nv.NVML_TEMPERATURE_GPU) for h in self.handles]

    def set(self, index: int, percent: int) -> None:
        if self.fake:
            self.speeds[index] = percent
            return
        for fan in range(self.fans[index]):
            self.nv.nvmlDeviceSetFanSpeed_v2(self.handles[index], fan, percent)

    def auto(self) -> None:
        for i, h in enumerate(self.handles):
            if self.fake:
                self.speeds[i] = None
                continue
            for fan in range(self.fans[i]):
                try:
                    self.nv.nvmlDeviceSetDefaultFanSpeed_v2(h, fan)
                except Exception as exc:  # keep going so the other card is restored too
                    log(f"GPU{i} fan {fan}: could not restore automatic control: {exc}")


# ------------------------------------------------------------------ case fans
def find_chip(name: str = "nct6791") -> Path | None:
    for d in sorted(HWMON_ROOT.glob("hwmon*")):
        try:
            if (d / "name").read_text().strip() == name:
                return d
        except OSError:
            pass
    return None


def cpu_temp() -> int | None:
    for d in sorted(HWMON_ROOT.glob("hwmon*")):
        try:
            if (d / "name").read_text().strip() == "coretemp":
                return int((d / "temp1_input").read_text()) // 1000
        except (OSError, ValueError):
            pass
    return None


class CaseFans:
    def __init__(self, channels: list[int], dry_run: bool):
        self.chip = find_chip()
        self.channels = [c for c in channels if self.chip and (self.chip / f"pwm{c}").exists()]
        self.dry_run = dry_run
        self.original: dict[int, str] = {}

    def take_control(self) -> None:
        for c in self.channels:
            self.original[c] = (self.chip / f"pwm{c}_enable").read_text().strip()
        if not self.dry_run:
            STATE_FILE.write_text(json.dumps({"chip": str(self.chip), "enable": self.original}))
            for c in self.channels:
                (self.chip / f"pwm{c}_enable").write_text("1")

    def set(self, pwm: int) -> None:
        if self.dry_run:
            return
        for c in self.channels:
            (self.chip / f"pwm{c}").write_text(str(pwm))

    def restore(self) -> None:
        if self.dry_run:
            return
        for c, value in self.original.items():
            try:
                (self.chip / f"pwm{c}_enable").write_text(value)
            except OSError as exc:
                log(f"pwm{c}: could not restore mode {value}: {exc}")
        STATE_FILE.unlink(missing_ok=True)

    def rpm(self) -> dict[int, int]:
        out = {}
        for c in range(1, 7):
            try:
                out[c] = int((self.chip / f"fan{c}_input").read_text())
            except (OSError, ValueError, TypeError):
                pass
        return out


def restore_from_state_file() -> None:
    """Undo a controller that was killed without cleaning up."""
    if STATE_FILE.exists():
        state = json.loads(STATE_FILE.read_text())
        chip = Path(state["chip"])
        for c, value in state["enable"].items():
            (chip / f"pwm{c}_enable").write_text(value)
        STATE_FILE.unlink()
        log(f"case fans: restored modes {state['enable']}")
    else:
        log("case fans: no saved state; leaving them as they are")


# ------------------------------------------------------------------ main loop
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case-pwm", default="1,3,4,5", help="case-fan channels to drive (never the CPU cooler's; Bob's is pwm2)")
    parser.add_argument("--gpu-max", type=int, default=100, help="cap for GPU blower duty %%")
    parser.add_argument("--gpu-min", type=int, default=35, help="floor for GPU blower duty %%")
    parser.add_argument("--case-min", type=int, default=0, help="floor for case-fan duty %% (100 = flat out)")
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--log", type=Path, help="append a CSV row per sample")
    parser.add_argument("--status-every", type=float, default=60.0, help="seconds between status lines")
    parser.add_argument("--duration", type=float, help="stop after this many seconds (default: run until stopped)")
    parser.add_argument("--watch-pid", type=int, help="stop (and hand fans back) when this process exits")
    parser.add_argument("--dry-run", action="store_true", help="compute and print, change nothing")
    parser.add_argument("--restore", action="store_true", help="hand all fans back to automatic and exit")
    parser.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.restore:
        Gpus(fake=args.fake).auto()
        log("GPU fans: back to automatic")
        restore_from_state_file()
        return 0
    if os.geteuid() != 0 and not (args.dry_run or args.fake):
        parser.error("run with sudo (or use --dry-run)")
    if STATE_FILE.exists() and not args.dry_run:
        log("found state from a previous run that didn't exit cleanly; restoring it first")
        restore_from_state_file()

    gpus = Gpus(fake=args.fake)
    case = CaseFans([int(c) for c in args.case_pwm.split(",") if c], dry_run=args.dry_run)
    if not case.chip:
        log("nct6791 not found; controlling GPU fans only")
    log(f"controlling {len(gpus.handles)} GPUs and case channels {case.channels or 'none'}; Ctrl-C hands everything back")

    stopping = {"now": False}

    def stop(signum, _frame):
        stopping["now"] = True
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)

    log_file = None
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        new = not args.log.exists()
        log_file = args.log.open("a", encoding="utf-8")
        if new:
            log_file.write("time,gpu_temps,gpu_duty,cpu_temp,case_pwm,fan_rpm,failsafe\n")

    case.take_control()
    case_pwm_now = 255
    failures = 0
    started = last_status = time.monotonic()
    try:
        while not stopping["now"]:
            failsafe = False
            try:
                temps = gpus.temps()
                failures = 0
            except Exception as exc:
                failures += 1
                temps = []
                if failures == 1:
                    log(f"cannot read GPU temperatures ({exc}); all fans to 100% until it recovers")
            cpu = cpu_temp()
            if not temps:
                failsafe = True
                duties = [100] * len(gpus.handles)
                target_pwm = 255
            else:
                duties = [int(min(args.gpu_max, max(args.gpu_min, interp(GPU_CURVE, t)))) for t in temps]
                want = interp(CASE_FROM_GPU, max(temps))
                if cpu is not None:
                    want = max(want, interp(CASE_FROM_CPU, cpu))
                want = max(want, args.case_min)
                target_pwm = max(CASE_FLOOR_PWM, min(255, round(want * 255 / 100)))
            # Speed up at once, slow down gently so fans don't hunt.
            case_pwm_now = target_pwm if target_pwm >= case_pwm_now else max(target_pwm, case_pwm_now - 8)
            if not args.dry_run:
                for i, d in enumerate(duties):
                    try:
                        gpus.set(i, d)
                    except Exception as exc:
                        log(f"GPU{i}: set fan failed: {exc}")
                try:
                    case.set(case_pwm_now)
                except OSError as exc:
                    log(f"case fans: write failed: {exc}")
            rpm = case.rpm() if case.chip else {}
            if log_file:
                log_file.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')},{'/'.join(map(str, temps))},{'/'.join(map(str, duties))},"
                               f"{cpu},{case_pwm_now},{'/'.join(f'{k}:{v}' for k, v in rpm.items())},{int(failsafe)}\n")
                log_file.flush()
            now = time.monotonic()
            if now - last_status >= args.status_every or args.dry_run:
                last_status = now
                log(f"GPU {temps} C -> blowers {duties}%  | CPU {cpu} C | case pwm {case_pwm_now}/255"
                    + (f" | rpm {rpm}" if rpm else "") + (" | FAILSAFE" if failsafe else ""))
            if args.duration and now - started >= args.duration:
                break
            if args.watch_pid and not Path(f"/proc/{args.watch_pid}").exists():
                log(f"process {args.watch_pid} has exited")
                break
            time.sleep(args.interval)
    finally:
        gpus.auto()
        case.restore()
        if log_file:
            log_file.close()
        log("stopped: GPU fans back to automatic, case fans back to the BIOS curve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
