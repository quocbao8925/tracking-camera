"""Waveshare PCA9685 I2C driver and 50 Hz SIMC S-Curve IBVS PID servo control thread."""

from __future__ import annotations

import collections
import os
import threading
import time

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

from stabilizer_pid import AxisIBVSPID, ServoPoseHistory

from .system import pin_current_thread


class Pca9685:
    """Minimal Linux I2C ioctl driver for Waveshare PCA9685 Pan-Tilt HAT."""

    MODE1, PRESCALE = 0x00, 0xFE

    def __init__(self, bus: int, address: int, frequency: int = 50):
        if fcntl is None:
            raise RuntimeError("Linux fcntl/I2C is required for PCA9685 hardware control")
        self.frequency = frequency
        self.fd = os.open(f"/dev/i2c-{bus}", os.O_RDWR)
        fcntl.ioctl(self.fd, 0x0703, address)
        self.write(self.MODE1, 0x10)
        self.write(self.PRESCALE, round(25_000_000 / (4096 * frequency)) - 1)
        self.write(self.MODE1, 0x20)
        time.sleep(0.005)
        self.write(self.MODE1, 0xA1)

    def write(self, register: int, value: int) -> None:
        os.write(self.fd, bytes((register, value)))

    def set_pwm_ticks(self, channel: int, on: int, off: int) -> None:
        register = 0x06 + 4 * channel
        os.write(self.fd, bytes((register, on & 255, on >> 8, off & 255, off >> 8)))

    def angle_to_ticks(self, angle_deg: float, pulse_min_us: int, pulse_max_us: int) -> int:
        pulse_us = pulse_min_us + (angle_deg / 180.0) * (pulse_max_us - pulse_min_us)
        return max(0, min(4095, round(pulse_us * self.frequency * 4096.0 / 1_000_000.0)))

    def close(self) -> None:
        os.close(self.fd)


class ServoThread(threading.Thread):
    """50 Hz Deterministic Hysteresis S-Curve SIMC IBVS PID Loop pinned to Core 1."""

    def __init__(self, args, pose_history: ServoPoseHistory, stop: threading.Event, board_cls=None):
        super().__init__(name="servo-control", daemon=True)
        self.args = args
        self.pose_history = pose_history
        self.stop = stop
        self._board_cls = board_cls
        self.board: Pca9685 | None = None
        self.error: Exception | None = None

        self._cmd_lock = threading.Lock()
        self._opt_error: tuple[float, float, float, float, float, bool] | None = None
        self._last_target_mono = time.monotonic()

        self.state_label = "IDLE"
        self.pan_deg = float(args.pan_center)
        self.tilt_deg = float(args.tilt_center)
        self.err_pan = 0.0
        self.err_tilt = 0.0
        self.duty_pct = 0.0
        self.pwm_relaxed_pan = False
        self.pwm_relaxed_tilt = False

    def publish_optical_error(
        self, err_x: float, derr_x: float, err_y: float, derr_y: float, t_meas: float, force_wake: bool = False
    ) -> None:
        with self._cmd_lock:
            self._opt_error = (float(err_x), float(derr_x), float(err_y), float(derr_y), float(t_meas), bool(force_wake))
            self._last_target_mono = time.monotonic()

    def hold_position(self) -> None:
        with self._cmd_lock:
            self._opt_error = None

    def _return_to_idle_smoothly(
        self,
        pan_pid: AxisIBVSPID,
        tilt_pid: AxisIBVSPID,
        channels: tuple[int, int],
        last_ticks: list[int],
        pwm_relaxed: list[bool],
        max_seconds: float = 6.0,
    ) -> None:
        """Calmly glide both Pan and Tilt servos back to idle/center (<= 32 deg/s via S-curve) before cutting PWM."""
        if (
            abs(pan_pid.angle - self.args.pan_center) <= 0.8
            and abs(tilt_pid.angle - self.args.tilt_center) <= 0.8
        ):
            return

        print(
            f"[Servo] Returning smoothly to idle (pan={self.args.pan_center:.1f}, tilt={self.args.tilt_center:.1f})...",
            flush=True,
        )
        self.state_label = "SHUTDOWN-HOME"
        period = 1.0 / max(10.0, float(self.args.servo_hz))
        now = time.monotonic()
        last = now
        next_tick = now + period
        deadline = now + max_seconds
        moved_any = False

        while now < deadline:
            sleep_dur = next_tick - time.monotonic()
            if sleep_dur > 0:
                time.sleep(sleep_dur)
            now = time.monotonic()
            dt = min(max(now - last, 0.002), 0.1)
            last = now
            next_tick = max(now + 0.002, next_tick + period)

            new_pan, moved_pan = pan_pid.step_to_angle(self.args.pan_center, dt)
            new_tilt, moved_tilt = tilt_pid.step_to_angle(self.args.tilt_center, dt)

            for idx, (angle, moved) in enumerate(((new_pan, moved_pan), (new_tilt, moved_tilt))):
                if not moved:
                    continue
                ticks = self.board.angle_to_ticks(angle, self.args.pulse_min_us, self.args.pulse_max_us)
                if pwm_relaxed[idx] or abs(ticks - last_ticks[idx]) >= 1:
                    self.board.set_pwm_ticks(channels[idx], 0, ticks)
                    last_ticks[idx] = ticks
                    pwm_relaxed[idx] = False
                    moved_any = True

            self.pan_deg = new_pan
            self.tilt_deg = new_tilt
            self.pose_history.record(now, new_pan, new_tilt)

            if not pan_pid.active and not tilt_pid.active and not moved_pan and not moved_tilt:
                break

        if moved_any:
            time.sleep(0.15)
        print(
            f"[Servo] Idle position reached (pan={self.pan_deg:.1f}, tilt={self.tilt_deg:.1f})",
            flush=True,
        )

    def run(self) -> None:
        pin_current_thread({1}, "servo-control", self.args.pin_cores)
        try:
            board_factory = self._board_cls if self._board_cls is not None else Pca9685
            self.board = board_factory(self.args.i2c_bus, self.args.i2c_address, frequency=50)
            pan_pid = AxisIBVSPID(
                center_deg=self.args.pan_center,
                min_deg=self.args.pan_min,
                max_deg=self.args.pan_max,
                axis_sign=self.args.pan_sign,
                kp=self.args.kp,
                ki=self.args.ki,
                kd=self.args.kd,
                deadband_enter_deg=self.args.deadband_enter,
                deadband_exit_deg=self.args.servo_deadband,
                max_rate_deg_s=self.args.servo_max_rate,
                max_accel_deg_s2=self.args.servo_max_accel,
                integral_limit_deg_s=self.args.integral_limit,
            )
            tilt_pid = AxisIBVSPID(
                center_deg=self.args.tilt_center,
                min_deg=self.args.tilt_min,
                max_deg=self.args.tilt_max,
                axis_sign=self.args.tilt_sign,
                kp=self.args.kp * 0.85,
                ki=self.args.ki * 0.80,
                kd=self.args.kd,
                deadband_enter_deg=self.args.deadband_enter,
                deadband_exit_deg=max(1.8, self.args.servo_deadband * 0.88),
                max_rate_deg_s=self.args.servo_max_rate * 0.78,
                max_accel_deg_s2=self.args.servo_max_accel * 0.78,
                integral_limit_deg_s=self.args.integral_limit,
            )

            last_ticks = [-100, -100]
            channels = (self.args.pan_channel, self.args.tilt_channel)
            for idx, angle in enumerate((pan_pid.angle, tilt_pid.angle)):
                ticks = self.board.angle_to_ticks(angle, self.args.pulse_min_us, self.args.pulse_max_us)
                self.board.set_pwm_ticks(channels[idx], 0, ticks)
                last_ticks[idx] = ticks

            now = time.monotonic()
            self.pose_history.record(now, pan_pid.angle, tilt_pid.angle)
            period = 1.0 / max(10.0, float(self.args.servo_hz))
            next_tick = now + period
            last = now
            duty_window: collections.deque[int] = collections.deque(maxlen=100)
            # Per-axis independent settle timers -> Tilt auto-cuts PWM (0 mA, zero stall buzz)
            # within `relax_after` seconds even while Pan is actively rotating horizontally!
            boot_grace = now + 0.25
            settled_since: list[float | None] = [boot_grace, boot_grace]
            pwm_relaxed: list[bool] = [False, False]
            relax_delays = (max(0.20, float(self.args.relax_after) + 0.10), max(0.18, float(self.args.relax_after)))

            while not self.stop.is_set():
                sleep_dur = next_tick - time.monotonic()
                if sleep_dur > 0:
                    if self.stop.wait(sleep_dur):
                        break
                now = time.monotonic()
                dt = min(max(now - last, 0.002), 0.1)
                last = now
                next_tick = max(now + 0.002, next_tick + period)

                with self._cmd_lock:
                    cmd = self._opt_error
                    since_seen = now - self._last_target_mono

                if cmd is not None:
                    ex, dex, ey, dey, t_meas, fwake = cmd
                    age = max(0.0, now - t_meas)
                    new_pan, moved_pan = pan_pid.step_ibvs(ex, dex, age, dt, force_wake=fwake)
                    new_tilt, moved_tilt = tilt_pid.step_ibvs(ey, dey, age, dt, force_wake=False)
                    mode_home = False
                    cur_ex, cur_ey = ex, ey
                elif since_seen > self.args.return_home_after:
                    new_pan, moved_pan = pan_pid.step_to_angle(self.args.pan_center, dt)
                    new_tilt, moved_tilt = tilt_pid.step_to_angle(self.args.tilt_center, dt)
                    mode_home = True
                    cur_ex, cur_ey = 0.0, 0.0
                else:
                    pan_pid.reset_state()
                    tilt_pid.reset_state()
                    new_pan, moved_pan = pan_pid.angle, False
                    new_tilt, moved_tilt = tilt_pid.angle, False
                    mode_home = False
                    cur_ex, cur_ey = 0.0, 0.0

                wrote_any = False
                wrote_axis = [False, False]
                axis_pids = (pan_pid, tilt_pid)
                for idx, (angle, moved) in enumerate(((new_pan, moved_pan), (new_tilt, moved_tilt))):
                    if moved:
                        ticks = self.board.angle_to_ticks(angle, self.args.pulse_min_us, self.args.pulse_max_us)
                        if pwm_relaxed[idx] or abs(ticks - last_ticks[idx]) >= 1:
                            self.board.set_pwm_ticks(channels[idx], 0, ticks)
                            last_ticks[idx] = ticks
                            wrote_any = True
                            wrote_axis[idx] = True
                            pwm_relaxed[idx] = False
                            settled_since[idx] = None

                    if not axis_pids[idx].active and not wrote_axis[idx]:
                        if settled_since[idx] is None:
                            settled_since[idx] = now
                        elif (
                            self.args.relax_on_rest
                            and not pwm_relaxed[idx]
                            and (now - settled_since[idx]) >= relax_delays[idx]
                        ):
                            # PCA9685 LEDn_FULL_OFF (bit 4 of OFF_H = 0x10 -> 4096):
                            # Cuts 50 Hz PWM signal completely so servo H-bridge draws 0 mA -> eliminates stall buzz!
                            self.board.set_pwm_ticks(channels[idx], 0, 4096)
                            pwm_relaxed[idx] = True
                    elif axis_pids[idx].active:
                        settled_since[idx] = None

                self.pose_history.record(now, new_pan, new_tilt)
                duty_window.append(1 if wrote_any else 0)

                self.pan_deg = new_pan
                self.tilt_deg = new_tilt
                self.err_pan = cur_ex
                self.err_tilt = cur_ey
                self.duty_pct = 100.0 * sum(duty_window) / len(duty_window)
                self.pwm_relaxed_pan = pwm_relaxed[0]
                self.pwm_relaxed_tilt = pwm_relaxed[1]
                both_quiet = pwm_relaxed[0] and pwm_relaxed[1]
                if mode_home and (pan_pid.active or tilt_pid.active):
                    self.state_label = "HOME"
                elif pan_pid.active or tilt_pid.active:
                    self.state_label = "TRACK"
                elif cmd is not None:
                    self.state_label = "REST-QUIET" if both_quiet else "REST"
                else:
                    self.state_label = "HOLD-QUIET" if both_quiet else "HOLD"

            self._return_to_idle_smoothly(pan_pid, tilt_pid, channels, last_ticks, pwm_relaxed)

        except Exception as exc:
            self.error = exc
            self.stop.set()
        finally:
            if self.board:
                for channel in (self.args.pan_channel, self.args.tilt_channel):
                    try:
                        self.board.set_pwm_ticks(channel, 0, 4096)
                    except OSError:
                        pass
                self.board.close()
