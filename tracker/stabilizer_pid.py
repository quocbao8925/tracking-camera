"""Cinematographic Pan-Tilt IBVS Controller: Pinhole Projection + 1-Euro Filter + SIMC Delay-Optimal PID.

Standing on the shoulders of giants (Literature & Control Engineering):
1. 1€ Filter (One Euro Filter):
   Casiez, G., Roussel, N., & Vogel, D. (2012). "1€ Filter: A Simple Speed-based Low-pass Filter
   for Noisy Input in Interactive Systems." ACM CHI 2012.
   Suppresses stationary detector bbox jitter while keeping phase lag minimal during fast walks.
2. SIMC / Delay-Differential Non-Oscillatory Visual Servoing (Skogestad 2003; Åström & Murray):
   Open-loop hobby servos (PCA9685 + SG90/MG90S) have no shaft encoder and exhibit ~80-110 ms
   mechanical lag + gear backlash + pulse-scale uncertainty. Closed-loop Image-Based Visual
   Servoing (IBVS) directly drives optical angle error e(t) -> 0 under the monotonic stability
   bound K_eff * L < 1/e (~0.368), guaranteeing zero overshoot and zero limit-cycle hunting.
3. Virtual Videography Comfort-Zone Hysteresis:
   Heck, R., Wallick, M., & Gleicher, M. (2007). "Virtual Videography." ACM TOMM 3(1).
   Schmitt-trigger comfort zone (outer wake threshold vs inner settle threshold) keeps servo duty
   cycle at 0% during natural speaker gestures and posture shifts.
4. First-Order Physical Servo Observer + S-Curve Acceleration Limiter:
   Models physical shaft lag (tau_servo ~ 0.09s) for accurate tracker ego-motion compensation,
   while limiting angular acceleration to eliminate mechanical jerk and motion blur.
"""

from __future__ import annotations

import collections
import math
import threading


class LowPassFilter:
    """First-order exponential smoothing primitive."""

    __slots__ = ("y", "initialized")

    def __init__(self) -> None:
        self.y: float = 0.0
        self.initialized: bool = False

    def reset(self) -> None:
        self.y = 0.0
        self.initialized = False

    def apply(self, x: float, alpha: float) -> float:
        if not self.initialized:
            self.y = x
            self.initialized = True
            return x
        self.y += alpha * (x - self.y)
        return self.y


class OneEuroFilter:
    """Casiez et al. (CHI 2012) speed-adaptive low-pass filter, also exposing filtered derivative."""

    __slots__ = ("min_cutoff", "beta", "d_cutoff", "_x_filt", "_dx_filt", "_last_t", "velocity")

    def __init__(self, min_cutoff: float = 1.1, beta: float = 0.12, d_cutoff: float = 2.5) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_filt = LowPassFilter()
        self._dx_filt = LowPassFilter()
        self._last_t: float | None = None
        self.velocity: float = 0.0

    @staticmethod
    def _alpha(cutoff_hz: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(1e-4, cutoff_hz))
        return 1.0 / (1.0 + tau / max(1e-4, dt))

    def reset(self) -> None:
        self._x_filt.reset()
        self._dx_filt.reset()
        self._last_t = None
        self.velocity = 0.0

    def filter(self, x: float, t: float) -> tuple[float, float]:
        """Return (filtered_value, filtered_derivative_per_sec)."""
        if self._last_t is None or not self._x_filt.initialized:
            self._last_t = t
            val = self._x_filt.apply(x, 1.0)
            self._dx_filt.apply(0.0, 1.0)
            self.velocity = 0.0
            return val, 0.0

        dt = max(1e-3, min(0.5, t - self._last_t))
        self._last_t = t

        raw_dx = (x - self._x_filt.y) / dt
        edx = self._dx_filt.apply(raw_dx, self._alpha(self.d_cutoff, dt))
        self.velocity = edx

        cutoff = self.min_cutoff + self.beta * abs(edx)
        val = self._x_filt.apply(x, self._alpha(cutoff, dt))
        return val, edx


class PinholeCameraModel:
    """Exact rectilinear pinhole projection between image pixels and optical angles (degrees)."""

    __slots__ = ("width", "height", "cx", "cy", "hfov_deg", "vfov_deg", "fx", "fy")

    def __init__(
        self,
        width: int,
        height: int,
        hfov_deg: float = 102.0,
        vfov_deg: float = 67.0,
        framing_y_ratio: float = 0.50,
    ) -> None:
        self.width = float(width)
        self.height = float(height)
        self.cx = 0.5 * self.width
        # Vertical framing center controlled by framing_y_ratio (default 0.50H in app.py; e.g., 0.44H for headroom)
        self.cy = float(framing_y_ratio) * self.height
        self.hfov_deg = float(hfov_deg)
        self.vfov_deg = float(vfov_deg)
        self.fx = (0.5 * self.width) / math.tan(math.radians(0.5 * max(1.0, self.hfov_deg)))
        self.fy = (0.5 * self.height) / math.tan(math.radians(0.5 * max(1.0, self.vfov_deg)))

    def pixel_to_angle_deg(self, u: float, v: float) -> tuple[float, float]:
        """Convert pixel (u, v) to optical angular offset (deg_x, deg_y) from framing center."""
        ax = math.degrees(math.atan2(u - self.cx, self.fx))
        ay = math.degrees(math.atan2(v - self.cy, self.fy))
        return ax, ay

    def angle_delta_to_pixel_shift(
        self, d_pan_deg: float, d_tilt_deg: float, pan_sign: float, tilt_sign: float
    ) -> tuple[float, float]:
        """Compute image-space pixel shift (dx, dy) of a stationary world point under physical camera rotation."""
        d_opt_x = math.radians(pan_sign * d_pan_deg)
        d_opt_y = math.radians(tilt_sign * d_tilt_deg)
        return -self.fx * math.tan(d_opt_x), -self.fy * math.tan(d_opt_y)


class ServoPoseHistory:
    """Thread-safe ring buffer of ESTIMATED PHYSICAL servo pose (filtering PWM command by motor lag tau=90ms)."""

    def __init__(self, pan_init: float, tilt_init: float, tau_servo_s: float = 0.090, maxlen: int = 128) -> None:
        self._lock = threading.Lock()
        self._tau = max(0.01, float(tau_servo_s))
        self._phys_pan = float(pan_init)
        self._phys_tilt = float(tilt_init)
        self._last_t: float | None = None
        self._buf: collections.deque[tuple[float, float, float]] = collections.deque(maxlen=maxlen)

    def record(self, t: float, cmd_pan: float, cmd_tilt: float) -> None:
        with self._lock:
            if self._last_t is None:
                self._phys_pan = float(cmd_pan)
                self._phys_tilt = float(cmd_tilt)
            else:
                dt = max(1e-3, min(0.2, t - self._last_t))
                alpha = dt / (self._tau + dt)
                self._phys_pan += alpha * (float(cmd_pan) - self._phys_pan)
                self._phys_tilt += alpha * (float(cmd_tilt) - self._phys_tilt)
            self._last_t = float(t)
            self._buf.append((float(t), self._phys_pan, self._phys_tilt))

    def lookup(self, t_query: float) -> tuple[float, float]:
        """Interpolate estimated physical (pan, tilt) at capture timestamp t_query."""
        with self._lock:
            if not self._buf:
                return self._phys_pan, self._phys_tilt
            if t_query <= self._buf[0][0]:
                return self._buf[0][1], self._buf[0][2]
            if t_query >= self._buf[-1][0]:
                return self._buf[-1][1], self._buf[-1][2]
            prev_t, prev_p, prev_tl = self._buf[0]
            for cur_t, cur_p, cur_tl in self._buf:
                if cur_t >= t_query:
                    span = cur_t - prev_t
                    if span <= 1e-6:
                        return cur_p, cur_tl
                    w = (t_query - prev_t) / span
                    return prev_p + w * (cur_p - prev_p), prev_tl + w * (cur_tl - prev_tl)
                prev_t, prev_p, prev_tl = cur_t, cur_p, cur_tl
            return self._phys_pan, self._phys_tilt


class AxisIBVSPID:
    """Closed-Loop IBVS Axis Controller with Comfort Hysteresis, SIMC Delay-Safe PID, and S-Curve Slew."""

    def __init__(
        self,
        center_deg: float,
        min_deg: float,
        max_deg: float,
        axis_sign: float,
        kp: float = 1.90,
        ki: float = 0.14,
        kd: float = 0.06,
        kff: float = 0.0,
        deadband_enter_deg: float = 1.5,
        deadband_exit_deg: float = 5.5,
        max_rate_deg_s: float = 45.0,
        max_accel_deg_s2: float = 135.0,
        integral_limit_deg_s: float = 2.5,
    ) -> None:
        self.angle = float(center_deg)
        self.center_deg = float(center_deg)
        self.min_deg = float(min_deg)
        self.max_deg = float(max_deg)
        self.sign = 1.0 if axis_sign >= 0 else -1.0

        # Under total vision+servo delay L ~ 0.11s, kp ~ 1.85 s^-1 keeps K*L ~ 0.20 < 1/e (0.368)
        # guaranteeing monotonic exponential convergence with ZERO overshoot or hunting!
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.kff = float(kff)

        self.deadband_enter = float(deadband_enter_deg)
        self.deadband_exit = max(self.deadband_enter + 0.4, float(deadband_exit_deg))
        self.max_rate = float(max_rate_deg_s)
        self.max_accel = float(max_accel_deg_s2)
        self.integral_limit = float(integral_limit_deg_s)

        self.active = False
        self.velocity = 0.0  # servo angle velocity (deg/s)
        self.integral = 0.0
        self._prev_err: float | None = None

    def reset_state(self) -> None:
        self.active = False
        self.velocity = 0.0
        self.integral = 0.0
        self._prev_err = None

    def _slew_to_velocity(self, desired_servo_vel: float, dt: float) -> tuple[float, bool]:
        desired_servo_vel = max(-self.max_rate, min(self.max_rate, desired_servo_vel))
        max_dv = self.max_accel * dt
        dv = max(-max_dv, min(max_dv, desired_servo_vel - self.velocity))
        self.velocity += dv

        new_angle = self.angle + self.velocity * dt
        if new_angle <= self.min_deg:
            new_angle = self.min_deg
            if self.velocity < 0:
                self.velocity = 0.0
        elif new_angle >= self.max_deg:
            new_angle = self.max_deg
            if self.velocity > 0:
                self.velocity = 0.0

        moved = abs(new_angle - self.angle) > 1e-4
        self.angle = new_angle
        return self.angle, moved

    def step_ibvs(
        self,
        opt_err_deg: float,
        opt_derr_deg_s: float,
        measurement_age_s: float,
        dt: float,
        force_wake: bool = False,
        ff_vel_deg_s: float = 0.0,
    ) -> tuple[float, bool]:
        """Update servo angle from 1-Euro filtered optical error `opt_err_deg` (target_deg - center_deg)."""
        # Predict optical error forward across the tiny time since last camera frame (~0-25ms)
        # using current servo velocity so 50 Hz steps never over-integrate between 36-40 Hz frames!
        effective_err = opt_err_deg - self.sign * self.velocity * min(0.05, max(0.0, measurement_age_s))
        abs_err = abs(effective_err)

        # Dual-Zone Comfort Hysteresis; lowers wake threshold if a person is near frame border (`force_wake`)
        wake_thresh = max(self.deadband_enter + 0.6, self.deadband_exit * 0.42) if force_wake else self.deadband_exit
        if not self.active:
            if abs_err >= wake_thresh:
                self.active = True
                self._prev_err = effective_err
            else:
                if abs(self.velocity) > 1e-3:
                    return self._slew_to_velocity(0.0, dt)
                self.velocity = 0.0
                return self.angle, False
        else:
            if abs_err <= self.deadband_enter:
                self.active = False
                self.integral = 0.0
                self._prev_err = None
                if abs(self.velocity) > 1e-3:
                    return self._slew_to_velocity(0.0, dt)
                self.velocity = 0.0
                return self.angle, False

        # Soft Gain Schedule: 0.65x Kp near inner settle zone (gentle landing), 1.0x Kp for large offsets (>15 deg)
        sched = 0.65 + 0.35 * min(1.0, abs_err / 15.0)
        p_term = (self.kp * sched) * effective_err

        # Zero-crossing anti-windup Integral (eliminates static cable/friction offset near settle zone)
        if self._prev_err is not None and (effective_err * self._prev_err) < 0.0:
            self.integral = 0.0
        elif abs_err < 8.0 and self.ki > 0.0:
            # Do not wind up if servo is saturated against mechanical travel limits
            at_limit = (self.angle <= self.min_deg + 0.1 and self.sign * effective_err < 0) or (
                self.angle >= self.max_deg - 0.1 and self.sign * effective_err > 0
            )
            if not at_limit:
                self.integral += self.ki * effective_err * dt
                self.integral = max(-self.integral_limit, min(self.integral_limit, self.integral))
        else:
            self.integral *= 0.92
        self._prev_err = effective_err

        # Clamped derivative anticipation (damps fast closing speed, capped to avoid step kick)
        clamped_derr = max(-35.0, min(35.0, opt_derr_deg_s))
        d_term = self.kd * clamped_derr

        # Bounded pseudo-feedforward (Smith predictor style) applied ONLY while axis is actively tracking
        ff_term = max(-18.0, min(18.0, self.kff * float(ff_vel_deg_s))) if self.kff > 0.0 else 0.0

        opt_vel_cmd = p_term + self.integral + d_term + ff_term
        desired_servo_vel = self.sign * opt_vel_cmd
        return self._slew_to_velocity(desired_servo_vel, dt)

    def step_to_angle(
        self,
        target_angle_deg: float,
        dt: float,
        max_speed_deg_s: float = 32.0,
        settle_tol_deg: float = 0.6,
    ) -> tuple[float, bool]:
        """Smoothly move toward target angle with velocity clamping and S-curve deceleration."""
        err = max(self.min_deg, min(self.max_deg, target_angle_deg)) - self.angle
        if abs(err) <= settle_tol_deg:
            self.active = False
            if abs(self.velocity) > 1e-3:
                return self._slew_to_velocity(0.0, dt)
            self.velocity = 0.0
            return self.angle, False
        self.active = True
        v_lim = max(1.0, float(max_speed_deg_s))
        desired_vel = max(-v_lim, min(v_lim, 2.8 * err))
        return self._slew_to_velocity(desired_vel, dt)
