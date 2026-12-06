# AGENTS.md — Raspberry Pi 5 Active Speaker Tracking Runtime

Engineering instructions, architectural invariants, and learned hardware pitfalls for coding agents working in `/home/pi/speaker_tracking` (`c:\Users\ASUS\Downloads\YOLO26\rpi5_speaker_tracking`).

---

## 1. System & Hardware Identity
- **Target Device**: Raspberry Pi 5 (BCM2712, 4× Cortex-A76), SSH `pi@192.168.137.10`.
- **Runtime Path on Pi**: `/home/pi/speaker_tracking/` (untouched handover backup preserved at `/home/pi/speaker_tracking_backup_handover/` — **never delete or overwrite the backup**).
- **Python Environment**: `/home/pi/ai_env/bin/python` (Python 3.13.5). System apt packages (`/usr/lib/python3/dist-packages`, providing `picamera2` & `libcamera`) are appended at startup in `run_tracking.py` and `pipeline/__init__.py`.
- **Camera**: Pi Camera Module 3 Wide (`imx708_wide`) over PiSP hardware DMA.
- **Actuator**: Waveshare PCA9685 Pan-Tilt HAT on `/dev/i2c-1` (`0x40`, Pan = channel `0`, Tilt = channel `1`, `50 Hz`, `700–2300 µs`).
- **Networking**: Dual-homed — `eth0` (`192.168.137.10/24`, `ipv4.never-default yes`) handles low-latency laptop SSH/MJPEG; `wlan0` (`192.168.1.5/24`) handles internet/GitHub.

---

## 2. Modular Repository Map
- `run_tracking.py`: Thin CLI entrypoint setting OpenMP affinity env vars (`2 3`) BEFORE importing `cv2`/`ncnn`, re-exporting public symbols, and calling `pipeline.main()`.
- `pipeline/`:
  - `__init__.py`: Early OpenMP + `/usr/lib/python3/dist-packages` + `tracker/` `sys.path` initialization and public exports.
  - `system.py`: `pin_current_thread()`, `read_cpu_temp_c()`, `parse_model_imgsz()`, `LatestSlot`.
  - `config.py`: `ROOT` (`parent.parent`), `resolve_default_model()`, `parse_args()`.
  - `camera.py`: `CameraCaptureThread` (`Picamera2` PiSP DMA, `request_fov()` live switch, `rpicam-vid` fallback).
  - `detector.py`: `YoloNcnnFast` (ARMv8.2 FP16 + CLAHE), `DetectorWorkerThread`, `select_fovea_target()`.
  - `servo.py`: `Pca9685` Linux ioctl driver and `ServoThread` (50 Hz SIMC IBVS PID, per-axis auto-relax, smooth shutdown return-to-idle).
  - `stream.py`: `MjpegStream` (HTTP UI `/`, `/toggle_zoom`, `/toggle_boxes`, `/toggle_fov`, `/metrics.json`, `/snapshot.jpg`, `/stream.mjpg`, gentle 720p crop zoom, HUD rendering).
  - `app.py`: `main()` 4-core tracking loop.
- `tracker/`:
  - `constant_gain_kf.py`: Precomputed steady-state Kalman filter with truncation/occlusion-safe vertical snap (`ConstantGainKalmanFilter`).
  - `fasttracker_constant_gain.py`: `SpeakerFastTracker` (2-stage ByteTrack + Stage-2.5 `_associate_partial_occlusion`), `merge_same_person_boxes`, `adaptive_head_anchor`, `compute_group_hub_target`.
  - `stabilizer_pid.py`: `PinholeCameraModel`, `OneEuroFilter`, `ServoPoseHistory` (`tau_servo=0.09s`), `AxisIBVSPID`.
- Ops & Models:
  - `start_tracking.sh`: Launcher (`bg` / `fg` / `stop`), controlled via env vars `FPS`, `STREAM_FPS`, `FOV`, `MODEL`, `TILT_SIGN`, `PORT`, `EXTRA_ARGS`.
  - `power_watch.py`: Real-time 1 Hz PMIC ADC rail power (`W`), core `V x A`, `5V`, temperature, and fan RPM monitor.
  - `model_occ_320x576/` (default, `576x320`, ~27-28 ms FP16), `model_occ_256x416/` (~15.5 ms), & `model_occ_192x320/` (~8 ms): Active NCNN FP16 models exported from `p3p4_occ.pt`.

---

## 3. 4-Core Cortex-A76 Task Pinning
Do not break thread affinity (`--pin-cores` default `True`):
- **Core `{0}`**: `camera-capture`, `stream-encoder`, `mjpeg-http`.
- **Core `{1}`**: `main-tracker` (`main()` coordinator), `servo-control` (`50 Hz` deterministic loop).
- **Cores `{2, 3}`**: `detector-worker` + GNU OpenMP pool (`GOMP_CPU_AFFINITY="2 3"`, `ncnn_threads=2`).

---

## 4. Non-Negotiable Invariants & Learned Pitfalls

1. **OpenMP Startup & Wait Policy**:
   - `OMP_DYNAMIC=FALSE`, `OMP_PROC_BIND=true`, `GOMP_CPU_AFFINITY="2 3"` MUST be set before importing `cv2` or `ncnn`.
   - **DO NOT** set `OMP_WAIT_POLICY=PASSIVE` or `GOMP_SPINCOUNT=0`: tested on Pi 5 NCNN ARM64, forcing passive barriers increased `det_ms` from `15.5 ms` to `18.1 ms` and raised CPU load ~20% due to futex wake overhead.

2. **Model Choice & False-Positive Protection**:
   - Default model is `model_occ_320x576` (`P=0.8890`, `568x320` zero-resize `lores` + `576x320` input, `0` synthetic furniture false positives). Do **NOT** switch default to `context_deep` (`person_p3p4_context_deep_cutmix_lr001_seed0`), which hallucinated chairs/ceiling crops.
   - Keep strict new-track spawn gating (`det_thresh=0.35`, `new_track_thresh=0.40`, `min_hits=3` in group mode). Low-confidence matching (`0.18..0.35`) and Stage-2.5 `_associate_partial_occlusion` stay restricted to **already-confirmed tracks** so furniture never spawns tracks. Proactive Fovea / SAHI (`--enable-fovea`) is OFF by default and `app.py` enforces `min_k = 2` whenever `det_ms_ema > 22 ms` so high-res `model_occ_320x576` sustains 40 FPS without saturating Cores `{2, 3}` during servo rotation.

3. **Sensor FOV Modes & Live Reconfiguration**:
   - `natural` (`--fov-mode natural`, default): IMX708 `1536x864` center-crop -> `78.9° x 49.7°` rectilinear FOV (matches COCO lens distribution, boosts far/occluded pixel area `2.31x`, supports up to ~`120 FPS`).
   - `wide` (`--fov-mode wide`): IMX708 `2304x1296` full sensor -> `102.0° x 67.0°` (~`120°` diagonal), **hardware-capped at `56 FPS`**. `CameraCaptureThread.request_fov("wide")` intentionally rejects live switching if `fps > 56`.
   - HTML template `page = b"""..."""` in `pipeline/stream.py` is a Python `bytes` literal — **strictly ASCII only** (never put `°` or non-ASCII UTF-8 characters inside `b"""..."""`).

4. **Control Stability, Silent Servos & Graceful Stop**:
   - Always use closed-loop SIMC Delay-Safe IBVS (`Kp=2.30, Ki=0.17, Kd=0.07, servo_max_rate=82.0, servo_max_accel=210.0`, satisfying `Kp * L < 1/e`). Never re-introduce open-loop `world = cmd + opt_err` summing (causes hunting).
   - Keep per-axis PCA9685 `LEDn_FULL_OFF` (`4096`) auto-relax ON (`--relax-on-rest`, `--relax-after 0.35`): cuts PWM at rest so horizontal CSI-cable preload never causes tilt servo stall buzz (`REST-QUIET`).
   - Inside `ServoThread._return_to_idle_smoothly()` (`pipeline/servo.py`), ALWAYS pace ticks with `time.sleep(...)`, **NEVER** `self.stop.wait(...)` (because `self.stop` is already set during shutdown, `wait()` returns immediately in 0 ms!). Keep `servo.join(timeout=8.0)` in `pipeline/app.py` and the `10s` wait loop in `start_tracking.sh` so `./start_tracking.sh stop` never `SIGKILL`s the idle glide.

5. **Pi 5 OS Config & Windows-to-Pi Deployment**:
   - `/boot/firmware/config.txt` runs balanced DVFS (`arm_freq=2400`, `arm_freq_min=1500`, `arm_boost=1`, no `force_turbo`/`over_voltage_delta`) plus continuous fan curve (`dtparam=cooling_fan=on`, `fan_temp0=25000..fan_temp3=42000`) backed by `rpi5-fan-continuous.service`. If `fan1_input` ever drops to `0 RPM` with HAT mounted, check physical clearance between HAT/capacitor and fan blades.
   - Always run `sed -i 's/\r$//'` on files copied from Windows to Pi before executing (`#!/usr/bin/env ...` fails on CRLF).
   - When calling SSH from Windows PowerShell 5.1, avoid `&&`, `$()` command substitutions, and nested double quotes inside inline strings; prefer uploading `.sh` scripts or using `; if ($?) { ... }`.

---

## 5. Verification & Operations Commands
```bash
# Start / Restart / Stop tracking pipeline on Pi
cd /home/pi/speaker_tracking
./start_tracking.sh                 # background @ 40 FPS (default)
FPS=60 ./start_tracking.sh          # background @ 60 FPS (Natural FOV only)
./start_tracking.sh fg              # foreground
./start_tracking.sh stop            # smooth return-to-idle (~2.5s) then exit

# Monitor live power, core V/A, temp, and fan RPM (1 Hz)
./power_watch.py

# Verify syntax, live telemetry, and cooling
/home/pi/ai_env/bin/python -m py_compile run_tracking.py pipeline/*.py tracker/*.py
curl -s http://127.0.0.1:8080/metrics.json | python3 -m json.tool
vcgencmd measure_temp && cat /sys/devices/platform/cooling_fan/hwmon/hwmon*/fan1_input
```
