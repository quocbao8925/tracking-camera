# Raspberry Pi 5 Active Speaker Tracking (40 FPS Multi-Core PiSP + YOLO26 Occlusion-Aware NCNN FP16 + Natural 79° FOV + Silent SIMC PID)

Real-time ~40 FPS active framing runtime for **Raspberry Pi 5**, **Pi Camera Module 3 Wide (`imx708_wide`)**, **YOLO26 `p3p4-context-occ` (`model_occ_256x416`) NCNN FP16**, **Partial-Occlusion `SpeakerFastTracker`**, and **Waveshare PCA9685 Pan-Tilt HAT**.

## Key Capabilities

1. **Far-Range & Occlusion Resilience (Zero False Positives)**:
   - **Natural `78.9° x 49.7°` Sensor Mode (`1536x864` default, `--fov-mode natural`)**: Eliminates `120°` ultra-wide barrel/perspective mismatch against COCO training data and boosts optical pixel area on far/occluded people by **`2.31x`** while Pan-Tilt (`25°–155°`) sweeps `208.9°` of the room (`--fov-mode wide` restores `120°` diagonal if needed).
   - **Occlusion-Guided `model_occ_256x416` (`P=0.8890`, ~15.5 ms FP16)**: Trained with `DetectOcc` occlusion guidance + `416x256` 16:9 resolution + 720p Foveated ROI recovery (`3.9x` base pixel area, up to `15x` in fovea) with zero furniture hallucinations.
   - **Stage-2.5 Partial-Occlusion Tracker & Truncation-Safe Constant-Gain KF**: Preserves exact Track IDs when speakers step behind or emerge from behind desks, chairs, or podiums without velocity explosions.

2. **100% Silent Tilt & Pan Servo Control (`REST-QUIET` / `HOLD-QUIET`)**:
   - Per-axis independent PCA9685 `LEDn_FULL_OFF` (`4096`) auto-relax (`--relax-after 0.35`, enabled by default): cuts 50 Hz stall current to `0 mA` within `0.35s` after settling so the Tilt servo never buzzes/hums at horizontal angles (even while Pan is rotating!).

3. **4-Core Cortex-A76 Task Pinning & Interactive Web UI (`http://192.168.137.10:8080/`)**:
   - **Core `0`**: `Picamera2` PiSP DMA (`1536x864` -> `main=1280x720` + `lores=416x234`) + gentle digital zoom (`1.00x–1.45x`) & MJPEG HTTP server (`/toggle_zoom`, `/toggle_boxes`, `/toggle_fov` live switch `FOV 80° <-> 120°`).
   - **Core `1`**: **38–40 FPS** non-blocking `SpeakerFastTracker` coordinator + **50 Hz** SIMC S-Curve IBVS PID.
   - **Cores `2, 3`**: Dedicated ARMv8.2 FP16 NCNN worker (`model_occ_256x416` + 720p Foveated ROI).

## Run on Raspberry Pi 5

Use the local launcher script `/home/pi/speaker_tracking/start_tracking.sh` (edit `FPS=`, `STREAM_FPS=`, `FOV=` at the top of the file):

```bash
cd /home/pi/speaker_tracking
./start_tracking.sh           # background (log: run.log)
./start_tracking.sh fg        # foreground
./start_tracking.sh stop      # stop
./power_watch.py              # monitor PMIC power (W), core V/A, temp, and fan RPM every 1s
FPS=50 FOV=wide ./start_tracking.sh
```

## Module Layout

- `run_tracking.py`: thin CLI entrypoint setting OpenMP core affinity and launching `pipeline.main()`.
- `pipeline/`: modular runtime package (`system.py`, `config.py`, `camera.py`, `detector.py`, `servo.py`, `stream.py`, `app.py`).
- `tracker/`: Kalman filter, FastTracker occlusion association, and SIMC IBVS PID (`constant_gain_kf.py`, `fasttracker_constant_gain.py`, `stabilizer_pid.py`).
