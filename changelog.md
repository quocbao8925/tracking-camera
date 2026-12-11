# Changelog — `refactor/core-pipeline`

- **Nhánh:** `refactor/core-pipeline`
- **Commit mới nhất trước changelog:** `15eee20` (`refactor: hide MediaPipe HUD skeleton, simplify Re-ID to OSNet x0.25, remove Fovea & non-Pi5 fallbacks`)
- **Tách nhánh từ:** `develop/mediapipe-osnet` (`928c9d5`)
- **Thay đổi trong đợt clean (`928c9d5..15eee20`):** `8 files changed, 138 insertions(+), 928 deletions(-)`
- **Tổng thay đổi ròng so với `main` (`b7cd5a6..15eee20`):** `14 files changed, 3640 insertions(+), 1439 deletions(-)`
- **Quy mô codebase:** giảm từ `6,404` dòng xuống **`5,614` dòng** (`-790` dòng / `-12.3%`)

---

## 1. Những gì giữ lại & tối ưu so với `develop/mediapipe-osnet` (`928c9d5..15eee20`)

1. **MediaPipe Gesture Wakeup (ẩn khung xương 21 điểm trên HUD + sửa cache giả):**
   - Giữ đầy đủ cử chỉ **5 ngón (`OPEN_PALM` / `TWO_PALMS`, 3.0s)** để Lock/Switch Speaker & Unlock Group, và **2 ngón (`PEACE_SIGN`, 2.0s)** để Capture Photo (`/capture`, `_hud.jpg` + `_raw.jpg` + `.json`).
   - Gỡ bỏ `HAND_CONNECTIONS`, `hand_landmarks_2d`, `hand2_landmarks_2d` khỏi `pipeline/semantic.py` và `pipeline/stream.py` — **không còn vẽ khung xương/chấm khớp tay trên HUD**, chỉ giữ vòng tròn tiến độ `HOLD`, pill hành động và banner.
   - Sửa lỗi trong `MediaPipeHandRecognizer.detect_hands()`: không cache `_cached_palm` khi phân loại là `"NONE"` (trước đó khiến model tiếp tục bypass/scan `10 Hz` lên vùng áo/trán giả trong nhiều tick).
2. **Re-ID cô đọng chỉ dùng OSNet x0.25 (`886 KB`):**
   - Thay `HybridReIDEngine` bằng `OSNetReIDEngine` (`osnet_x0_25_msmt17.onnx`, vector 512-D chuẩn hóa L2), lazy-load khi Lock Speaker, giữ đầy đủ tìm lại khi mất dấu (`SEARCHING`), anti-hijack audit định kỳ/crossover (`1.0–2.0 Hz`), và gallery anchor + dynamic slots.
3. **Giữ Auto-CLAHE (`pipeline/detector.py`):**
   - Kiểm chứng trên Raspberry Pi 5 (`568x320`): bước kiểm tra độ sáng chỉ tốn **`0.047 ms`** (khi phòng đủ sáng bỏ qua ngay) và chạy CLAHE tốn **`2.530 ms`** trên tiến trình AI con (Core `[2, 3]`) khi thiếu sáng/ngược sáng (`lux < 8` hoặc `mean_luma < 72`), hoàn toàn **0 ms ảnh hưởng lên Core 1 (`pipeline_fps`)**.
4. **PiSP Dual-Stream, GIL-free Detector, Tracker & Servo:**
   - Giữ `picamera2` PiSP dual-stream `56 FPS` (`natural 78.9° FOV`), `DetectorWorkerProcess` (SharedMemory trên `/dev/shm`), `FastTracker-CG` + Stage-2.6 `confirmed_prox`, PID servo (`tilt_center=93.0`), và cặp chỉ số `pipeline_fps` / `ai_fps`.
   - Thu gọn SharedMemory từ `8.3 MB` xuống **`1.8 MB`** (`(in_h+16)*(in_w+16)*3 * 3`), nằm gọn trong L3 cache `2 MB` của Pi 5.

## 2. Những phần đã gỡ bỏ vì dư thừa

- **Khung xương 21 điểm MediaPipe trên HUD** (`HAND_CONNECTIONS` loop trong `MjpegStream._draw_hand_overlay`) và `hand_landmarks_2d` trong JSON capture.
- **YuNet + SFace (`37.2 MB`) & Torso H-S Histogram** trong `pipeline/semantic.py`, `pipeline/app.py`, `pipeline/stream.py` (dù giữ nguyên các file `.onnx` trong `models_semantic/` trên đĩa cho nhánh `develop/mediapipe-osnet`).
- **Fovea / SAHI (`select_fovea_target`, 720p crop, `--enable-fovea`/`--no-fovea`, `fovea_*` metrics):** đã mặc định OFF với `model_occ_320x576` (`det_ms > 20 ms`), việc gỡ bỏ giúp thu gọn bộ nhớ SharedMemory 5×.
- **Fallback không dùng trên Pi 5:** gỡ `rpicam-vid`, OpenCV/Windows webcam fallback, `DetectorWorkerThread` (dùng chung GIL), và các nhánh `os.name == "nt"` / `webbrowser`.

## 3. Quy mô từng file trên `refactor/core-pipeline` (`5,614` dòng)

| Nhóm | File | Số dòng |
| :--- | :--- | :---: |
| Entrypoint | `tracking.py` | `56` |
| Entrypoint | `tracking.sh` | `59` |
| Pipeline | `pipeline/__init__.py` | `50` |
| Pipeline | `pipeline/app.py` | `679` |
| Pipeline | `pipeline/camera.py` | `199` |
| Pipeline | `pipeline/config.py` | `110` |
| Pipeline | `pipeline/detector.py` | `418` |
| Pipeline | `pipeline/semantic.py` | `1324` |
| Pipeline | `pipeline/servo.py` | `301` |
| Pipeline | `pipeline/stream.py` | `748` |
| Pipeline | `pipeline/system.py` | `94` |
| Tracker | `tracker/constant_gain_kf.py` | `204` |
| Tracker | `tracker/fasttracker_constant_gain.py` | `1052` |
| Tracker | `tracker/stabilizer_pid.py` | `320` |

## 4. Kết quả kiểm chứng trên Raspberry Pi 5 (`model_occ_320x576`, `FPS=56`, `2400 MHz`)

- **Kiểm tra cú pháp (`py_compile`) & unit test:**
  - `tracking.py`, `pipeline/*.py`, `tracker/*.py` biên dịch đạt (`PYCOMPILE_OK`).
  - `OSNetReIDEngine` tạo vector chuẩn `(512,)` với `norm=1.00000`; `SpeakerIdentityGallery` enroll/score khớp đúng (`1.000`); `MediaPipeHandRecognizer.detect_hands()` trên ảnh rỗng trả về `(None, "NONE", None)` và không cache tay giả.
- **Chạy thực tế `./tracking.sh` (20s live run):**
  - `pipeline_fps`: **`55.6–56.2`** (`10s: 55.6`, `20s: 56.0`)
  - `ai_fps`: **`27.3–30.2`** (`10s: 29.5`, `20s: 29.5`)
  - SharedMemory `/dev/shm/psm_*`: **`1.8 MB`** khi đang chạy; dọn sạch **`0`** file và không còn tiến trình con sau `./tracking.sh stop`.
  - Nhiệt độ SoC: **`50.7–56.2°C`** (mát hơn đáng kể so với đỉnh `66.1°C` của checkpoint trước đó).
