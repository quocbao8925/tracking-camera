# Changelog — `develop/mediapipe-osnet`

- **Nhánh:** `develop/mediapipe-osnet`
- **Commit mới nhất trước changelog:** `928c9d5` (`checkpoint: mediapipe-osnet + gil-free ncnn + pipeline/ai fps`)
- **Tag:** `checkpoint-mediapipe-osnet`
- **So với nhánh gốc:** `main` (`b7cd5a6`)
- **Tổng thay đổi (`b7cd5a6..928c9d5`):** `14 files changed, 4166 insertions(+), 1175 deletions(-)` (tổng codebase: `6,404` dòng)

---

## 1. Kiến trúc & Tối ưu hiệu năng chính

- **Tách NCNN detector sang process riêng để thoát Python GIL (`pipeline/detector.py`):**
  - Thêm `_detector_process_main` và `DetectorWorkerProcess` sử dụng `multiprocessing.shared_memory`, pin cố định vào cores `[2, 3]` (2 threads NCNN FP16).
  - Giải quyết hiện tượng `ncnn 1.0.20260114` giữ Python GIL ~`28.3 ms` mỗi lần suy luận khiến tracker trên Core 1 và capture trên Core 0 bị nghẽn xuống ~29 FPS.
- **Chuẩn hóa cách đo FPS cho toàn pipeline (`pipeline/app.py`, `pipeline/stream.py`):**
  - Tinh gọn các chỉ số latency/FPS rời rạc, chỉ giữ lại 2 chỉ số đại diện:
    - `pipeline_fps`: tốc độ xử lý thực tế của vòng lặp tracker chính trên Core 1.
    - `ai_fps`: tốc độ suy luận thực tế của model NCNN YOLO trên Cores `[2, 3]`.
- **Cấu hình camera & pipeline (`pipeline/camera.py`, `pipeline/config.py`, `tracking.py`, `tracking.sh`):**
  - Nâng tốc độ mặc định lên `FPS=56` với chế độ góc nhìn `natural` (78.9° FOV) qua `picamera2` PiSP dual-stream (`1536x864` sensor -> `main: 1280x720`, `lores: 568x320`).
  - Bổ sung Fovea/SAHI (`select_fovea_target`) và Auto-CLAHE tiền xử lý vùng xa/thiếu sáng.
  - Đổi entrypoint `run_tracking.py` -> `tracking.py`, `start_tracking.sh` -> `tracking.sh`; cập nhật `tilt_center=93.0`.
- **Semantic Pipeline (`pipeline/semantic.py`, `+1601` dòng):**
  - Tích hợp MediaPipe Gesture Wakeup (tần suất `3.0 Hz` idle / `10 Hz` active) để kích hoạt nhận diện cử chỉ tay.
  - Tích hợp Re-ID (YuNet / SFace / OSNet, lazy-load khi lock mục tiêu) và tính năng chụp ảnh tự động (`write_capture_files`, endpoints `/capture`, `/unlock_group`).
  - Cập nhật `.gitignore` bỏ qua `models_semantic/` và `captures/`.
- **Cải tiến Tracker & Servo (`tracker/fasttracker_constant_gain.py`, `pipeline/servo.py`):**
  - Bổ sung Stage-2.6 `confirmed_prox` và bộ lọc nested/limb containment suppression chống nhảy ID / tách nhầm chi thể.
  - Thêm hook liên kết Re-ID lock trong `FastTracker` và cập nhật docstring cho `pipeline/servo.py`.

## 2. Danh sách file thay đổi (`b7cd5a6..928c9d5`)

| File | Thay đổi chính |
| :--- | :--- |
| `.gitignore` | Thêm `models_semantic/` và `captures/` (`+6` dòng) |
| `pipeline/__init__.py` | Cập nhật export cho pipeline và semantic module |
| `pipeline/app.py` | Tích hợp `DetectorWorkerProcess`, `semantic`, `pipeline_fps` / `ai_fps`, `/capture`, `/unlock_group` |
| `pipeline/camera.py` | PiSP dual-stream `56 FPS`, `natural` FOV, Fovea/SAHI, Auto-CLAHE |
| `pipeline/config.py` | Thêm tham số semantic, Re-ID, capture, Fovea, Auto-CLAHE, `FPS=56` |
| `pipeline/detector.py` | Thêm `DetectorWorkerProcess` & `_detector_process_main` (`+329` dòng) |
| `pipeline/semantic.py` | Tạo mới (`+1601` dòng): MediaPipe Gesture + Re-ID + Capture |
| `pipeline/servo.py` | Cập nhật docstring |
| `pipeline/stream.py` | Overlay gesture skeleton, Re-ID status, capture UI, `pipeline_fps`/`ai_fps` |
| `tracker/constant_gain_kf.py` | Tinh chỉnh Kalman filter đồng bộ tốc độ frame mới |
| `tracker/fasttracker_constant_gain.py` | Stage-2.6 `confirmed_prox`, containment suppression, Re-ID hooks |
| `tracker/stabilizer_pid.py` | Đồng bộ tham số PID ổn định tracking |
| `run_tracking.py` -> `tracking.py` | Đổi tên & cập nhật CLI entrypoint |
| `start_tracking.sh` -> `tracking.sh` | Đổi tên & cập nhật mặc định `FPS=56`, `tilt_center=93.0`, `--fov-mode natural` |

## 3. Kết quả đo thực tế trên Raspberry Pi 5 (`model_occ_320x576`, `FPS=56`, `2400 MHz`)

- **Trước khi tách GIL-free (`DetectorWorkerThread` + MediaPipe ON):**
  - `pipeline_fps`: `29.0–29.4` | `ai_fps`: `28.5–28.9` | Nhiệt độ: `56.5°C` (bị nghẽn GIL `~28.3 ms`).
- **Tại checkpoint `928c9d5` (`DetectorWorkerProcess` GIL-free + MediaPipe ON, chạy demo 55s / 6,647 frames):**
  - `pipeline_fps`: `55.8–56.3`
  - `ai_fps`: `24.1–30.1` (dao động giảm ở giữa phiên khi MediaPipe nhận nhầm cử chỉ tay trên mặt/áo và chuyển sang `10 Hz`)
  - Nhiệt độ: `58.4–66.1°C`
