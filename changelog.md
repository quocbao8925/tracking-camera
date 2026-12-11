# Changelog — `refactor/core-pipeline`

- **Nhánh:** `refactor/core-pipeline`
- **Commit mới nhất trước changelog:** `9abb700` (`fix: prevent orange coast-box drift and servo chasing at far range`)
- **Tách nhánh từ:** `develop/mediapipe-osnet` (`928c9d5`)
- **Thay đổi code trong đợt refactor + fix (`928c9d5..9abb700`, chưa tính `changelog.md`):** `9 files changed, 154 insertions(+), 939 deletions(-)`
- **Tổng thay đổi code so với `main` (`b7cd5a6..9abb700`, chưa tính `changelog.md`):** `14 files changed, 3649 insertions(+), 1443 deletions(-)`
- **Quy mô codebase:** giảm từ `6,404` dòng xuống **`5,619` dòng** (`-785` dòng / `-12.3%`)

---

## 1. Sửa lỗi trôi box ảo màu cam & giật camera ở tầm xa ~5m (`9abb700`)

Khắc phục triệt để hiện tượng ở cự ly ~5m (khi box người chỉ rộng ~`60–80 px`) nếu rớt detection 1–2 nhịp AI sẽ sinh box ảo màu cam (`coast`) trôi sang bên cạnh làm servo quay đuổi theo rồi giật mạnh quay về:

1. **Chặn box `coast` lái servo trong `GROUP` mode (`pipeline/app.py`):**
   - Chỉ tính `head_targets` và `hub_anchor` từ các track đang có detection thật (`live_group_tracks = [t for t in tracks if not t[5]]`).
   - Khi tạm thời toàn bộ track đều `coast`, giữ nguyên vị trí bằng `servo.hold_position()` và không reset bộ lọc `OneEuroFilter` (`euro_pan` / `euro_tilt`) để camera không quay lệch theo box ảo và không giật khi bắt lại.
2. **Phanh gấp & đóng băng vận tốc Kalman khi `coast` (`tracker/fasttracker_constant_gain.py`):**
   - Trong `FastTrack.predict()` và `SpeakerFastTracker.predict_only()`: giữ nguyên dự đoán bình thường khi `time_since_update == 0` (giữa các nhịp AI), giảm mạnh vận tốc (`*= 0.40`) ở nhịp miss đầu (`time_since_update == 1`), và đưa vận tốc về `0` / dừng ngoại suy vị trí từ `time_since_update >= 2` để box màu cam đứng yên ngay vị trí cuối cùng thay vì trượt khỏi thân người.
3. **Khôi phục ngưỡng `new_track_thresh = 0.40` (`pipeline/app.py`):**
   - Hạ `new_track_thresh` ở `GROUP` mode từ `0.45` về lại `0.40` (`det_thresh + 0.05`) giống `main` để bắt lại người ở 5m nhanh và ổn định.

## 2. Những gì giữ lại & tối ưu so với `develop/mediapipe-osnet` (`928c9d5..15eee20`)

1. **MediaPipe Gesture Wakeup (ẩn khung xương 21 điểm trên HUD + sửa cache giả):**
   - Giữ đầy đủ cử chỉ **5 ngón (`OPEN_PALM` / `TWO_PALMS`, 3.0s)** để Lock/Switch Speaker & Unlock Group, và **2 ngón (`PEACE_SIGN`, 2.0s)** để Capture Photo (`/capture`, `_hud.jpg` + `_raw.jpg` + `.json`).
   - Gỡ bỏ `HAND_CONNECTIONS`, `hand_landmarks_2d`, `hand2_landmarks_2d` khỏi `pipeline/semantic.py` và `pipeline/stream.py` — **không còn vẽ khung xương/chấm khớp tay trên HUD**, chỉ giữ vòng tròn tiến độ `HOLD`, pill hành động và banner.
   - Sửa lỗi trong `MediaPipeHandRecognizer.detect_hands()`: không cache `_cached_palm` khi phân loại là `"NONE"` (tránh tình trạng model tiếp tục bypass/scan `10 Hz` lên vùng áo/trán giả trong nhiều tick).
2. **Re-ID cô đọng chỉ dùng OSNet x0.25 (`886 KB`):**
   - Thay `HybridReIDEngine` bằng `OSNetReIDEngine` (`osnet_x0_25_msmt17.onnx`, vector 512-D chuẩn hóa L2), lazy-load khi Lock Speaker, giữ đầy đủ tìm lại khi mất dấu (`SEARCHING`), anti-hijack audit định kỳ/crossover (`1.0–2.0 Hz`), và gallery anchor + dynamic slots.
3. **Giữ Auto-CLAHE (`pipeline/detector.py`):**
   - Kiểm chứng trên Raspberry Pi 5 (`568x320`): bước kiểm tra độ sáng chỉ tốn **`0.047 ms`** (khi phòng đủ sáng bỏ qua ngay) và chạy CLAHE tốn **`2.530 ms`** trên tiến trình AI con (Core `[2, 3]`) khi thiếu sáng/ngược sáng (`lux < 8` hoặc `mean_luma < 72`), hoàn toàn **0 ms ảnh hưởng lên Core 1 (`pipeline_fps`)**.
4. **PiSP Dual-Stream, GIL-free Detector & SharedMemory gọn nhẹ:**
   - Giữ `picamera2` PiSP dual-stream `56 FPS` (`natural 78.9° FOV`), `DetectorWorkerProcess` (SharedMemory trên `/dev/shm`), `FastTracker-CG` + Stage-2.6 `confirmed_prox`, PID servo (`tilt_center=93.0`), và cặp chỉ số `pipeline_fps` / `ai_fps`.
   - Thu gọn SharedMemory từ `8.3 MB` xuống **`1.8 MB`** (`(in_h+16)*(in_w+16)*3 * 3`), nằm gọn trong L3 cache `2 MB` của Pi 5.

## 3. Những phần đã gỡ bỏ vì dư thừa

- **Khung xương 21 điểm MediaPipe trên HUD** (`HAND_CONNECTIONS` loop trong `MjpegStream._draw_hand_overlay`) và `hand_landmarks_2d` trong JSON capture.
- **YuNet + SFace (`37.2 MB`) & Torso H-S Histogram** trong `pipeline/semantic.py`, `pipeline/app.py`, `pipeline/stream.py` (các file `.onnx` trong `models_semantic/` vẫn giữ nguyên trên đĩa cho nhánh `develop/mediapipe-osnet`).
- **Fovea / SAHI (`select_fovea_target`, 720p crop, `--enable-fovea`/`--no-fovea`, `fovea_*` metrics):** đã mặc định OFF với `model_occ_320x576` (`det_ms > 20 ms`), việc gỡ bỏ giúp thu gọn bộ nhớ SharedMemory 5×.
- **Fallback không dùng trên Pi 5:** gỡ `rpicam-vid`, OpenCV/Windows webcam fallback, `DetectorWorkerThread` (dùng chung GIL), và các nhánh `os.name == "nt"` / `webbrowser`.

## 4. Quy mô từng file trên `refactor/core-pipeline` (`5,619` dòng)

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
| Tracker | `tracker/fasttracker_constant_gain.py` | `1057` |
| Tracker | `tracker/stabilizer_pid.py` | `320` |

## 5. Kết quả kiểm chứng trên Raspberry Pi 5 (`model_occ_320x576`, `FPS=56`, `2400 MHz`)

- **Kiểm tra cú pháp (`py_compile`) & unit test:**
  - `tracking.py`, `pipeline/*.py`, `tracker/*.py` biên dịch đạt (`PYCOMPILE_OK`).
  - `OSNetReIDEngine` tạo vector chuẩn `(512,)` với `norm=1.00000`; `SpeakerIdentityGallery` enroll/score khớp đúng (`1.000`); `MediaPipeHandRecognizer.detect_hands()` trên ảnh rỗng trả về `(None, "NONE", None)` và không cache tay giả.
  - Bài test chống trôi coast (`vx = 8.0 px/frame` giả lập, 20 chu kỳ miss liên tiếp): tổng độ trôi chỉ **`18.85 px`** và đóng băng hoàn toàn từ `time_since_update >= 2` (`COAST_FREEZE_OK`).
- **Chạy thực tế `./tracking.sh` (kiểm chứng sau bản vá `9abb700`, 12s live run):**
  - `pipeline_fps`: **`55.8–56.1`** (`12s metrics.json: 56.1`)
  - `ai_fps`: **`29.1–30.2`** (`12s metrics.json: 29.7`)
  - SharedMemory `/dev/shm/psm_*`: **`1.8 MB`** khi đang chạy; dọn sạch **`0`** file và không còn tiến trình con sau `./tracking.sh stop`.
  - Nhiệt độ SoC: **`47.4–51.2°C`**.
