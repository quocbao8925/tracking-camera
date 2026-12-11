# Changelog — `refactor/core-pipeline`

- **Nhánh:** `refactor/core-pipeline`
- **Commit mới nhất trước changelog:** `ffaada2` (`perf: fix MJPEG 24 FPS phase pacing, enable TCP_NODELAY/SO_SNDBUF`)
- **Tách nhánh từ:** `develop/mediapipe-osnet` (`928c9d5`)
- **Thay đổi code trong đợt refactor + fix (`928c9d5..ffaada2`, chưa tính `changelog.md`):** `9 files changed, 178 insertions(+), 944 deletions(-)`
- **Tổng thay đổi code so với `main` (`b7cd5a6..ffaada2`, chưa tính `changelog.md`):** `14 files changed, 3672 insertions(+), 1447 deletions(-)`
- **Quy mô codebase:** giảm từ `6,404` dòng xuống **`5,638` dòng** (`-766` dòng / `-12.0%`)

---

## 1. Tối ưu Web Streaming 24 FPS mượt & chống khựng Wi-Fi (`ffaada2` + cấu hình Pi)

Khắc phục hiện tượng stream MJPEG bị hụt FPS xuống `14.3–14.9 FPS` và tránh đứng hình tích tụ buffer TCP qua Wi-Fi (trong khi `pipeline_fps` / `ai_fps` vẫn giữ nguyên):

1. **Điều nhịp phase accumulator đạt đúng `24 FPS` (`pipeline/stream.py`, `pipeline/app.py`):**
   - Trong `pipeline/app.py`: chỉnh `stream_push_interval = min(0.015, 0.45 / max(1.0, float(args.stream_fps)))` để đẩy mọi frame `56 FPS` tới `stream.submit()`.
   - Trong `pipeline/stream.py`: thay bộ lọc `now - self.last_publish < interval` ở `_run_encoder()` (vốn làm rớt ~40% khung hình do lệch pha `35.7 ms` vs `41.7 ms`) bằng phase accumulator `_next_publish_t` đặt lịch đúng chu kỳ `41.7 ms` (`~24 FPS`).
2. **Tối ưu socket TCP cho MJPEG live (`pipeline/stream.py`):**
   - Bật `TCP_NODELAY = 1` trong `Handler.setup()` để bỏ Nagle delay.
   - Giới hạn `SO_SNDBUF = 65536` (`64 KB`) và `settimeout(5.0)` trên kết nối `/stream.mjpg` để không dồn hàng đợi JPEG cũ khi Wi-Fi nhiễu.
3. **Tắt Wi-Fi Power Save trên Raspberry Pi 5:**
   - Chạy `iw dev wlan0 set power_save off` và lưu vĩnh viễn tại `/etc/NetworkManager/conf.d/wifi-powersave-off.conf` (`wifi.powersave = 2`) để chip Wi-Fi không tự ngủ giữa chừng.

## 2. Sửa lỗi trôi box ảo màu cam & giật camera ở tầm xa ~5m (`9abb700`)

Khắc phục hiện tượng ở cự ly ~5m (khi box người chỉ rộng ~`60–80 px`) nếu rớt detection 1–2 nhịp AI sẽ sinh box ảo màu cam (`coast`) trôi sang bên cạnh làm servo quay đuổi theo rồi giật mạnh quay về:

1. **Chặn box `coast` lái servo trong `GROUP` mode (`pipeline/app.py`):**
   - Chỉ tính `head_targets` và `hub_anchor` từ các track đang có detection thật (`live_group_tracks = [t for t in tracks if not t[5]]`).
   - Khi tạm thời toàn bộ track đều `coast`, giữ nguyên vị trí bằng `servo.hold_position()` và không reset `OneEuroFilter` (`euro_pan` / `euro_tilt`).
2. **Phanh gấp & đóng băng vận tốc Kalman khi `coast` (`tracker/fasttracker_constant_gain.py`):**
   - Trong `FastTrack.predict()` và `SpeakerFastTracker.predict_only()`: giữ nguyên dự đoán bình thường khi `time_since_update == 0` (giữa các nhịp AI), giảm mạnh vận tốc (`*= 0.40`) ở nhịp miss `time_since_update == 1`, và đưa vận tốc về `0` / dừng ngoại suy vị trí từ `time_since_update >= 2`.
3. **Khôi phục ngưỡng `new_track_thresh = 0.40` (`pipeline/app.py`):**
   - Hạ `new_track_thresh` ở `GROUP` mode từ `0.45` về lại `0.40` (`det_thresh + 0.05`) như `main` để bắt lại người ở 5m ổn định.

## 3. Những gì giữ lại & tinh gọn từ `develop/mediapipe-osnet` (`928c9d5..15eee20`)

- **MediaPipe Gesture Wakeup (ẩn khung xương 21 điểm HUD + sửa cache giả):** Giữ cử chỉ 5 ngón (`OPEN_PALM` / `TWO_PALMS`, 3.0s) và 2 ngón (`PEACE_SIGN`, 2.0s Capture `/capture`); bỏ hoàn toàn `HAND_CONNECTIONS`, `hand_landmarks_2d` (chỉ giữ vòng tròn `HOLD`, pill và banner); không cache `_cached_palm` khi gesture là `"NONE"`.
- **Re-ID cô đọng chỉ dùng OSNet x0.25 (`886 KB`):** Thay `HybridReIDEngine` bằng `OSNetReIDEngine` (bỏ YuNet + SFace `37.2 MB` & Torso H-S Histogram).
- **Giữ Auto-CLAHE (`pipeline/detector.py`):** `0.047 ms` khi đủ sáng / `2.530 ms` khi thiếu sáng trên Core `[2, 3]`, `0 ms` lên Core 1.
- **Bỏ Fovea/SAHI & fallback không dùng trên Pi 5:** Bỏ `select_fovea_target`, `DetectorWorkerThread`, `rpicam-vid`, OpenCV/Windows fallback; thu gọn SharedMemory từ `8.3 MB` xuống **`1.8 MB`**.

## 4. Quy mô từng file trên `refactor/core-pipeline` (`5,638` dòng)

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
| Pipeline | `pipeline/stream.py` | `767` |
| Pipeline | `pipeline/system.py` | `94` |
| Tracker | `tracker/constant_gain_kf.py` | `204` |
| Tracker | `tracker/fasttracker_constant_gain.py` | `1057` |
| Tracker | `tracker/stabilizer_pid.py` | `320` |

## 5. Kết quả kiểm chứng trên Raspberry Pi 5 (`model_occ_320x576`, `FPS=56`, `2400 MHz`)

- **Kiểm tra cú pháp & unit test:**
  - `py_compile` (`tracking.py`, `pipeline/*.py`, `tracker/*.py`): `PYCOMPILE_OK`.
  - `OSNetReIDEngine` `(512,)` `norm=1.00000`; anti-coast-drift test (`vx = 8.0 px/frame`, 20 chu kỳ miss): tổng độ trôi `18.85 px`, đóng băng từ `time_since_update >= 2` (`COAST_FREEZE_OK`).
- **Đo stream Wi-Fi 15s thực tế (Trước vs. Sau bản vá `ffaada2`):**
  - **Trước:** `fps = 14.3`, `p95 = 93.0 ms`, `p99 = 94.0 ms`, `max = 109.0 ms`, `Power save: on`.
  - **Sau:** **`fps = 24.1`** (`362` frames, `avg = 27.3 KB`), **`p95 = 63.0 ms`**, **`p99 = 78.0 ms`**, **`max = 94.0 ms`**, `0` lần khựng `> 180 ms`, `metrics.json` `0` lần `> 150 ms`, **`Power save: off`**.
  - **Hiệu năng lõi song song lúc stream:** `pipeline_fps = 55.9`, `ai_fps = 29.0`, `temp = 51.8°C`, dọn sạch `0` tiến trình con & `/dev/shm/psm_*` sau `./tracking.sh stop`.
