# Changelog — `refactor/core-pipeline`

- **Nhánh:** `refactor/core-pipeline`
- **Commit mới nhất trước changelog:** `1a2d9f1` (`feat: merge manual PTZ, mode toggle, strict 5-finger gesture from develop and fix speaker-mode hand latency`)
- **Tách nhánh từ:** `develop/mediapipe-osnet` (`928c9d5`, đồng thời merge tính năng từ `b1f5f40`)
- **Thay đổi trong đợt merge + fix (`796eb62..1a2d9f1`):** `6 files changed, 862 insertions(+), 68 deletions(-)`
- **Tổng thay đổi code so với `develop/mediapipe-osnet` checkpoint (`928c9d5..1a2d9f1`, chưa tính `changelog.md`):** `11 files changed, 1035 insertions(+), 1007 deletions(-)`
- **Tổng thay đổi code so với `main` (`b7cd5a6..1a2d9f1`, chưa tính `changelog.md`):** `14 files changed, 4483 insertions(+), 1464 deletions(-)`
- **Quy mô codebase:** `6,432` dòng (tăng phần UI/PTZ thủ công từ `b1f5f40` nhưng vẫn giữ tinh gọn OSNet-only, ẩn xương tay HUD, bỏ Fovea/Windows fallback)

---

## 1. Merge tính năng mới từ `develop/mediapipe-osnet` (`b1f5f40`) & sửa nhận tay yếu ở `SPEAKER` mode (`1a2d9f1`)

1. **Điều khiển PTZ thủ công & chuyển Mode trực tiếp trên Web UI (`pipeline/servo.py`, `tracker/stabilizer_pid.py`, `pipeline/stream.py`, `pipeline/app.py`, `tracker/fasttracker_constant_gain.py`):**
   - Thêm bảng `Manual Control` trên Web UI với D-pad giữ/bước (`3°` / `6°` / `12°`), nút `CTR`, chuyển `Manual PTZ: OFF/ON`, nút `Mode: GROUP ↔ SPEAKER` (`/toggle_mode`), chuyển nhanh người đang lock `Next Speaker [N]`, và phím tắt `[M]`, `[T]`, `[N]`, `[H]`, `[WASD]` / mũi tên.
   - Bổ sung `ServoThread.handle_manual_command()`, `AxisIBVSPID.step_to_angle()` với `max_speed_deg_s` & `settle_tol_deg`, trạng thái `MANUAL` / `MANUAL-QUIET` trên thanh HUD, và `SpeakerFastTracker.set_speaker_standby()`.
   - Tích hợp `SemanticWorkerThread.request_speaker_lock()` / `_enroll_and_lock_track()` / `_process_manual_lock_request()` **thuần OSNet x0.25** (không mang lại YuNet/SFace hay Torso H-S Histogram).
2. **Bộ lọc 5 ngón `OPEN_PALM` chặt chẽ hơn (`pipeline/semantic.py`):**
   - Bổ sung `_vec_angle_deg()` và các ràng buộc scale (`palm_sz_2d >= 26`), hướng thẳng đứng, góc duỗi từng ngón (`>= 145°/135°`), ngón cái (`>= 138°`) và độ xòe 5 ngón (`>= 48°`) để chặn triệt để nhận nhầm trên áo/mặt/tay đang gõ phím.
3. **Sửa nguyên nhân MediaPipe yếu trong chế độ `SPEAKER` lock (`pipeline/semantic.py`):**
   - Bật `light_idle = not hand_active` cho **cả `SPEAKER` mode** (trước đó `light_idle=False` bắt `detect_hands()` chạy 2 mạng Palm SSD liên tiếp ~`92 ms`/tick).
   - Thêm `defer_periodic=(self._hold_action is not None)` cho `_run_reid_triggers()`: tạm hoãn OSNet audit định kỳ lúc người dùng đang giơ tay đếm giây, tránh nghẽn luồng tay trên Core 1.
   - Nới ngưỡng giữ nhịp `_update_hold_fsm()` từ `0.35s` lên `0.45s` để tránh rớt sang `PAUSED` khi Core 1 có jitter ngắn.

## 2. Tối ưu Web Streaming 24 FPS mượt & chống khựng Wi-Fi (`ffaada2` + cấu hình Pi)

- Điều nhịp phase accumulator `_next_publish_t` + `stream_push_interval = min(0.015, 0.45 / stream_fps)` đưa `/stream.mjpg` từ `14.3 FPS` lên **`23.9–24.1 FPS`**.
- Bật `TCP_NODELAY = 1`, `SO_SNDBUF = 65536` (`64 KB`), `settimeout(5.0)` trong `pipeline/stream.py`.
- Tắt `Wi-Fi Power Save` trên Pi 5 (`iw dev wlan0 set power_save off` + `/etc/NetworkManager/conf.d/wifi-powersave-off.conf`).

## 3. Sửa lỗi trôi box ảo màu cam & giật camera ở tầm xa ~5m (`9abb700`)

- Lọc bỏ track đang `coast` (`trk[5] == True`) khỏi `live_group_tracks` trong `GROUP` mode (`pipeline/app.py`), hạ `new_track_thresh` về `0.40`.
- Phanh vận tốc Kalman `*= 0.40` ở `time_since_update == 1` và đóng băng (`= 0`) từ `time_since_update >= 2` (`tracker/fasttracker_constant_gain.py`).

## 4. Kiến trúc tinh gọn được duy trì từ `refactor/core-pipeline` (`15eee20`)

- **Ẩn hoàn toàn khung xương 21 điểm MediaPipe trên HUD** (`pipeline/stream.py`, `pipeline/semantic.py`) & sửa lỗi cache `"NONE"` giả trong `detect_hands()`.
- **Re-ID thuần OSNet x0.25 (`886 KB`, ~`11.9–18.2 ms`/lần)**: giữ bỏ YuNet + SFace (`37.2 MB`) & Torso H-S Histogram.
- **Auto-CLAHE (`0.047 ms` sáng / `2.530 ms` tối trên Core `[2, 3]`):** giữ nguyên; **bỏ Fovea/SAHI & fallback không dùng trên Pi 5** (`rpicam-vid`, OpenCV/Windows, `DetectorWorkerThread`), SharedMemory gọn `1.8 MB`.

## 5. Quy mô từng file trên `refactor/core-pipeline` (`6,432` dòng)

| Nhóm | File | Số dòng |
| :--- | :--- | :---: |
| Entrypoint | `tracking.py` | `56` |
| Entrypoint | `tracking.sh` | `59` |
| Pipeline | `pipeline/__init__.py` | `50` |
| Pipeline | `pipeline/app.py` | `813` |
| Pipeline | `pipeline/camera.py` | `199` |
| Pipeline | `pipeline/config.py` | `110` |
| Pipeline | `pipeline/detector.py` | `418` |
| Pipeline | `pipeline/semantic.py` | `1536` |
| Pipeline | `pipeline/servo.py` | `489` |
| Pipeline | `pipeline/stream.py` | `1009` |
| Pipeline | `pipeline/system.py` | `94` |
| Tracker | `tracker/constant_gain_kf.py` | `204` |
| Tracker | `tracker/fasttracker_constant_gain.py` | `1068` |
| Tracker | `tracker/stabilizer_pid.py` | `327` |

## 6. Kết quả kiểm chứng trên Raspberry Pi 5 (`1a2d9f1`, `model_occ_320x576`, `FPS=56`, `2400 MHz`)

- **Kiểm tra cú pháp & ký hiệu:** `py_compile` đạt (`PYCOMPILE_OK`); `NO_STALE_SYMBOLS`.
- **Unit test (`UNIT_MERGE_OK`):** OSNet `(512,)` `norm=1.0`, anti-coast-drift `18.85 px`, `set_speaker_standby()`, `step_to_angle()`, `MediaPipeHandRecognizer(..., light_idle=True)` đều đạt.
- **Đo live 15s qua Wi-Fi + test API:**
  - `/manual_ptz?cmd=status` (`ok=True, servo_enabled=True, TRACK`) & `/toggle_mode?mode=speaker` / `mode=group` hoạt động mượt: lazy-load OSNet x0.25 (`90.3 ms`), enroll ID 1 (`18.2 ms` → `reid_state=LOCKED`).
  - MJPEG Wi-Fi: **`23.9 FPS`** (`289` frames/12s, `p95 = 78.0 ms`, `max = 125.0 ms`, `0` gaps `> 180 ms`).
  - Hiệu năng lõi song song: **`pipeline_fps = 55.9`**, **`ai_fps = 28.4`**, `temp = 54.5°C`; dọn sạch `0` tiến trình con & `/dev/shm/psm_*` sau `./tracking.sh stop`.
