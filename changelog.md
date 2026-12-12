# Changelog — `refactor/pipeline-optimizations`

- **Nhánh hiện tại:** `refactor/pipeline-optimizations`
- **Commit code mới nhất:** `e39ed99` (`perf: add AdaScale dual-res, Reducto motion gate, dynamic num_hands, OC-SORT ORU/OCM, Smith FF, and libjpeg-turbo NEON`)
- **Phả hệ nhánh:** `main` (`b7cd5a6`) → `develop/mediapipe-osnet` (`928c9d5` checkpoint / `b1f5f40`) → `refactor/core-pipeline` (`77bae54`) → **`refactor/pipeline-optimizations` (`e39ed99`)**
- **Phạm vi thay đổi đợt tối ưu mới nhất (`77bae54..e39ed99`):** `8 files changed, 545 insertions(+), 100 deletions(-)` *(không áp dụng lượng tử hóa INT8 theo yêu cầu)*
- **Quy mô codebase:** `6,877` dòng (14 file nguồn)

---

## 1. Năm nhóm tối ưu hiệu năng mới trên `refactor/pipeline-optimizations` (`e39ed99`)

1. **AdaScale Dual-Resolution Detector cho Cores 2–3 (`pipeline/config.py`, `pipeline/detector.py`, `pipeline/app.py`):**
   - Nạp sẵn cả 2 mạng NCNN FP16 (`model_occ_320x576` `26.63 ms` + `model_occ_256x416` `15.15 ms`, tổng `~4.4 MB`, chuyển đổi **`0 ms`**) ngay trong tiến trình `DetectorWorkerProcess`.
   - Bộ điều khiển hysteresis tự chuyển `576×320 → 416×256` khi có người ở cự ly gần/trung (`min_h_ratio >= 0.34` ổn định `>= 15` chu kỳ, không CLAHE, `<= 3` người), giúp `ai_fps` tăng **+72%** lên **`48.4–49.5 FPS`**; tự quay về `576×320` tức thì (`~30 FPS`) khi phòng trống (`empty_det_streak >= 2`), người ra xa (`min_h_ratio <= 0.25`), bật Auto-CLAHE hoặc đông người (`>= 4`).
   - Hỗ trợ `--no-adaptive-scale` (khóa cứng `576×320`) và `--fast-model`; hiển thị độ phân giải thực tế trên `ai_res` và log (`scale=416x256` / `576x320`).
2. **Reducto Motion Gate (`4×4` khử nhiễu ISO) + Low-Light Auto-CLAHE + Dynamic `num_hands` + Smart Single-Pass HandPose cho Core 1 (`pipeline/semantic.py`):**
   - **Motion Gate bất biến ego-motion & chống nhiễu tối:** trích patch `48×48` vùng thân trên bám theo bbox track, gom lưới **`4×4` ô** (triệt nhiễu hạt ISO ~`12×` trong phòng tối nhưng vẫn bắt nhạy cử động cục bộ của bàn tay) và co giãn ngưỡng theo độ sáng (`luma_scale ∈ [0.45, 1.0]`); khi đứng yên (heartbeat `1.4s`) bỏ qua Palm SSD (`45.3 ms` → **`0.76 ms/tick`**).
   - **Auto-CLAHE đơn lượt trên crop nhỏ cho phòng tối / ngược sáng:** áp CLAHE kênh sáng `Y` (`clipLimit=2.0`, `tileGridSize=(4, 4)`, kích hoạt khi `luma < 85` hoặc ngược sáng, bỏ qua khi đủ sáng) trực tiếp lên ảnh **`192×108`** trong `detect_palms()` (`0.38 ms`) và crop **`224×224`** trong `_run_handpose_affine()` (`0.82 ms`, phủ cả `_cached_palm` giữ đếm 3s), đồng thời gỡ CLAHE lặp trên ROI lớn.
   - **Dynamic `num_hands`:** giới hạn `max_hands = 1` & `palms[:1]` ở `GROUP` mode hoặc khi đơn người (dừng ngay khi có cử chỉ hợp lệ đầu tiên); giữ `max_hands = 2` ở `SPEAKER` mode đông người cho cử chỉ `TWO_PALMS`.
   - **Smart 2nd-Pass HandPose & Zero-Copy 2× Stride:** chỉ chạy lượt HandPose rộng `scale=3.6` khi độ tin cậy ở vùng giáp ranh `[0.28, 0.60)` (bỏ lượt thừa `27.4 ms` trên false positive nền); dùng view `image_bgr[::2, ::2]` khi resize `720p → 192×192`; ưu tiên `XnnpackExecutionProvider` nếu bản ORT hỗ trợ.
3. **OC-SORT (`ORU` + `OCM`) cho Core 1 (`tracker/fasttracker_constant_gain.py`):**
   - **ORU (Observation-Centric Re-Update):** khi track tái khớp sau `gap >= 2` bước mất dấu/che khuất, nội suy quỹ đạo ảo (`steps <= 8`) giữa `last_obs` và quan sát mới để khôi phục vận tốc Kalman sạch mà vẫn giữ nguyên phanh chống trôi `coast` (`<= 20 px`).
   - **OCM (Observation-Centric Momentum):** cộng phạt lệch hướng vận tốc quan sát (`ocm_weight = 0.12`) ở vòng khớp Stage-1 (giữ chặt ngưỡng IoU `0.40`) để chặn tráo ID khi 2 người cắt chéo nhau; `shift_ego()` đồng bộ dịch cả `last_obs` và `obs_history`.
4. **Smith Predictor Delay Extrapolation + Pseudo-Feedforward cho Servo (`tracker/stabilizer_pid.py`, `pipeline/servo.py`, `pipeline/app.py`):**
   - Ngoại suy bù trễ có kẹp trần (`tau <= 65 ms`, `±24 px` ngang / `±14 px` dọc, deadband tốc độ `>= 25 px/s`) trên track chính đang live; giữ nguyên điểm `hub_anchor` gốc khi vẽ HUD.
   - Bổ sung feedforward vận tốc góc có kẹp trần (`kff = 0.25` Pan, `0.15` Tilt, giới hạn `±18°/s`) trong `AxisIBVSPID.step_ibvs()` **chỉ áp dụng khi trục đang `active`** (không đánh thức servo ở `REST-QUIET` / `MANUAL`).
5. **Nén MJPEG Zero-Alloc bằng `libjpeg-turbo` NEON SIMD cho Core 0 (`pipeline/stream.py`):**
   - Bọc trực tiếp `/usr/lib/aarch64-linux-gnu/libturbojpeg.so.0` qua `ctypes` (`TJFLAG_FASTDCT | TJFLAG_NOREALLOC`, `TJSAMP_420`) với buffer cấp phát trước cố định (0 lần malloc/frame), fallback tự động sang `cv2.imencode`.

---

## 2. Các nền tảng kiến trúc & sửa lỗi đã tích lũy từ `refactor/core-pipeline` (`15eee20..77bae54`)

1. **Tách tiến trình AI GIL-free (`DetectorWorkerProcess`, `SharedMemory` `1.8 MB`) & Đo FPS trung thực (`pipeline/detector.py`, `pipeline/app.py`):**
   - Chạy NCNN trên tiến trình con độc lập (Cores 2–3), xóa nghẽn GIL giúp `pipeline_fps` đạt **`56.0 FPS`** liên tục (`k=1`).
   - Giữ 2 chỉ số trượt cửa sổ `2.0s` minh bạch trên HUD/Web/log: `pipeline_fps` (Core 1) và `ai_fps` (Cores 2–3); bỏ các chỉ số latency dư thừa.
2. **Tinh gọn Semantic Layer — Giữ MediaPipe + OSNet x0.25, Bỏ YuNet/SFace/Fovea (`pipeline/semantic.py`, `models_semantic/`):**
   - **Ẩn hoàn toàn khung xương 21 điểm MediaPipe trên HUD** (`HAND_CONNECTIONS`, `hand_landmarks_2d`) & sửa lỗi cache `"NONE"` giả.
   - **Bỏ hoàn toàn YuNet (`228 KB`), SFace (`37 MB`) & Torso H-S Histogram** (cả code lẫn xóa 2 file `.onnx` trên Pi, giải phóng `~37.2 MB`, `models_semantic/` chỉ còn 3 file ONNX tổng **`8.6 MB`**: `palm_detection`, `handpose_estimation`, `osnet_x0_25_msmt17`).
   - **Sửa độ trễ tay ở `SPEAKER` mode:** bật `light_idle = not hand_active` cho cả `SPEAKER`, hoãn Re-ID audit định kỳ khi đang giữ tay (`defer_periodic`), nới ngưỡng giữ nhịp `_update_hold_fsm()` lên `0.45s`.
   - Bỏ Fovea/SAHI & fallback không dùng trên Pi 5 (`rpicam-vid`, OpenCV/Windows, `DetectorWorkerThread`); giữ Auto-CLAHE (`0.047 ms` sáng / `2.530 ms` tối).
3. **Chống trôi box ảo màu cam & giật camera ở tầm xa ~5m (`9abb700`):**
   - Lọc bỏ track `coast` (`trk[5] == True`) khỏi `live_group_tracks` ở `GROUP` mode, `new_track_thresh = 0.40`, phanh vận tốc Kalman `*= 0.40` ở `time_since_update == 1` và đóng băng (`= 0`) từ `>= 2` → độ trôi tối đa **`18.84 px`**.
4. **Web Streaming 24 FPS mượt không khựng Wi-Fi (`ffaada2` + cấu hình OS Pi 5):**
   - Điều nhịp phase accumulator `_next_publish_t`, bật `TCP_NODELAY = 1`, `SO_SNDBUF = 65536` (`64 KB`), `settimeout(5.0)` và tắt **Wi-Fi Power Save** trên Pi 5 (`iw dev wlan0 set power_save off` + `/etc/NetworkManager/conf.d/wifi-powersave-off.conf`).
5. **Merge tính năng Web UI Manual PTZ & Mode Toggle (`1a2d9f1` từ `develop/mediapipe-osnet` `b1f5f40`):**
   - Thêm bảng `Manual Control` (D-pad bước `3°/6°/12°` & giữ jog, `CTR`, `[M]/[WASD]`/mũi tên), nút đổi Mode `GROUP ↔ SPEAKER` (`/toggle_mode`, `[T]`), chuyển diễn giả `Next Speaker [N]`, `SPEAKER_STANDBY`, chụp ảnh `/capture` & `PEACE_SIGN`, và bộ lọc 5 ngón `OPEN_PALM` chặt chẽ.

---

## 3. Kết quả kiểm chứng trên Raspberry Pi 5 (`FPS=56`, `model_occ_320x576`)

| Chỉ số | Baseline (`refactor/core-pipeline` `77bae54`) | Run A — Mặc định (AdaScale ON) | Run B — Cố định `576×320` (`--no-adaptive-scale`) |
| :--- | :---: | :---: | :---: |
| **`pipeline_fps`** (Core 1) | `55.9 FPS` | **`55.9–56.1 FPS`** | **`56.0–56.1 FPS`** |
| **`ai_fps`** (Cores 2–3) | `28.4 FPS` | **`48.4–49.5 FPS`** (`416×256`) / **`30.3–30.6 FPS`** (`576×320`) | **`29.4–30.0 FPS`** (`576×320`) |
| **Wi-Fi `/stream.mjpg`** | `23.9 FPS` (`p95=78.0ms`, `max=125.0ms`) | **`24.0 FPS`** (`p95=63.0ms`, **`max=79.0ms`**, `0` gaps `>180ms`) | — |
| **JPEG Encode 720p** | `4.77 ms` (OpenCV) | **`4.31 ms`** (`libjpeg-turbo NEON`, zero-alloc) | **`4.31 ms`** |
| **Nhiệt độ CPU** | `54.5°C` | `50.1–59.5°C` | `58.4–59.5°C` |

- **Unit tests (`PYCOMPILE_OK`, `UNIT_OPT_ALL_OK`):** Anti-coast-drift `18.84 px <= 20.0 px`; OC-SORT ORU phục hồi `vx = 11.49 px/step` sau `gap = 4`, OCM giữ đúng 2 ID khi cắt chéo; Smith FF giữ `deadband_quiet=True` và tăng vận tốc bám chủ động (`17.53 > 12.63 deg/s`); Reducto bỏ qua `5/5` khung đứng yên (**`0.76 ms/tick`**) và kích hoạt ngay khi có chuyển động ROI; `OSNet x0.25` trả vector `(512,)` chuẩn hóa L2; dọn sạch `CLEAN_NO_PROCS`, `CLEAN_NO_SHM` sau khi dừng.

---

## 4. Quy mô từng file trên `refactor/pipeline-optimizations` (`6,877` dòng)

| Nhóm | File | Số dòng |
| :--- | :--- | :---: |
| Entrypoint | `tracking.py` | `56` |
| Entrypoint | `tracking.sh` | `59` |
| Pipeline | `pipeline/__init__.py` | `50` |
| Pipeline | `pipeline/app.py` | `904` |
| Pipeline | `pipeline/camera.py` | `199` |
| Pipeline | `pipeline/config.py` | `112` |
| Pipeline | `pipeline/detector.py` | `464` |
| Pipeline | `pipeline/semantic.py` | `1634` |
| Pipeline | `pipeline/servo.py` | `508` |
| Pipeline | `pipeline/stream.py` | `1129` |
| Pipeline | `pipeline/system.py` | `94` |
| Tracker | `tracker/constant_gain_kf.py` | `204` |
| Tracker | `tracker/fasttracker_constant_gain.py` | `1131` |
| Tracker | `tracker/stabilizer_pid.py` | `333` |
