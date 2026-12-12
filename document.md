# Tài liệu Kỹ thuật: Hệ thống Tracking Camera AI Tự Động trên Raspberry Pi 5

Tài liệu này tổng hợp toàn bộ kiến trúc và các tối ưu về **phần cứng, đa nhân GIL-free, mô hình AI (AdaScale), tầng ngữ nghĩa cử chỉ + Re-ID (MediaPipe + OSNet x0.25), thuật toán tracking (FastTracker-CG + OC-SORT), điều khiển servo Pan-Tilt (IBVS PID + Smith Feedforward), streaming Wi-Fi 24 FPS (`libjpeg-turbo` NEON) và tối ưu hệ thống** đã được triển khai và kiểm chứng trực tiếp trên **Raspberry Pi 5 + Pi Camera Module 3 Wide + Waveshare PCA9685 Pan-Tilt HAT** (nhánh `refactor/pipeline-optimizations`, commit `e39ed99`).

---

## 1. Tóm tắt cải thiện (Trước vs. Sau)

| Hạng mục | Bản cũ ban đầu | Bản hiện tại (`refactor/pipeline-optimizations`) |
| :--- | :--- | :--- |
| **Tốc độ Pipeline (`pipeline_fps`)** | `18.9 FPS` (tuần tự 1 luồng) | **`55.9–56.1 FPS`** mặc định (tiến trình AI GIL-free + SharedMemory `1.8 MB`) |
| **Tốc độ AI (`ai_fps`, Cores 2–3)** | `~14 FPS` (`~69.9 ms`/frame) | **`48.4–49.5 FPS`** (AdaScale `416×256` cự ly gần/trung) / **`29.4–30.6 FPS`** (`576×320` tầm xa/trống/CLAHE) |
| **Đo lường FPS trên HUD/Web** | Gộp chung 1 số, lẫn nhiều chỉ số latency | Tách minh bạch **2 chỉ số trượt 2.0s**: **`pipeline_fps`** (Core 1) & **`ai_fps`** (Cores 2–3) |
| **Nhận nhầm đồ vật & Box ảo 5m** | Bắt nhầm ghế/rèm; trôi box ảo cam khi mất dấu ở ~5m | **`0` nhận nhầm** (`P=0.8890`, `new_track_thresh=0.40`) + phanh/đóng băng `coast` (**độ trôi `<= 18.84 px`**) |
| **Che khuất & Cắt chéo người** | Hay nhảy ID khi khuất bàn hoặc 2 người đi ngang nhau | **FastTracker-CG (Stage-2.5 Partial-Occlusion)** + **OC-SORT (ORU + OCM)** + **OSNet x0.25 Re-ID** |
| **Cử chỉ tay & Khóa diễn giả** | Không có / bản thử nghiệm cũ nặng YuNet+SFace (`37.2 MB`) | **MediaPipe Gesture** (ẩn xương HUD, **Reducto Motion Gate `0.76 ms/tick`**, dynamic `num_hands`) + **OSNet x0.25** (`886 KB`, bỏ YuNet/SFace) |
| **Góc nhìn camera (FOV)** | Cố định `120°` (méo rìa, lệch miền COCO) | Mặc định **`78.9°×49.7°` (`80°` Natural)** + đổi nóng **`80° ↔ 120°`** trực tiếp trên Web |
| **Điều khiển Pan-Tilt (PID)** | Dễ giật/dao động; trễ pha khi đi nhanh | **SIMC IBVS PID 50 Hz** + **Smith Delay Extrapolation & Pseudo-Feedforward** + **Manual PTZ** trên Web |
| **Tiếng kêu rè Servo Tilt & Tắt êm** | Kêu rè 50 Hz khi đứng ngang; tắt ngang bị lệch cam | **Im lặng 100% (`REST-QUIET`, `0 mA`)** + tự lướt mượt về idle **`(90.0°, 93.0°)`** khi `stop` |
| **Web Stream Wi-Fi & Nén JPEG** | Khựng nhẹ mỗi 5–10s (`14.3 FPS`, `cv2.imencode`) | **`24.0 FPS`** (`p95 = 63.0 ms`, `max = 79.0 ms`, `0` gaps `> 180 ms`), **`libjpeg-turbo` NEON zero-alloc** (`4.31 ms`) + tắt Wi-Fi Power Save |
| **Nhiệt độ & Điện năng** | `67–69°C` (ép xung 2.7 GHz) | **`50–59.5°C`** (tải 56 FPS), DVFS `1.5–2.4 GHz` giảm **>50% điện lúc nghỉ** |
| **Cấu trúc mã nguồn & Model** | 1 file đơn >1.700 dòng + 6 model ONNX (`46 MB`) | Tách module `pipeline/` + `tracker/` (`6,877` dòng), tinh gọn chỉ còn **3 file ONNX (`8.6 MB`)** |

---

## 2. Kiến trúc Đa nhân 4-Core GIL-Free & Cấu trúc Mã nguồn

Thay vì để camera, YOLO, tracker, MediaPipe và servo tranh chấp Python GIL trên cùng một tiến trình, hệ thống tách tải bất đối xứng lên đúng **4 nhân ARM Cortex-A76** bằng `os.sched_setaffinity` và **tiến trình con `DetectorWorkerProcess` độc lập qua Triple-Buffered `SharedMemory` (`1.8 MB`)**:

```mermaid
flowchart LR
    C0["Core 0: Camera & Web\nPicamera2 PiSP DMA (1280x720 + 568x320)\nAuto-Zoom 720p + libjpeg-turbo NEON\nMJPEG 24 FPS + Manual PTZ UI (:8080)"]
    C1["Core 1: Tracker, Semantic & Servo\nFastTracker-CG + OC-SORT (56 FPS)\nMediaPipe Reducto + OSNet x0.25 (1T)\nIBVS PID + Smith FF (50 Hz)"]
    C23["Cores 2-3: AI Process (GIL-free)\nDetectorWorkerProcess (2T OpenMP)\nNCNN FP16 AdaScale 576x320 <-> 416x256\nAuto-CLAHE (0.05 ms sang / 2.5 ms toi)"]

    C0 -->|"LatestSlot (0-copy RGB)"| C1
    C1 -->|"Triple-Buf SharedMemory (1.8 MB)"| C23
    C23 -->|"Ket qua bat dong bo (k=1)"| C1
    C1 -->|"Khung hinh + HUD + Metrics"| C0
```

### Cấu trúc thư mục `/home/pi/speaker_tracking/` (`6,877` dòng)
- **`tracking.py`** (`56` dòng): Entrypoint CLI mỏng gọi `pipeline.main()`.
- **`tracking.sh`** (`59` dòng): Script khởi chạy nền/foreground (`./tracking.sh`, `fg`, `stop`, `status`), hỗ trợ `MODEL=... FPS=...`.
- **`pipeline/`**:
  - `system.py` (`94`): Gắn nhân CPU (`pin_current_thread`), đọc nhiệt độ có cache 1 Hz, đọc `metadata.yaml`, hộp thư 1 ngăn `LatestSlot` (không hàng đợi, không tích tụ độ trễ).
  - `config.py` (`112`): Tham số CLI, tự chọn `model_occ_320x576` và cấu hình AdaScale (`--no-adaptive-scale`, `--fast-model`).
  - `camera.py` (`199`): Luồng `Picamera2` PiSP DMA hai luồng (`main 1280×720` + `lores 568×320`), đổi nóng góc nhìn `80° ↔ 120°`.
  - `detector.py` (`464`): `YoloNcnnFast` (NCNN ARMv8.2 FP16 SIMD + Auto-CLAHE) và tiến trình con GIL-free `DetectorWorkerProcess` nạp sẵn cặp mạng **AdaScale** (`576×320 ↔ 416×256`).
  - `semantic.py` (`1634`): `MediaPipeHandRecognizer` (Palm + HandPose ONNX, ẩn xương HUD, **Reducto Motion Gate**, dynamic `num_hands`, smart single-pass HandPose) và `OSNetReIDEngine` (lazy-load `osnet_x0_25_msmt17.onnx` khi lock diễn giả).
  - `servo.py` (`508`): Driver I2C `Pca9685` + `ServoThread` 50 Hz, hỗ trợ **Smith Feedforward**, **Auto-Relax (`4096 Full-OFF`)**, **Manual PTZ** (step/jog/center) và tự lướt về idle `(90.0°, 93.0°)` khi dừng.
  - `stream.py` (`1129`): HTTP Server (`TCP_NODELAY`, `SO_SNDBUF=64KB`), bộ nén zero-alloc **`_TurboJpegEncoder`** (`libturbojpeg.so.0` NEON), điều nhịp phase `_next_publish_t` `24 FPS`, Auto-Zoom 720p, bảng Manual PTZ & chuyển Mode.
  - `app.py` (`904`): Vòng điều phối chính 56 FPS trên Core 1, điều khiển hysteresis AdaScale, Smith delay extrapolation, crossover latch cho Re-ID và đồng bộ 2 chỉ số trượt `pipeline_fps` / `ai_fps`.
- **`tracker/`**:
  - `constant_gain_kf.py` (`204`): Bộ lọc Kalman hằng hệ số (bỏ nghịch đảo ma trận `8×8`, truncation-safe khi bị che nửa dưới).
  - `fasttracker_constant_gain.py` (`1131`): `SpeakerFastTracker` + phanh chống trôi `coast` + **OC-SORT (`ORU` + `OCM`)** + Partial-Occlusion Stage-2.5 + Multi-Person Hub (`75% Chebyshev + 25% Centroid`).
  - `stabilizer_pid.py` (`333`): `PinholeCameraModel`, `OneEuroFilter`, `ServoPoseHistory`, `AxisIBVSPID` (hỗ trợ `kff` feedforward và `step_to_angle`).
- **`models_semantic/` (`8.6 MB` — 3 file ONNX)**:
  - `palm_detection_mediapipe_2023feb.onnx` (`3.8 MB`)
  - `handpose_estimation_mediapipe_2023feb.onnx` (`4.0 MB`)
  - `osnet_x0_25_msmt17.onnx` (`886 KB`)

---

## 3. Camera PiSP Dual-Stream, AdaScale Dual-Resolution & Auto-CLAHE

### 3.1. Giải quyết lệch miền góc rộng (`80°` Natural vs `120°` Wide)
- Chế độ mặc định **`--fov-mode natural`** dùng crop phần cứng **`1536×864`** ngay trên cảm biến IMX708 cho góc nhìn **`78.9° ngang × 49.7° dọc`** (`~88°` chéo):
  - Khớp phân bố ống kính của tập huấn luyện, hết méo rìa, đẩy độ tự tin thực tế từ `0.55 → 0.84`.
  - Tăng **`2.31×`** diện tích pixel quang học ở tầm xa; kết hợp khớp Pan (`25°–155°`) vẫn bao quát **`208.9°`** toàn phòng.
  - PiSP (Backend phần cứng trên BCM2712) xuất song song **`main 1280×720`** và **`lores 568×320`** trực tiếp vào RAM (0% CPU resize), bật `Sharpness=1.5`, `NoiseReductionMode=Minimal`.
  - Hỗ trợ chuyển nóng **`FOV: 80 ↔ 120`** trên Web UI (ở `56 FPS` tương thích cả hai chế độ).

### 3.2. AdaScale Dual-Resolution (`576×320 ↔ 416×256`) trên Cores 2–3
*(Cảm hứng từ Chin et al., SysML/MLSys 2019 — "AdaScale: Towards Real-time Video Object Detection Using Adaptive Scaling")*
- **Vấn đề:** Chạy cố định `model_occ_320x576` (`576×320`, `184,320 px`, `3,600` ô lưới) ở mọi cự ly giới hạn `ai_fps` quanh `~28–30 FPS`, dù khi diễn giả đứng ở cự ly gần/trung (`1.5–3.5 m`) độ phân giải thấp hơn đã đủ sắc nét.
- **Giải pháp đã triển khai:**
  - `DetectorWorkerProcess` nạp sẵn đồng thời **`model_occ_320x576`** (`26.63 ms` thuần) và **`model_occ_256x416`** (`15.15 ms` thuần, giảm `42.2%` số pixel & ô lưới xuống `2,080`), tổng chỉ `~4.4 MB` trọng số → **chuyển đổi `0 ms`, không khựng hình**.
  - **Bộ điều khiển Hysteresis (`pipeline/app.py`):**
    - Chuyển sang **`416×256`** (`ai_fps ≈ 48.4–49.5 FPS`, tăng **+72%**) khi có người (`1..3` người), người nhỏ nhất cao **`>= 34%`** khung hình liên tục `>= 15` nhịp detect và cảnh đủ sáng (`CLAHE = False`).
    - Quay ngay về **`576×320`** (`ai_fps ≈ 29.4–30.6 FPS`) khi mất người (`>= 2` nhịp trống), có người lùi ra xa (**`<= 25%`** chiều cao khung, `~4–6 m`), cảnh tối/ngược sáng (`CLAHE = True`) hoặc đông người (`>= 4`).
- **Auto-CLAHE (`pipeline/detector.py`):** Giữ nguyên cơ chế tăng cường tương phản kênh Y (YCrCb) khi tối/ngược sáng (`lux < 8`, `mean_luma < 72` hoặc tương phản gắt) — tốn chỉ `0.047 ms` lúc sáng và `2.530 ms` lúc tối trên Cores 2–3.
- **Tinh gọn — loại bỏ Fovea/SAHI & Windows fallback:** Bỏ hẳn Fovea/SAHI (từng gây phức tạp, chiếm `8.3 MB` SharedMemory và dễ nghẽn băng thông khi quay), thu gọn SharedMemory còn **`1.8 MB`**.

---

## 4. Tầng Ngữ nghĩa trên Core 1: MediaPipe Gesture & OSNet x0.25 Re-ID (`pipeline/semantic.py`)

### 4.1. Cử chỉ tay MediaPipe & Tối ưu Core 1 (Reducto + Dynamic `num_hands`)
- **3 cử chỉ hỗ trợ:**
  - **`OPEN_PALM` (5 ngón xòe thẳng đứng, giữ `3.0s`):** khóa mục tiêu (`GROUP → SPEAKER` + enroll OSNet) hoặc mở khóa về `GROUP`. Bộ lọc góc 5 ngón chặt (`palm_sz_2d >= 26`, góc duỗi `>= 145°/135°`, ngón cái `>= 138°`, độ xòe `>= 48°`) chặn triệt để nhận nhầm trên áo/mặt/tay gõ phím.
  - **`TWO_PALMS` (giơ 2 tay trong `SPEAKER` mode đông người):** mở khóa nhanh về `GROUP`.
  - **`PEACE_SIGN` (2 ngón V, giữ `2.0s`):** chụp ảnh bất đồng bộ lưu `_hud.jpg` + `_raw.jpg` + `.json` vào `captures/`.
- **Ẩn khung xương 21 điểm trên HUD:** Loại bỏ hoàn toàn vẽ xương tay ngẫu nhiên trên màn hình stream và sửa lỗi cache `"NONE"` giả trong `detect_hands()`.
- **4 tối ưu tốc độ trên Core 1 (không làm tụt `pipeline_fps` và sửa nhận tay yếu ở `SPEAKER` mode):**
  1. **Reducto Motion Gate (`4×4` khử nhiễu ISO, bất biến ego-motion)** *(Li et al., SIGCOMM 2020)*: Cắt patch `48×48` kênh xanh lá vùng thân trên **bám theo bbox đang track** (tự khử xoay camera), gom lưới **`4×4` ô** để triệt nhiễu hạt ISO ~`12×` trong phòng tối nhưng vẫn bắt nhạy cử động cục bộ của bàn tay, kèm ngưỡng co giãn theo độ sáng (`luma_scale ∈ [0.45, 1.0]`). Khi đứng yên trong chu kỳ heartbeat `1.4s`, bỏ qua Palm SSD (`45.3 ms` → **`0.76 ms/tick`**); đánh thức tức thì khi giơ tay kể cả trong phòng tối.
  2. **Low-Light Auto-CLAHE đơn lượt trên crop nhỏ (`_maybe_clahe_small`)**: Áp CLAHE nhẹ kênh sáng `Y` (YCrCb, `clipLimit=2.0`, `tileGridSize=(4, 4)`, bỏ qua pixel viền đen `warpAffine`, chỉ bật khi `mean_luma < 85` hoặc ngược sáng) trực tiếp lên ảnh **`192×108`** trong `detect_palms()` (`0.38 ms`) và crop **`224×224`** trong `_run_handpose_affine()` (`0.82 ms`, phủ luôn cả pha giữ đếm 3s `_cached_palm`). Phòng sáng chạy `0.00 ms`, không làm tụt `pipeline_fps` hay `ai_fps`.
  3. **Dynamic `num_hands` & Smart Single-Pass HandPose** *(Zhang et al., CVPRW 2020)*: Giới hạn `max_hands = 1` và `palms[:1]` ở `GROUP` mode / đơn người (chỉ mở `2` ở `SPEAKER` mode đông người cho `TWO_PALMS`). Trong `estimate_hand()`, chỉ chạy lượt HandPose rộng `scale=3.6` ở vùng giáp ranh `[0.28, 0.60)`, bỏ lượt thừa `27.4 ms` trên false positive nền.
  4. **Zero-Copy 2× Stride & Cân bằng `SPEAKER` mode:** Dùng view `image_bgr[::2, ::2]` khi resize `1280×720 → 192×192` cho Palm SSD; bật `light_idle = not hand_active` cho cả `SPEAKER`, hoãn OSNet audit định kỳ khi đang giữ tay (`defer_periodic`), và nới `gap` giữ nhịp lên `0.45s`.

### 4.2. Re-ID thuần OSNet x0.25 (Đã gỡ bỏ hoàn toàn YuNet & SFace)
- **Chỉ dùng `osnet_x0_25_msmt17.onnx` (`886 KB`, vector đặc trưng toàn thân `512-D` chuẩn hóa L2):**
  - Lazy-load chỉ khi vào `SPEAKER` lock (~`90.3 ms` một lần duy nhất), mỗi lần trích đặc trưng chỉ tốn **`~11.9–18.2 ms`**.
  - Phối hợp với `_step_reid_crossover_latch` trong `app.py` để tự kiểm tra sau mỗi pha 2 người áp sát/tách ra (`AUDIT`), từ chối kẻ mạo danh (`IMPOSTOR -> SEARCHING-REID`) và khóa lại đúng diễn giả khi xuất hiện lại.
- **Lý do đã xóa hoàn toàn YuNet (`228 KB`), SFace (`37 MB`) và Torso H-S Histogram (cả code lẫn file `.onnx` trên Pi):**
  - Ở cự ly `4–8 m` hoặc khi diễn giả quay lưng viết bảng/nhìn slide, khuôn mặt quá nhỏ nên YuNet không phát hiện được → hệ thống vẫn phải rơi về OSNet.
  - `SFace` nặng **`37 MB`** (gấp ~`42×` `OSNet x0.25`), làm nghẽn luồng `semantic-worker` trên Core 1. Gỡ bỏ giúp giải phóng **`37.2 MB`**, `models_semantic/` chỉ còn **3 file ONNX (`8.6 MB`)** và giữ kiến trúc cô đọng.

---

## 5. Tracking, Chống Trôi Tầm Xa, OC-SORT & Khung Hình Nhóm (`tracker/fasttracker_constant_gain.py`)

1. **Kinematic Camera Motion Compensation (`ServoPoseHistory`):** Ghi lịch sử góc quay servo với trễ cơ khí `tau_servo = 0.09s`, dịch ngược toàn bộ trạng thái Kalman (`compensate_ego_motion`) và độ lệch giữa thời điểm chụp với thời điểm AI xong (`lag_dx, lag_dy`) tốn `< 0.01 ms`.
2. **Cổng lọc 2 lớp & Partial-Occlusion Stage-2.5 (`_associate_partial_occlusion`):**
   - Khởi tạo ID chặt (`det_thresh=0.35`, `new_track_thresh=0.40`, `min_hits=3` ở `GROUP`), duy trì xuống `0.18`.
   - Khớp đối xứng vùng đầu-vai (`contain >= 0.65` hoặc `upper_iou >= 0.36`) kết hợp **Truncation-Safe `ConstantGainKalmanFilter`** (triệt tiêu `vw = vh = 0`, giảm `vy` 50% khi chiều cao đổi đột ngột `> 22%` nhưng đỉnh đầu đứng yên) để giữ nguyên ID khi diễn giả đi sau bàn/bục.
3. **Chống trôi box ảo màu cam ở tầm xa ~5m:**
   - Lọc bỏ các track đang `coast` (`trk[5] == True`) khỏi danh sách tính tâm `live_group_tracks` ở `GROUP` mode.
   - Phanh vận tốc Kalman `*= 0.40` ở `time_since_update == 1` và **đóng băng hoàn toàn (`= 0`)** từ `time_since_update >= 2` (kết hợp `predict()` khóa vận tốc từ `>= 1`) → giữ độ trôi tối đa **`18.84 px`** (`<= 20 px`), hết hiện tượng box ảo màu cam kéo giật camera.
4. **OC-SORT (`ORU` + `OCM`, `< 0.05 ms`)** *(Cao et al., CVPR 2023)*:
   - **OCM (Observation-Centric Momentum):** Lưu 4 quan sát thật gần nhất (`obs_history`, có dịch ego-motion đồng bộ trong `shift_ego()`). Ở vòng ghép Stage-1 (`iou_threshold = 0.40`), trừ thêm phạt lệch hướng di chuyển `ocm_weight = 0.12` để phá thế hòa IoU và **chặn tráo ID ngay tại frame 2 người đi ngược chiều cắt chéo nhau** trước khi cần OSNet can thiệp.
   - **ORU (Observation-Centric Re-Update):** Khi track tái khớp sau `gap >= 2` nhịp `coast`/che khuất, nội suy quỹ đạo ảo (`steps <= 8`) giữa `last_obs` và quan sát mới `z_new` trước khi gọi `kf.update(z_new)` → **khôi phục ngay vận tốc thật** mà không ảnh hưởng cơ chế đóng băng `coast = 0`.
5. **Khung hình Nhóm (`--framing-mode group`):** `merge_same_person_boxes` → `adaptive_head_anchor` (neo chấm vàng vùng mắt/đầu `0.15–0.19 × h`) → `compute_group_hub_target` (**75% Chebyshev Span Midpoint + 25% Weighted Centroid** với trọng số `group_weight` tăng/giảm mượt).

---

## 6. Điều khiển Servo Pan-Tilt: IBVS PID, Smith Feedforward, Manual PTZ & Auto-Relax

1. **Chuỗi vòng kín 50 Hz (`tracker/stabilizer_pid.py`, `pipeline/servo.py`):**
   - `PinholeCameraModel` (`atan2`) → **`1€ Filter`** (Casiez et al., CHI 2012) → **SIMC Delay-Safe IBVS PID** ($K_p \cdot L < 1/e$) + **Dual-Zone Comfort Hysteresis** (`4.8° / 1.3°`) + **S-Curve** (`Kp=2.30`, `Ki=0.17`, `Kd=0.07`, `max_rate=82 deg/s`, `max_accel=210 deg/s²`).
2. **Smith Predictor Delay Extrapolation + Pseudo-Feedforward** *(Deng et al., Sensors 2024)*:
   - Trong `app.py`, với track chính đang live (`hits >= 3`, `time_since_update == 0`, không che khuất) di chuyển nhanh (`>= 25 px/s`), ngoại suy vị trí bù trễ vòng kín `tau <= 65 ms` (kẹp trần `±24 px` ngang / `±14 px` dọc để tránh khuếch đại nhiễu; HUD vẫn vẽ ở vị trí thật).
   - Trong `AxisIBVSPID.step_ibvs()`, cộng thêm thành phần feedforward vận tốc góc có giới hạn (`kff = 0.25` Pan, `0.15` Tilt, kẹp `±18°/s`) **chỉ tác dụng khi trục đang `active`** — tuyệt đối không phá trạng thái nghỉ `REST-QUIET` hay chế độ `MANUAL`.
3. **Auto-Relax triệt tiêu tiếng rè 100% (`REST-QUIET`):** Sau khi trục đứng yên `0.35s`, PCA9685 ghi bit `LEDn_FULL_OFF (4096)` độc lập cho từng trục (Pan/Tilt), cắt dòng giữ về `0 mA` để hộp số `180:1` tự khóa góc im lặng hoàn toàn.
4. **Manual PTZ & Shutdown Idle:** Hỗ trợ chuyển `MANUAL` / `MANUAL-QUIET` (bước `3°/6°/12°`, giữ jog, về tâm `CTR`) qua Web UI; khi bấm `./tracking.sh stop` (`SIGINT`), `_return_to_idle_smoothly()` lướt êm cả 2 trục về **`(pan=90.0°, tilt=93.0°)`** rồi mới cắt `4096 Full-OFF`.

---

## 7. Web UI Tương tác & Streaming Wi-Fi 24 FPS (`pipeline/stream.py`)

- **Bảng điều khiển đầy đủ trên trình duyệt (`http://<pi-ip>:8080/`):**
  - **Tracking & Chế độ:** `Mode: GROUP ↔ SPEAKER` (`/toggle_mode`, phím `[T]`), `Next Speaker` (`[N]`), `Capture` (`/capture`), `Auto-Zoom` (`/toggle_zoom`, lossless `1.00x–1.45x` từ `1280×720` xuống `640×360`), `Boxes` (`/toggle_boxes`, `[H]`), `FOV: 80 ↔ 120` (`/toggle_fov`).
  - **Manual PTZ:** Bật/tắt `Manual PTZ` (`/manual_ptz`, phím `[M]`), D-pad nhấn bước `3°/6°/12°` hoặc nhấn giữ (`WASD`/mũi tên), nút `CTR` đưa về tâm.
  - **Telemetry nhẹ (`~0.1%` CPU Core 0):** `/metrics.json` poll `2.5 Hz` (~800 bytes), render HTML/DOM 100% trên trình duyệt; đọc nhiệt độ cache `1 Hz`.
- **Tối ưu chống khựng/freeze Wi-Fi & `libjpeg-turbo` NEON:**
  - Điều nhịp bằng **phase accumulator `_next_publish_t`** + `stream_push_interval = min(0.015, 0.45 / stream_fps)`.
  - Tối ưu TCP socket: `TCP_NODELAY = 1`, `SO_SNDBUF = 65536` (`64 KB`), `settimeout(5.0)` (tránh tích tụ hàng đợi TCP gây lag 0.5–1s).
  - **`_TurboJpegEncoder` Zero-Alloc:** Bọc trực tiếp `/usr/lib/aarch64-linux-gnu/libturbojpeg.so.0` qua `ctypes` (`TJFLAG_FASTDCT | TJFLAG_NOREALLOC`, `TJSAMP_420`) với bộ đệm cấp phát trước cố định → nén 720p chỉ **`4.31 ms`** (nhanh hơn `4.77 ms` của `cv2.imencode`, 0 lần malloc/frame).

---

## 8. Tối ưu Hệ thống, Nhiệt độ, Điện năng & Mạng trên Raspberry Pi 5

1. **Tản nhiệt & DVFS cân bằng (`/boot/firmware/config.txt`):** Active Cooler quay liên tục từ `25°C` (`100%` PWM từ `42°C`, `~8.700–9.000 RPM`); gỡ ép xung `2.7 GHz` về DVFS chuẩn **`1.5–2.4 GHz`** giúp giảm `>50%` công suất lõi lúc nghỉ (`0.954V → 0.785V`), giữ tải 56 FPS ổn định ở **`50–59.5°C`**.
2. **Tắt Wi-Fi Power Save vĩnh viễn:** Chạy `iw dev wlan0 set power_save off` và lưu cố định trong `/etc/NetworkManager/conf.d/wifi-powersave-off.conf` (`wifi.powersave = 2`) — triệt tiêu hiện tượng chip Wi-Fi ngủ ngắn mỗi 5–10s làm đứng hình `/stream.mjpg`.
3. **Định tuyến mạng song song & Dọn sạch tài nguyên:** `eth0` đặt `ipv4.never-default yes` chạy song song với `wlan0`; dọn sạch 2 file ONNX YuNet/SFace (`37.2 MB`) và xác nhận `0` tiến trình con, `0` rò rỉ `/dev/shm/psm_*` sau mỗi lần `stop`.

---

## 9. Kết quả Kiểm chứng & Benchmark Tổng hợp trên Pi 5 (`FPS=56`, `model_occ_320x576`)

| Chỉ số đo thực tế | Baseline (`refactor/core-pipeline` `77bae54`) | Mặc định — AdaScale ON (`e39ed99`) | Đối chứng — Cố định `576×320` (`--no-adaptive-scale`) |
| :--- | :---: | :---: | :---: |
| **`pipeline_fps`** (Core 1) | `55.9 FPS` | **`55.9–56.1 FPS`** | **`56.0–56.1 FPS`** |
| **`ai_fps`** (Cores 2–3) | `28.4 FPS` | **`48.4–49.5 FPS`** (`416×256`) / **`30.3–30.6 FPS`** (`576×320`) | **`29.4–30.0 FPS`** (`576×320`) |
| **Wi-Fi `/stream.mjpg`** | `23.9 FPS` (`p95=78.0ms`, `max=125.0ms`) | **`24.0 FPS`** (`p95=63.0ms`, **`max=79.0ms`**, `0` gaps `>180ms`) | — |
| **JPEG Encode 720p** | `4.77 ms` (OpenCV) | **`4.31 ms`** (`libjpeg-turbo NEON`, zero-alloc) | **`4.31 ms`** |
| **MediaPipe Idle Tick** | `45.3 ms` (Palm SSD FP32) | **`0.76 ms/tick`** (Reducto skip lúc đứng yên) | **`0.76 ms/tick`** |
| **OSNet x0.25 Re-ID** | `11.9–18.2 ms` (`90.3 ms` lazy-load) | `11.9–18.2 ms` (`(512,)` L2-norm) | `11.9–18.2 ms` |
| **Anti-Coast-Drift (~5m)** | `18.85 px` | **`18.84 px`** (`<= 20.0 px`) | **`18.84 px`** |
| **Nhiệt độ CPU** | `54.5°C` | `50.1–59.5°C` | `58.4–59.5°C` |

---

## 10. Lệnh Vận hành Nhanh & Đổi Model trên Pi 5

Ba model `DetectOcc` (`Precision = 0.8890`) cài sẵn trong `/home/pi/speaker_tracking/`:

| Thư mục Model | Input (`W×H`) | Thời gian NCNN thuần (2T) | Vai trò |
| :--- | :---: | :---: | :--- |
| **`model_occ_320x576`** *(Mặc định — tầng Xa)* | `576 × 320` | `26.63 ms` (`37.5 FPS`) | Tầm xa `5–11m+`, phòng tối/CLAHE, đông người |
| **`model_occ_256x416`** *(AdaScale — tầng Gần/Trung)* | `416 × 256` | `15.15 ms` (`66.0 FPS`) | Tự động kích hoạt ở cự ly gần/trung (`ai_fps ~48–49.5 FPS`) |
| **`model_occ_192x320`** *(Tùy chọn siêu nhẹ)* | `320 × 192` | `8.26 ms` (`121.1 FPS`) | Chạy cực mát, tầm gần tốc độ cao |

```bash
cd /home/pi/speaker_tracking

# Khởi chạy / Dừng pipeline
./tracking.sh                                        # Chạy nền mặc định 56 FPS (AdaScale 576x320 <-> 416x256)
./tracking.sh fg                                     # Chạy foreground xem log trực tiếp (Ctrl+C để dừng)
./tracking.sh stop                                   # Lướt servo về idle (90°, 93°) rồi tắt sạch

# Tùy chọn cấu hình nâng cao
EXTRA_ARGS="--no-adaptive-scale" ./tracking.sh fg    # Khóa cứng 576x320 (tắt AdaScale)
MODEL=model_occ_256x416 ./tracking.sh                # Chạy thuần model 416x256
FPS=56 ./tracking.sh fg                              # Chỉ định rõ FPS (mặc định 56)

# Giám sát phần cứng & Telemetry
./power_watch.py                                     # Công suất (W), Core V/A, nhiệt độ, RPM mỗi giây
tail -f /home/pi/speaker_tracking/run.log
curl -s http://127.0.0.1:8080/metrics.json | python3 -m json.tool
```
