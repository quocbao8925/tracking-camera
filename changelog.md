# Changelog — `refactor/pipeline-optimizations`

- **Nhánh:** `refactor/pipeline-optimizations`
- **Commit code chính:** `e39ed99` (`perf: add AdaScale dual-res, Reducto motion gate, dynamic num_hands, OC-SORT ORU/OCM, Smith FF, and libjpeg-turbo NEON`)
- **Tách nhánh từ:** `refactor/core-pipeline` (`77bae54`, giữ nguyên không thay đổi `refactor/core-pipeline`, `develop/mediapipe-osnet`, `main`, và tag `checkpoint-mediapipe-osnet`)
- **Phạm vi thay đổi (`77bae54..e39ed99`):** `8 files changed, 545 insertions(+), 100 deletions(-)` (không áp dụng lượng tử hóa INT8 theo yêu cầu)
- **Quy mô codebase:** `6,877` dòng

---

## 1. Năm nhóm tối ưu đã triển khai (`e39ed99`)

1. **AdaScale Dual-Resolution Detector cho Cores 2–3 (`pipeline/config.py`, `pipeline/detector.py`, `pipeline/app.py`):**
   - Nạp sẵn cả 2 mạng NCNN FP16 (`model_occ_320x576` + `model_occ_256x416`, tổng ~`4.4 MB`, chuyển đổi tức thì `0 ms`) ngay trong `DetectorWorkerProcess`.
   - Bộ điều khiển hysteresis chuyển `576×320 → 416×256` khi có người ở cự ly gần/trung (`min_h_ratio >= 0.34` ổn định `>= 15` chu kỳ, không CLAHE, `<= 3` người), và quay về `576×320` tức thì khi phòng trống (`empty_det_streak >= 2`), người đi ra xa (`min_h_ratio <= 0.25`), bật Auto-CLAHE hoặc đông người (`>= 4`).
   - Hỗ trợ tắt bằng `--no-adaptive-scale` hoặc chỉ định model nhanh bằng `--fast-model`; hiển thị độ phân giải thực tế đang chạy trên `ai_res` & stdout (`scale=416x256` / `576x320`).
2. **Reducto Motion-Gated MediaPipe + Dynamic `num_hands` + Smart Single-Pass HandPose cho Core 1 (`pipeline/semantic.py`):**
   - **Motion Gate bất biến ego-motion:** cắt ROI thân trên theo bounding box đang track về `48×48` (tự trượt theo góc quay camera) để tính L1 diff; nếu cảnh đứng yên (`motion < 4.5`) và trong chu kỳ heartbeat `1.4s`, bỏ qua lượt Palm SSD (`45.3 ms` → **`0.76 ms`/tick**).
   - **Dynamic `num_hands`:** ở `GROUP` mode hoặc khi không cần kiểm tra `TWO_PALMS`, giới hạn `max_hands = 1` và chỉ xét `palms[:1]`, dừng ngay khi gặp cử chỉ hợp lệ đầu tiên; vẫn giữ `max_hands = 2` ở `SPEAKER` mode đông người để giữ nguyên cử chỉ `TWO_PALMS`.
   - **Smart HandPose 2nd-Pass & Zero-Copy 2× Stride:** chỉ chạy lượt HandPose rộng `scale=3.6` khi độ tin cậy ở vùng giáp ranh `[0.28, 0.60)` (bỏ lượt thừa `27.4 ms` trên false positive nền); dùng view `image_bgr[::2, ::2]` không copy khi resize khung `1280×720` về `192×192` cho Palm SSD; tự ưu tiên `XnnpackExecutionProvider` nếu bản ONNX Runtime hỗ trợ.
3. **OC-SORT (`ORU` + `OCM`) cho Core 1 (`tracker/fasttracker_constant_gain.py`):**
   - **ORU (Observation-Centric Re-Update):** khi track tái khớp sau `gap >= 2` bước mất dấu/che khuất, nội suy quỹ đạo ảo tuyến tính giữa `last_obs` và quan sát mới (`steps <= 8`) để cập nhật lại `ConstantGainKalmanFilter`, loại bỏ trôi vận tốc hậu che khuất trong khi vẫn giữ nguyên phanh chống trôi `coast` (`<= 20 px`).
   - **OCM (Observation-Centric Momentum):** bổ sung chi phí lệch hướng vận tốc quan sát (`ocm_weight = 0.12`) trong vòng khớp Stage-1 (giữ nguyên ngưỡng IoU) để chống nhảy ID khi 2 người cắt chéo nhau; `shift_ego()` đồng bộ dịch cả `last_obs` và `obs_history`.
4. **Smith Predictor Delay Extrapolation + Pseudo-Feedforward vận tốc cho Servo (`tracker/stabilizer_pid.py`, `pipeline/servo.py`, `pipeline/app.py`):**
   - Ngoại suy bù trễ có giới hạn (`tau <= 65 ms`, kẹp `±24 px` ngang / `±14 px` dọc, deadband tốc độ `>= 25 px/s`) trên track chính đang live; giữ nguyên điểm `hub_anchor` thật khi vẽ HUD.
   - Thêm feedforward vận tốc góc có kẹp trần (`kff = 0.25` Pan, `0.15` Tilt, giới hạn `±18°/s`) trong `AxisIBVSPID.step_ibvs()` **chỉ tác dụng khi trục đang `active`** (tuyệt đối không đánh thức servo trong deadband / `REST-QUIET` / `MANUAL`).
5. **Nén MJPEG Zero-Alloc bằng `libjpeg-turbo` NEON SIMD cho Core 0 (`pipeline/stream.py`):**
   - Bọc trực tiếp `/usr/lib/aarch64-linux-gnu/libturbojpeg.so.0` qua `ctypes` (`TJFLAG_FASTDCT | TJFLAG_NOREALLOC`, `TJSAMP_420`) với bộ đệm cấp phát trước cố định (0 lần malloc/frame), tự fallback về `cv2.imencode` nếu không có thư viện.

---

## 2. Kết quả kiểm chứng trên Raspberry Pi 5 (`FPS=56`, `model_occ_320x576`)

- **Kiểm tra cú pháp & Unit tests (`PYCOMPILE_OK`, `UNIT_OPT_ALL_OK`):**
  - Anti-coast-drift: **`18.84 px`** (`<= 20.0 px`).
  - OC-SORT ORU + `shift_ego`: hồi phục vận tốc `vx = 11.49 px/step` sau `gap = 4`; OCM giữ đúng 2 ID khi cắt chéo.
  - Smith FF: giữ yên `REST-QUIET` trong deadband, tăng vận tốc bám chủ động (`17.53` vs `12.63 deg/s`).
  - Reducto Motion Gate: bỏ qua `5/5` khung đứng yên (**`0.76 ms/tick`** so với `45.3 ms` Palm SSD), kích hoạt ngay khi có chuyển động ROI; `OSNet x0.25` trả vector `(512,)` chuẩn hóa L2.
  - `libjpeg-turbo NEON`: nén 720p nhanh hơn OpenCV (`4.31 ms` vs `4.77 ms`, ~`10%`), giải mã lại hợp lệ.
- **Đo live trên Pi 5 (so sánh với baseline `refactor/core-pipeline` `77bae54`: `pipeline_fps=55.9`, `ai_fps=28.4`, MJPEG `23.9 FPS`, `p95=78.0ms`, `max=125.0ms`):**
  - **Run A (mặc định — AdaScale ON + đủ 5 tối ưu):**
    - `pipeline_fps`: **`55.9–56.1 FPS`** (không tụt).
    - `ai_fps`: **`48.4–49.5 FPS`** khi có người ở cự ly gần/trung (`scale=416x256`, tăng **+72%**) và tự chuyển mượt về `scale=576x320` đạt **`30.3–30.6 FPS`** khi phòng trống / xa.
    - Wi-Fi `/stream.mjpg` (10s, `libjpeg-turbo NEON`): **`24.0 FPS`** (`241` frames), **`p95 = 63.0 ms`**, **`max = 79.0 ms`**, **`0` gaps `> 180 ms`**.
    - API `/manual_ptz?cmd=status`, `/toggle_mode?mode=speaker` (OSNet lazy-load → `LOCKED`, `locked_id=1`) và `/toggle_mode?mode=group` hoạt động ổn định.
  - **Run B (đối chứng cố định `576×320` qua `--no-adaptive-scale`, 12s):**
    - `pipeline_fps`: **`56.0–56.1 FPS`**, `ai_fps`: **`29.4–30.0 FPS`** (không tụt, nhỉnh hơn baseline `28.4 FPS`), `temp = 58.4–59.5°C`.
  - Dọn sạch sau khi dừng: `CLEAN_NO_PROCS`, `CLEAN_NO_SHM`, servo về idle êm (`89.4, 92.4`).

---

## 3. Quy mô từng file trên `refactor/pipeline-optimizations` (`6,877` dòng)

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
