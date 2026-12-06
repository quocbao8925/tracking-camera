# Tài liệu Kỹ thuật: Nâng cấp & Tối ưu Hệ thống Tracking Camera trên Raspberry Pi 5

Tài liệu này tổng hợp toàn bộ những nâng cấp về **phần cứng, kiến trúc phần mềm, mô hình AI, thuật toán tracking, điều khiển servo Pan-Tilt và tối ưu hệ thống** đã được thực hiện cho đồ án trên **Raspberry Pi 5 + Pi Camera Module 3 Wide + Waveshare PCA9685 Pan-Tilt HAT**.

---

## 1. Tóm tắt cải thiện (Trước vs. Sau)

| Hạng mục | Trước khi tối ưu | Sau khi nâng cấp |
|---|---|---|
| **Tốc độ xử lý (FPS)** | `18.9 FPS` (chạy tuần tự 1 luồng) | **`40.0 FPS`** mặc định (mở khóa tới **`60–90+ FPS`** ở FOV 80°) |
| **Thời gian detect NCNN** | `~69.9 ms` / frame | **`~15.5–18 ms`** / frame (`model_occ_256x416`, FP16 SIMD) |
| **Tác nhân bị nhận nhầm** | Bắt nhầm ghế, rèm cửa, trần nhà | **0 nhận nhầm đồ vật** (`P=0.8890` + cổng lọc track chặt) |
| **Người ở xa & bị che khuất** | Hay mất người khi lùi xa hoặc khuất bàn | Bám liên tục: **`78.9°` FOV + `416×256` + Fovea 720p + Stage-2.5** |
| **Góc nhìn camera (FOV)** | Cố định `120°` (lệch phân bố dataset) | Mặc định **`80°` chuẩn** + nút chuyển **live `80° ↔ 120°`** trên Web |
| **Chế độ bám khung hình** | Chỉ khóa cứng **1 người đầu tiên** | **Nối chấm vàng đầu nhiều người** về tâm nhóm cân bằng |
| **Điều khiển Pan-Tilt (PID)** | Dễ giật/dao động, quá tải I2C | **2-DOF SIMC IBVS PID** + vùng êm kép + tăng tốc **`+20%`** |
| **Tiếng kêu rè Servo Tilt** | Kêu rè liên tục khi nhìn ngang | **Im lặng 100% (`REST-QUIET`)** nhờ tự ngắt PWM `0 mA` |
| **Tắt tiến trình (`stop`)** | Dừng đột ngột, camera nằm lệch | **Lướt mượt về vị trí idle (`90°, 85°`) trong `~2.5s`** rồi tắt |
| **Zoom & Giao diện Web** | Không có điều khiển trực tiếp | Zoom số êm `1.00x–1.45x` + nút `Auto-Zoom`, `Boxes`, `FOV` |
| **Nhiệt độ & Tiêu thụ điện** | `67–69°C` (ép xung 2.7 GHz, quạt kẹt) | **`42–50°C`** (`~8900 RPM`), DVFS giảm **>50% điện lúc nghỉ** |
| **Cấu trúc mã nguồn** | 1 file đơn >1.700 dòng khó bảo trì | Tách thành gói module **`pipeline/`** + **`tracker/`** gọn nhẹ |

---

## 2. Kiến trúc Đa nhân 4-Core & Cấu trúc Code

Thay vì để camera, YOLO, tracker và servo chờ nhau trên cùng 1 luồng, pipeline mới chia tải bất đối xứng lên đúng **4 nhân Cortex-A76** của Raspberry Pi 5 bằng `os.sched_setaffinity`:

```mermaid
flowchart LR
    C0["Core 0: Camera & Stream\nPicamera2 PiSP DMA (1280x720 + 416x234)\nAuto-Zoom 720p + MJPEG Web UI (:8080)"]
    C1["Core 1: Điều phối & Servo\nCoordinator 40+ FPS (FastTracker + 1-Euro Filter)\nVòng điều khiển Servo 50 Hz (SIMC PID)"]
    C23["Cores 2-3: AI Detector\nNCNN ARMv8.2 FP16 SIMD (~15.5-18 ms)\nAdaptive Skip (k=1..3) + 720p Fovea ROI"]

    C0 -->|"LatestSlot (0-copy RGB)"| C1
    C1 -->|"Submit ảnh lores / ROI"| C23
    C23 -->|"Kết quả bất đồng bộ"| C1
    C1 -->|"Khung hình + HUD"| C0
```

### Cấu trúc thư mục `/home/pi/speaker_tracking/`
- **`run_tracking.py`**: File khởi chạy CLI mỏng (~48 dòng), thiết lập affinity OpenMP (`2 3`) trước khi nạp thư viện C++ và gọi `pipeline.main()`.
- **`pipeline/`**:
  - `system.py`: Gắn nhân CPU (`pin_current_thread`), đọc nhiệt độ, phân tích `metadata.yaml`, hộp thư đơn `LatestSlot` (luôn lấy frame mới nhất, không bao giờ tích tụ độ trễ).
  - `config.py`: Tham số CLI và tự chọn model mặc định (`model_occ_256x416`).
  - `camera.py`: Luồng `Picamera2` PiSP DMA hai luồng (hoặc dự phòng `rpicam-vid`), hỗ trợ đổi góc nhìn `80° ↔ 120°` trực tiếp không cần tắt chương trình.
  - `detector.py`: Bao bọc NCNN FP16 (`YoloNcnnFast`), tự bật tăng sáng **CLAHE** khi phòng tối/ngược sáng (`lux < 8` hoặc `luma < 72`), và **720p Foveated ROI Crop**.
  - `servo.py`: Driver I2C trực tiếp `Pca9685` + luồng `ServoThread` `50 Hz`, tự ngắt PWM khi nghỉ (`4096`) và tự quay về idle khi `stop`.
  - `stream.py`: HTTP Server, giao diện web tương tác, zoom số chậm từ ảnh `1280×720` và vẽ HUD.
  - `app.py`: Vòng lặp chính `main()` ghép nối toàn bộ các luồng.
- **`tracker/`**: Bộ lọc Kalman hằng hệ số (`constant_gain_kf.py`), `SpeakerFastTracker` (`fasttracker_constant_gain.py`), mô hình chiếu camera & PID (`stabilizer_pid.py`).
- **Tiện ích**: `start_tracking.sh` (khởi chạy/dừng gọn), `power_watch.py` (đo công suất Watt PMIC, Core V/A, nhiệt độ, RPM mỗi giây).

*(Việc chia module không làm giảm FPS vì Python chỉ `import` một lần duy nhất lúc khởi động.)*

---

## 3. Tối ưu Camera, Góc nhìn (FOV) & AI Detect

### 3.1. Giải quyết lệch miền góc rộng (`120°` vs `80°`)
- Ở chế độ full cảm biến (`2304×1296`), ống kính `imx708_wide` có góc nhìn chéo **`120°` (`102° × 67°`)** làm người ở xa bị thu nhỏ rất mạnh và biến dạng phối cảnh ở rìa khung hình, khác với phần lớn dữ liệu huấn luyện (COCO).
- Chế độ mặc định mới **`--fov-mode natural`** dùng mode crop phần cứng **`1536×864`** của IMX708, cho góc nhìn tự nhiên **`78.9° ngang × 49.7° dọc`** (`~88°` chéo):
  - Khớp với phân bố ống kính của tập huấn luyện, hết méo rìa, đẩy độ tự tin thực tế từ `0.55` lên **`0.84`** trên cùng một góc đặt máy.
  - Tăng **`2.31×`** diện tích pixel quang học lên người ở xa (kết hợp với đầu vào model `416×256` tăng tổng cộng **`~3.9×`**) trong khi tầm bao quát Pan-Tilt (`25°–155°`) vẫn đạt **`208.9°`** toàn phòng.
  - Vẫn giữ khả năng chuyển **live `FOV: 80 ↔ 120`** ngay trên giao diện Web (chú ý chế độ Wide `120°` bị giới hạn phần cứng cảm biến ở `56 FPS`).

### 3.2. Chọn mô hình `model_occ_256x416` (`DetectOcc`) & Tăng tốc NCNN
- Chuyển từ pipeline tiền xử lý OpenCV thuần sang `ncnn.Mat.from_pixels_resize` (C++ SIMD) và bật `use_fp16_arithmetic = True` (ARMv8.2 `asimdhp`), rút ngắn thời gian suy luận từ `~69.9 ms` xuống **`~15.5–18 ms`**.
- Qua thực nghiệm, bản `context_deep` (`cutmix`) dễ báo nhầm ghế/trần nhà nên đã chuyển sang **`model_occ_256x416`** (`yolo26-rpi5-p3p4-context-occ`, **`Precision = 0.8890`**). Nhánh phụ `DetectOcc` giúp mạng giữ điểm confidence cao khi người bị che nửa thân dưới bởi bàn/ghế, đồng thời tự lược bỏ khi export nên không tốn thêm chi phí suy luận.
- **720p Foveated ROI Crop**: Nếu một người **đã được xác nhận (`hits >= 4`)** đứng ở xa hoặc bị che khuất và đột ngột rớt detect 1–4 frame, `DetectorWorkerThread` cắt ngay vùng `416×256` nét `1:1` từ luồng HD `1280×720` để phóng to và bắt lại người đó, giữ nguyên các người gần xung quanh.

---

## 4. Thuật toán Tracking & Khung hình Nhóm (Multi-Person Hub)

1. **Bù chuyển động camera (`ServoPoseHistory`)**: Ghi nhận lịch sử góc quay servo kèm hằng số trễ động cơ `tau_servo = 0.09s`. Mỗi frame đều dịch chuyển ngược trạng thái Kalman trước khi khớp (`compensate_ego_motion`), giúp track không bị mất dấu khi camera quay nhanh.
2. **`SpeakerFastTracker` + `ConstantGainKalmanFilter`**:
   - Dùng ma trận độ lợi Kalman tính sẵn theo từng nấc chiều cao box (bỏ phép nghịch đảo ma trận `8×8` mỗi frame).
   - **Cổng lọc 2 lớp chống nhận nhầm**: Chỉ cho phép tạo track mới với detection tin cậy cao (`det_thresh >= 0.35`, `new_track_thresh >= 0.40`, xác nhận liên tiếp `min_hits = 3`), nên đồ vật nhiễu không thể tự sinh ID.
   - **Stage-2 & Stage-2.5 Partial-Occlusion (`_associate_partial_occlusion`)**: Dành riêng cho **track người thật đã xác nhận**, cho phép khớp xuống ngưỡng thấp (`0.18`) và khớp theo tỷ lệ vùng đầu-vai phía trên (`containment >= 0.65` hoặc `upper_iou >= 0.36`). Khi một người bước ra sau bàn hoặc bục giảng (chiều cao box đột ngột thu ngắn còn 1/3), thuật toán **giữ nguyên ID** và chặn xung vận tốc giả trục dọc trong Kalman Filter để khung xanh không bị nhảy lên trần nhà.
3. **Nối chấm vàng phần đầu & Tâm khung nhóm (`--framing-mode group`)**:
   - `merge_same_person_boxes`: Gộp các box lồng nhau của cùng 1 người (tránh 1 người ra 2 chấm vàng).
   - `adaptive_head_anchor`: Đặt chấm vàng (tâm box đỏ) vào vùng mắt/đầu (`0.15–0.19` chiều cao box từ trên xuống) ngay cả khi người dang tay rộng.
   - `compute_group_hub_target`: Nối toàn bộ các chấm vàng về điểm tâm chung theo tổ hợp **75% Chebyshev Span Midpoint** (cân bằng lề trái/phải để lọt tối đa số người vào khung) + **25% Weighted Centroid**, kết hợp trọng số `group_weight` tăng/giảm liên tục giúp camera chuyển khung êm khi có người bước vào hoặc rời khung hình.

---

## 5. Điều khiển Servo Pan-Tilt, Chống Rè & Idle Shutdown

1. **Chuỗi xử lý tín hiệu**: Chiếu tọa độ pixel qua mô hình `PinholeCameraModel` chính xác bằng hàm `atan2` → lọc nhiễu & ước lượng đạo hàm bằng **1€ Filter** (Casiez et al., CHI 2012) → đưa vào bộ điều khiển **SIMC Delay-Safe Closed-Loop IBVS PID** ($K_p \cdot L < 1/e$, loại bỏ hoàn toàn hiện tượng rung lắc khi cộng góc vòng hở).
2. **Hồ sơ PID & Tăng tốc +20%**:
   - Kết hợp **Dual-Zone Comfort Hysteresis** (ngưỡng đánh thức `4.8°`, ngưỡng dừng `1.3°`, hạn chế servo nhúc nhích liên tục) và bộ giới hạn gia tốc hình chữ S (**S-Curve**).
   - Đã tinh chỉnh tăng tốc độ tracking ~20%: `Kp = 2.30`, `Ki = 0.17`, `Kd = 0.07`, `servo_max_rate = 82.0 deg/s`, `servo_max_accel = 210.0 deg/s²` (hỗ trợ người di chuyển nhanh `> 4–6 m/s`).
3. **Khắc phục triệt để tiếng kêu rè Servo Tilt (`REST-QUIET`)**:
   - Khi gá camera nhìn ngang, lực căng cáp CSI và trọng tâm kéo trục Tilt lệch nhẹ `~0.6°–1.0°` — vượt vùng chết biến trở servo (`±0.4°`) nhưng chưa thắng nổi ma sát nghỉ hộp số `180:1`, gây kẹt rung 50 Hz.
   - Giải pháp: Bật mặc định chế độ tự ngắt PWM độc lập từng trục (`--relax-on-rest`, `--relax-after 0.35s`). Sau khi trục dừng `0.35s`, PCA9685 ghi bit `LEDn_FULL_OFF (4096)` để ngắt dòng cuộn dây về `0 mA` (hộp số tự hãm giữ nguyên góc cam, im lặng 100%, thậm chí trục Tilt vẫn im trong khi Pan đang quay ngang).
4. **Về vị trí idle êm khi tắt (`./start_tracking.sh stop`)**:
   - Khi nhận lệnh dừng, `ServoThread._return_to_idle_smoothly()` điều khiển cả 2 trục lướt mượt về tâm (`pan=90.0°`, `tilt=85.0°`, tốc độ tối đa `32 deg/s`) trong **`~2.2–2.5 giây`**, dừng ổn định rồi mới ghi `4096 Full-OFF` và thoát tiến trình.

---

## 6. Giao diện Web UI & Zoom số (`http://192.168.137.10:8080/`)

- **3 nút điều khiển trực tiếp** không làm gián đoạn tracking:
  - `Auto-Zoom: ON/OFF` (`/toggle_zoom`): Cắt zoom số không mất nét từ luồng HD `1280×720` lên đầu ra `640×360` (`1.00x – 1.45x`), tốc độ phóng cực chậm và mượt (`0.07x/s` khi zoom vào, `0.14x/s` khi mở rộng), có vùng trễ `0.08x` chống nhịp thở.
  - `Boxes: SHOW/HIDE` (`/toggle_boxes`): Ẩn/hiện toàn bộ khung, chấm vàng, đường nối và thanh HUD.
  - `FOV: 80 (Natural) / 120 (Wide)` (`/toggle_fov`): Chuyển nóng góc nhìn cảm biến ngay trên web và tự tính lại hình học PID.
- Endpoint bổ sung: `/metrics.json` (telemetry JSON), `/snapshot.jpg` (ảnh tĩnh tức thời), `/stream.mjpg` (luồng video MJPEG).

---

## 7. Tối ưu Hệ thống, Nhiệt độ, Điện năng & Mạng trên Pi 5

1. **Đường cong quạt liên tục & Khắc phục cấn HAT**:
   - Thêm cấu hình quạt chủ động vào `/boot/firmware/config.txt` (`dtparam=cooling_fan=on`, khởi động quạt từ `25°C`, đạt 100% PWM từ `42°C`) cùng systemd service `rpi5-fan-continuous.service`.
   - Khi gắn Pan-Tilt HAT đủ khoảng hở không làm cấn cánh quạt, tốc độ quạt đạt **`~8.700–9.000 RPM`**.
2. **Giảm nhiệt & dòng điện bằng DVFS cân bằng (`/boot/firmware/config.txt`)**:
   - Gỡ bỏ ép xung khóa cứng trước đó (`arm_freq=2700`, `force_turbo=1`, `over_voltage_delta=50000` giữ `0.954V` 24/7) về DVFS động chuẩn Pi 5 (`arm_freq_min=1500`, `arm_freq=2400`, bản sao lưu tại `/boot/firmware/config.txt.bak_overclock`).
   - Kết quả đo thực tế: điện áp lõi khi nghỉ hạ từ `0.954V → 0.785V` (giảm **>50%** công suất lõi lúc nghỉ), khi tải 40 FPS giữ `0.865V`, nhiệt độ ổn định **`42–50°C`** (giảm mạnh so với mức `67–69°C` trước kia).
3. **Định tuyến mạng song song (`eth0` + `wlan0`) & Dọn dẹp**:
   - Sửa `Wired connection 1` (`eth0` nối laptop `192.168.137.10`) sang `ipv4.never-default yes` để Wi-Fi `wlan0` (`192.168.1.5`) đảm nhận đường ra Internet (GitHub/APT) trong khi `eth0` vẫn giữ kết nối LAN độ trễ thấp với laptop.
   - Đã tạo `.gitignore` loại bỏ file log, cache và các model cũ thử nghiệm; dọn dẹp các file test cũ trước `01/09/2026`.

---

## 8. Lệnh Vận hành Nhanh trên Pi 5

```bash
cd /home/pi/speaker_tracking

# Khởi chạy / Dừng pipeline
./start_tracking.sh                 # Chạy nền mặc định 40 FPS (log: run.log)
FPS=60 ./start_tracking.sh          # Chạy nền ở 60 FPS (FOV 80 độ)
./start_tracking.sh fg              # Chạy foreground (Ctrl+C để dừng)
./start_tracking.sh stop            # Đưa servo về idle (~2.5s) rồi tắt hẳn

# Giám sát phần cứng & Telemetry
./power_watch.py                    # Xem công suất (W), Core V/A, nhiệt độ, RPM mỗi 1s
tail -f /home/pi/speaker_tracking/run.log
curl -s http://127.0.0.1:8080/metrics.json | python3 -m json.tool
```
