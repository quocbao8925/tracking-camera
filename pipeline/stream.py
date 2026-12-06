"""Async 720p smart auto-zoom, HUD renderer, and MJPEG + interactive web UI server pinned to Core 0."""

from __future__ import annotations

import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from .system import LatestSlot, pin_current_thread


class MjpegStream:
    """Async Lossless 720p Smart Auto-Zoom + HUD Renderer + MJPEG HTTP Server pinned to Core 0."""

    def __init__(
        self,
        host: str,
        port: int,
        out_w: int = 640,
        out_h: int = 360,
        max_fps: float = 24.0,
        quality: int = 70,
        auto_zoom: bool = True,
        max_zoom: float = 1.45,
        show_boxes: bool = True,
        pin_cores: bool = True,
    ):
        self.condition = threading.Condition()
        self.jpeg: bytes | None = None
        self.sequence = 0
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.min_publish_interval = 1.0 / max(1.0, float(max_fps))
        self.quality = int(quality)
        self.last_publish = 0.0
        self.auto_zoom = bool(auto_zoom)
        self.max_zoom = max(1.0, float(max_zoom))
        self.show_boxes = bool(show_boxes)
        self.fov_mode = "natural"
        self.fov_toggle_cb = None  # callable(mode:str) -> bool, set by main()
        self.current_zoom = 1.0
        self._target_zoom_held = 1.0
        self._zoom_cx: float | None = None
        self._zoom_cy: float | None = None
        self._last_crop_t: float | None = None
        self.pin_cores = pin_cores

        self.render_slot = LatestSlot()
        self.metrics_lock = threading.Lock()
        self.metrics: dict = {"status": "starting"}
        self.active_clients = 0
        stream = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path in ("/", "/index.html"):
                    page = b"""<!doctype html><meta name=viewport content='width=device-width,initial-scale=1'>
<title>YOLO26 RPi5 Active Tracking</title>
<style>body{margin:0;background:#0d1117;color:#e6edf3;font:15px system-ui,sans-serif;text-align:center}
header{padding:8px 12px;background:#161b22;border-bottom:1px solid #30363d;display:flex;justify-content:center;align-items:center;gap:10px;flex-wrap:wrap}
.badge{background:#21262d;padding:4px 10px;border-radius:6px;font-family:monospace;font-size:13px}
button{background:#238636;color:#fff;border:none;padding:5px 12px;border-radius:6px;cursor:pointer;font-weight:600;font-size:13px}
button.off{background:#484f58}
img{width:min(100vw,1120px);height:auto;display:block;margin:8px auto;border-radius:6px;border:1px solid #30363d}</style>
<header><b>YOLO26 RPi5 Active Tracking</b><span id=m class=badge>connecting...</span>
<button id=zb onclick="fetch('/toggle_zoom').then(r=>r.json()).then(u)">Auto-Zoom</button>
<button id=bb onclick="fetch('/toggle_boxes').then(r=>r.json()).then(u)">Boxes: ON</button>
<button id=fb onclick="this.disabled=true;fetch('/toggle_fov').then(r=>r.json()).then(u).finally(()=>setTimeout(()=>this.disabled=false,1500))">FOV</button></header>
<img src='/stream.mjpg'>
<script>function u(d){
document.getElementById('m').textContent=`FPS: ${d.fps||0} | Det: ${d.det_ms||0}ms (${d.model||''}) | FOV: ${d.hfov_deg||79}deg | People: ${d.tracked_people||0} | Zoom: ${(d.zoom||1).toFixed(2)}x | Servo: ${d.servo_state||'OFF'} (${d.pan_deg||0}/${d.tilt_deg||0}) | Duty: ${d.servo_duty_pct||0}% | ${d.temp_c||0}C`;
const zb=document.getElementById('zb');zb.textContent=`Auto-Zoom: ${d.auto_zoom?'ON':'OFF'} (${(d.zoom||1).toFixed(2)}x)`;zb.className=d.auto_zoom?'':'off';
const bb=document.getElementById('bb');bb.textContent=`Boxes: ${d.show_boxes?'SHOW':'HIDE'}`;bb.className=d.show_boxes?'':'off';
const fb=document.getElementById('fb');const w=(d.fov_mode==='wide');fb.textContent=w?'FOV: 120 (Wide)':'FOV: 80 (Natural)';fb.className=w?'off':'';}
setInterval(()=>fetch('/metrics.json').then(r=>r.json()).then(u).catch(()=>{}),800);</script>"""
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(page)))
                    self.end_headers()
                    self.wfile.write(page)
                elif self.path == "/toggle_zoom":
                    stream.auto_zoom = not stream.auto_zoom
                    with stream.metrics_lock:
                        stream.metrics["auto_zoom"] = stream.auto_zoom
                        stream.metrics["show_boxes"] = stream.show_boxes
                        payload = json.dumps(stream.metrics).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path == "/toggle_boxes":
                    stream.show_boxes = not stream.show_boxes
                    with stream.metrics_lock:
                        stream.metrics["show_boxes"] = stream.show_boxes
                        stream.metrics["auto_zoom"] = stream.auto_zoom
                        payload = json.dumps(stream.metrics).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path.startswith("/toggle_fov") or self.path.startswith("/set_fov"):
                    if self.path.startswith("/set_fov"):
                        want = "wide" if "wide" in self.path or "120" in self.path else "natural"
                    else:
                        want = "natural" if stream.fov_mode == "wide" else "wide"
                    ok = bool(stream.fov_toggle_cb(want)) if stream.fov_toggle_cb else False
                    with stream.metrics_lock:
                        stream.metrics["fov_request"] = want
                        stream.metrics["fov_request_ok"] = ok
                        stream.metrics["auto_zoom"] = stream.auto_zoom
                        stream.metrics["show_boxes"] = stream.show_boxes
                        payload = json.dumps(stream.metrics).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path == "/metrics.json":
                    with stream.metrics_lock:
                        stream.metrics["auto_zoom"] = stream.auto_zoom
                        stream.metrics["show_boxes"] = stream.show_boxes
                        stream.metrics["zoom"] = round(stream.current_zoom, 2)
                        payload = json.dumps(stream.metrics).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path == "/snapshot.jpg":
                    with stream.condition:
                        if stream.jpeg is None:
                            self.send_error(503, "No camera frame yet")
                            return
                        jpeg = stream.jpeg
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.end_headers()
                    self.wfile.write(jpeg)
                elif self.path == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    sequence = -1
                    with stream.condition:
                        stream.active_clients += 1
                    try:
                        while not stream.render_slot.stop.is_set():
                            with stream.condition:
                                ok = stream.condition.wait_for(
                                    lambda: stream.render_slot.stop.is_set()
                                    or (stream.sequence != sequence and stream.jpeg is not None),
                                    timeout=1.0,
                                )
                                if not ok or stream.jpeg is None:
                                    continue
                                if stream.render_slot.stop.is_set():
                                    break
                                sequence, jpeg = stream.sequence, stream.jpeg
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpeg)).encode()
                                + b"\r\n\r\n"
                                + jpeg
                                + b"\r\n"
                            )
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                    finally:
                        with stream.condition:
                            stream.active_clients = max(0, stream.active_clients - 1)
                else:
                    self.send_error(404)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.http_thread = threading.Thread(target=self._run_http, name="mjpeg-http", daemon=True)
        self.encoder_thread = threading.Thread(target=self._run_encoder, name="stream-encoder", daemon=True)

    def _run_http(self) -> None:
        pin_current_thread({0}, "mjpeg-http", self.pin_cores)
        self.server.serve_forever()

    def _compute_crop_window(self, src_w: int, src_h: int, tracks: list, hub_anchor: tuple[float, float] | None) -> tuple[int, int, int, int]:
        """Compute ultra-slow, gentle lossless 720p digital zoom crop [x0, y0, cw, ch] with deadband & slew limit."""
        now = time.monotonic()
        dt = 0.04 if self._last_crop_t is None else max(0.005, min(0.25, now - self._last_crop_t))
        self._last_crop_t = now

        if self._zoom_cx is None or self._zoom_cy is None:
            self._zoom_cx, self._zoom_cy = 0.5 * src_w, 0.5 * src_h

        raw_target_z = 1.0
        target_cx, target_cy = 0.5 * src_w, 0.5 * src_h

        if self.auto_zoom and self.max_zoom > 1.01 and tracks:
            active_boxes = [t[:4] for t in tracks if not t[5]] or [t[:4] for t in tracks]
            gx1 = min(float(b[0]) for b in active_boxes)
            gy1 = min(float(b[1]) for b in active_boxes)
            gx2 = max(float(b[2]) for b in active_boxes)
            gy2 = max(float(b[3]) for b in active_boxes)

            # Generous framing margin (2.65x width, 2.05x height) keeps digital zoom subtle and relaxed
            span_w = max(180.0, (gx2 - gx1) * 2.65)
            span_h = max(160.0, (gy2 - gy1) * 2.05)
            raw_target_z = max(1.0, min(self.max_zoom, src_w / span_w, src_h / span_h))
            if hub_anchor is not None:
                target_cx = float(hub_anchor[0])
                target_cy = float(hub_anchor[1]) + 0.08 * (gy2 - gy1)
            else:
                target_cx = 0.5 * (gx1 + gx2)
                target_cy = 0.5 * (gy1 + gy2)

        # Hysteresis deadband (0.08x) stops zoom breathing/pumping on tiny bbox fluctuations
        if raw_target_z == 1.0 or abs(raw_target_z - self._target_zoom_held) >= 0.08:
            self._target_zoom_held = raw_target_z

        # Asymmetric slow slew rate + gentle EMA:
        # - Zoom-in: max 0.07x / sec (~6s glide from 1.0x -> 1.45x)
        # - Zoom-out: max 0.14x / sec (widens smoothly without clipping when someone enters)
        diff_z = self._target_zoom_held - self.current_zoom
        alpha_z = 0.025 if diff_z >= 0 else 0.045
        max_dz = (0.07 if diff_z >= 0 else 0.14) * dt
        step_z = max(-max_dz, min(max_dz, alpha_z * diff_z))
        self.current_zoom += step_z
        if abs(self.current_zoom - 1.0) < 0.015 and self._target_zoom_held == 1.0:
            self.current_zoom = 1.0

        # Gentle pan glide inside the 720p canvas with small center deadband
        if math.hypot(target_cx - self._zoom_cx, target_cy - self._zoom_cy) > 12.0:
            self._zoom_cx += 0.045 * (target_cx - self._zoom_cx)
            self._zoom_cy += 0.045 * (target_cy - self._zoom_cy)

        cw = max(self.out_w // 2, min(src_w, int(round(src_w / self.current_zoom))))
        ch = max(self.out_h // 2, min(src_h, int(round(src_h / self.current_zoom))))
        x0 = max(0, min(src_w - cw, int(round(self._zoom_cx - 0.5 * cw))))
        y0 = max(0, min(src_h - ch, int(round(self._zoom_cy - 0.5 * ch))))
        return x0, y0, cw, ch

    def _run_encoder(self) -> None:
        pin_current_thread({0}, "stream-encoder", self.pin_cores)
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.quality]
        seq = 0
        while not self.render_slot.stop.is_set():
            seq, packet = self.render_slot.get(seq, timeout=0.5)
            if packet is None:
                continue
            now = time.monotonic()
            interval = self.min_publish_interval if self.active_clients > 0 else max(0.5, self.min_publish_interval)
            if now - self.last_publish < interval:
                continue
            self.last_publish = now

            frame, detections, tracks, head_targets, hub_anchor, comfort_px, hud_prefix = packet
            sh, sw = frame.shape[:2]
            x0, y0, cw, ch = self._compute_crop_window(sw, sh, tracks, hub_anchor)
            hud_full = f"{hud_prefix} Zoom:{self.current_zoom:.2f}x"
            vis = self.draw_hud(
                frame, detections, tracks, head_targets, hub_anchor, comfort_px, hud_full,
                crop_xywh=(x0, y0, cw, ch), out_wh=(self.out_w, self.out_h),
                show_boxes=self.show_boxes,
            )
            ok, encoded = cv2.imencode(".jpg", vis, encode_params)
            if ok:
                data = encoded.tobytes()
                with self.condition:
                    self.jpeg = data
                    self.sequence += 1
                    self.condition.notify_all()

    @staticmethod
    def draw_hud(
        frame: np.ndarray,
        detections: list,
        tracks: list,
        head_targets: list[tuple[list[float], tuple[float, float], float]],
        hub_anchor: tuple[float, float] | None,
        comfort_px: tuple[int, int, int, int],
        hud_text: str,
        crop_xywh: tuple[int, int, int, int] | None = None,
        out_wh: tuple[int, int] | None = None,
        show_boxes: bool = True,
    ) -> np.ndarray:
        sh, sw = frame.shape[:2]
        if crop_xywh is not None:
            x0, y0, cw, ch = crop_xywh
            cropped = frame[y0 : y0 + ch, x0 : x0 + cw]
        else:
            x0, y0, cw, ch = 0, 0, sw, sh
            cropped = frame

        ow, oh = out_wh if out_wh is not None else (cw, ch)
        if cropped.shape[1] != ow or cropped.shape[0] != oh:
            vis = cv2.resize(cropped, (ow, oh), interpolation=cv2.INTER_LINEAR)
        else:
            vis = cropped.copy()

        if not show_boxes:
            return vis

        sx = float(ow) / float(max(1, cw))
        sy = float(oh) / float(max(1, ch))

        def tx(x: float) -> int:
            return int(round((x - x0) * sx))

        def ty(y: float) -> int:
            return int(round((y - y0) * sy))

        cx1, cy1, cx2, cy2 = comfort_px
        cv2.rectangle(vis, (tx(cx1), ty(cy1)), (tx(cx2), ty(cy2)), (95, 95, 95), 1)
        cv2.drawMarker(vis, (tx(0.5 * (cx1 + cx2)), ty(0.5 * (cy1 + cy2))), (230, 230, 230), cv2.MARKER_CROSS, 16, 1)

        for box, _conf in detections:
            if _conf < 0.35:
                continue
            bx, by, bw, bh = box
            cv2.rectangle(vis, (tx(bx), ty(by)), (tx(bx + bw), ty(by + bh)), (255, 170, 0), 1)

        for trk in tracks:
            x1, y1, x2, y2, track_id, lost_or_occ, score = trk[:7]
            color = (0, 165, 255) if lost_or_occ else (0, 235, 80)
            p1x, p1y, p2x, p2y = tx(x1), ty(y1), tx(x2), ty(y2)
            cv2.rectangle(vis, (p1x, p1y), (p2x, p2y), color, 2)
            state_lbl = "coast" if lost_or_occ else "trk"
            cv2.putText(
                vis,
                f"ID {track_id} ({state_lbl}) {score:.2f}",
                (max(4, p1x), max(34, p1y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                color,
                1,
                cv2.LINE_AA,
            )

        dots_sorted: list[tuple[int, int]] = []
        for hbox, (ax, ay), _weight in head_targets:
            hx1, hy1, hx2, hy2 = hbox
            cv2.rectangle(vis, (tx(hx1), ty(hy1)), (tx(hx2), ty(hy2)), (0, 50, 255), 2)
            dots_sorted.append((tx(ax), ty(ay)))

        if len(dots_sorted) >= 2 and hub_anchor is not None:
            dots_sorted.sort(key=lambda p: p[0])
            hx, hy = tx(hub_anchor[0]), ty(hub_anchor[1])
            for i in range(len(dots_sorted) - 1):
                cv2.line(vis, dots_sorted[i], dots_sorted[i + 1], (0, 180, 255), 1, cv2.LINE_AA)
            for px, py in dots_sorted:
                cv2.line(vis, (px, py), (hx, hy), (0, 240, 255), 2, cv2.LINE_AA)

        for px, py in dots_sorted:
            cv2.circle(vis, (px, py), 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(vis, (px, py), 4, (0, 255, 255), -1, cv2.LINE_AA)

        if hub_anchor is not None and len(dots_sorted) >= 2:
            hx, hy = tx(hub_anchor[0]), ty(hub_anchor[1])
            cv2.circle(vis, (hx, hy), 8, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.circle(vis, (hx, hy), 4, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"Group({len(dots_sorted)})",
                (hx + 10, max(36, hy - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )

        cv2.rectangle(vis, (0, 0), (ow, 24), (15, 15, 15), -1)
        cv2.putText(vis, hud_text, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
        return vis

    def start(self) -> None:
        self.http_thread.start()
        self.encoder_thread.start()

    def submit(self, packet: tuple, metrics: dict) -> None:
        with self.metrics_lock:
            self.metrics = metrics
        now = time.monotonic()
        interval = self.min_publish_interval if self.active_clients > 0 else max(0.5, self.min_publish_interval)
        if now - self.last_publish >= interval * 0.85:
            self.render_slot.put(packet)

    def close(self) -> None:
        self.render_slot.close()
        with self.condition:
            self.condition.notify_all()
        self.server.shutdown()
        self.server.server_close()
        self.encoder_thread.join(timeout=2)
        self.http_thread.join(timeout=2)
