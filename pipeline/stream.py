"""Async 720p smart auto-zoom, HUD renderer, and MJPEG + interactive web UI server pinned to Core 0."""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import math
import socket
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from .system import LatestSlot, pin_current_thread


class _TurboJpegEncoder:
    """Zero-allocation ARM NEON SIMD JPEG encoder backed directly by system libturbojpeg.so.0."""

    _TJPF_BGR = 1
    _TJSAMP_420 = 2
    _TJFLAG_NOREALLOC = 1024
    _TJFLAG_FASTDCT = 2048

    def __init__(self, width: int, height: int, quality: int = 75) -> None:
        lib_candidates = (
            "/usr/lib/aarch64-linux-gnu/libturbojpeg.so.0",
            "/usr/lib/libturbojpeg.so.0",
            ctypes.util.find_library("turbojpeg"),
        )
        lib = None
        for path in lib_candidates:
            if not path:
                continue
            try:
                lib = ctypes.CDLL(path)
                break
            except OSError:
                continue
        if lib is None:
            raise OSError("libturbojpeg shared library not found")

        lib.tjInitCompress.restype = ctypes.c_void_p
        lib.tjDestroy.argtypes = [ctypes.c_void_p]
        lib.tjDestroy.restype = ctypes.c_int
        lib.tjBufSize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.tjBufSize.restype = ctypes.c_ulong
        lib.tjCompress2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.tjCompress2.restype = ctypes.c_int

        handle = lib.tjInitCompress()
        if not handle:
            raise RuntimeError("tjInitCompress() returned NULL")

        self._lib = lib
        self._handle = handle
        self.quality = max(1, min(100, int(quality)))
        self._buf_cap = 0
        self._buf = None
        self._buf_ptr = ctypes.c_void_p(0)
        self._ensure_buffer(max(64, int(width)), max(64, int(height)))

    def _ensure_buffer(self, w: int, h: int) -> None:
        needed = int(self._lib.tjBufSize(int(w), int(h), self._TJSAMP_420))
        if needed <= self._buf_cap and self._buf is not None:
            return
        self._buf = (ctypes.c_ubyte * needed)()
        self._buf_cap = needed
        self._buf_ptr = ctypes.c_void_p(ctypes.addressof(self._buf))

    def encode(self, bgr: np.ndarray) -> bytes | None:
        if self._handle is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
            return None
        arr = bgr if bgr.flags["C_CONTIGUOUS"] else np.ascontiguousarray(bgr)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        self._ensure_buffer(w, h)
        out_ptr = ctypes.c_void_p(self._buf_ptr.value)
        out_sz = ctypes.c_ulong(self._buf_cap)
        ret = self._lib.tjCompress2(
            self._handle,
            arr.ctypes.data,
            w,
            int(arr.strides[0]),
            h,
            self._TJPF_BGR,
            ctypes.byref(out_ptr),
            ctypes.byref(out_sz),
            self._TJSAMP_420,
            self.quality,
            self._TJFLAG_FASTDCT | self._TJFLAG_NOREALLOC,
        )
        if ret != 0 or out_sz.value == 0:
            return None
        return bytes(memoryview(self._buf)[: int(out_sz.value)])

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._lib.tjDestroy(self._handle)
            except Exception:
                pass
            self._handle = None
            self._buf = None
            self._buf_cap = 0


def write_capture_files(
    capture_dir: Path,
    stem: str,
    hud_jpeg: bytes | None,
    raw_bgr: np.ndarray,
    hud_meta: dict,
    metrics_copy: dict,
    now_dt: datetime | None = None,
) -> dict:
    """Serialize capture files (_hud.jpg, _raw.jpg, .json) to disk."""
    now_dt = now_dt or datetime.now()
    capture_dir.mkdir(parents=True, exist_ok=True)
    hud_path = capture_dir / f"{stem}_hud.jpg"
    raw_path = capture_dir / f"{stem}_raw.jpg"
    json_path = capture_dir / f"{stem}.json"

    if hud_jpeg is not None:
        hud_path.write_bytes(hud_jpeg)
    cv2.imwrite(str(raw_path), raw_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

    meta_out = {
        "timestamp": now_dt.isoformat(timespec="milliseconds"),
        "stem": stem,
        "raw_shape": [int(raw_bgr.shape[1]), int(raw_bgr.shape[0])],
        "metrics": metrics_copy,
        "active_boxes": hud_meta.get("active_boxes", []),
        "palm_center": [round(float(v), 1) for v in hud_meta["palm_center"]] if hud_meta.get("palm_center") else None,
    }
    json_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    tags = "hud+raw+json" if hud_jpeg is not None else "raw+json"
    print(f"[Capture] Saved {stem} ({tags}) -> {capture_dir}", flush=True)
    return {
        "ok": True,
        "stem": stem,
        "dir": str(capture_dir),
        "hud": str(hud_path) if hud_jpeg is not None else None,
        "raw": str(raw_path),
        "json": str(json_path),
    }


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
        capture_dir: str | Path | None = None,
    ):
        self.condition = threading.Condition()
        self.jpeg: bytes | None = None
        self.jpeg_backend = "opencv"
        self.sequence = 0
        self.out_w = int(out_w)
        self.out_h = int(out_h)
        self.min_publish_interval = 1.0 / max(1.0, float(max_fps))
        self.quality = int(quality)
        self.last_publish = 0.0
        self._next_publish_t = 0.0
        self.auto_zoom = bool(auto_zoom)
        self.max_zoom = max(1.0, float(max_zoom))
        self.show_boxes = bool(show_boxes)
        self.fov_mode = "natural"
        self.fov_toggle_cb = None  # callable(mode:str) -> bool, set by main()
        self.unlock_group_cb = None  # callable() -> None, set by main()
        self.mode_toggle_cb = None  # callable(params: dict) -> dict, set by main()
        self.ptz_cb = None  # callable(params: dict) -> dict, set by main()
        self.current_zoom = 1.0
        self._target_zoom_held = 1.0
        self._zoom_cx: float | None = None
        self._zoom_cy: float | None = None
        self._last_crop_t: float | None = None
        self.pin_cores = pin_cores
        self.capture_dir = Path(capture_dir) if capture_dir else Path("captures")
        self._capture_lock = threading.Lock()
        self._last_raw_bgr: np.ndarray | None = None
        self._last_hud_meta: dict | None = None
        self.capture_count = 0
        self.last_capture_stem = ""

        self.render_slot = LatestSlot()
        self.metrics_lock = threading.Lock()
        self.metrics: dict = {"status": "starting"}
        self.active_clients = 0
        stream = self

        class Handler(BaseHTTPRequestHandler):
            def setup(self):
                super().setup()
                try:
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass

            def do_GET(self):
                parsed = urlsplit(self.path)
                req_path = parsed.path
                query_params = parse_qs(parsed.query)
                if req_path in ("/", "/index.html"):
                    page = b"""<!doctype html><meta name=viewport content='width=device-width,initial-scale=1'>
<title>YOLO26 Active Speaker Tracking</title>
<style>body{margin:0;background:#0d1117;color:#e6edf3;font:14px system-ui,sans-serif;text-align:center}
header{padding:8px 12px;background:#161b22;border-bottom:1px solid #30363d;display:flex;justify-content:center;align-items:center;gap:8px;flex-wrap:wrap}
.badge{background:#21262d;padding:4px 10px;border-radius:6px;font-family:monospace;font-size:12px;border:1px solid #30363d}
.mode{padding:4px 10px;border-radius:6px;font-weight:700;font-size:12px;font-family:monospace;background:#1f6feb;color:#fff}
.mode.group{background:#238636}
.mode.lock{background:#0891b2}
.mode.search{background:#d97706}
.mode.manual{background:#b45309}
button{background:#238636;color:#fff;border:none;padding:5px 11px;border-radius:6px;cursor:pointer;font-weight:600;font-size:12px;user-select:none;-webkit-user-select:none}
button:disabled{opacity:0.45;cursor:not-allowed}
button.off{background:#484f58}
button.warn{background:#1f6feb}
button.cyan{background:#0891b2}
button.amber{background:#d97706}
button.cap{background:#8957e5}
button.cap:active{background:#6e40c9}
.stage{display:flex;justify-content:center;align-items:flex-start;gap:12px;flex-wrap:wrap;padding:6px 10px}
img{width:min(100%,1020px);height:auto;display:block;border-radius:6px;border:1px solid #30363d}
.ptz{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px 12px;width:214px;display:flex;flex-direction:column;gap:8px;align-items:center}
.ptz-title{font-weight:700;font-size:13px;color:#e6edf3}
.ptz-meta{font-family:monospace;font-size:11px;color:#8b949e;line-height:1.45}
.ptz-steps{display:flex;gap:5px;width:100%}
.ptz-steps button{flex:1;padding:4px 0;background:#21262d;border:1px solid #30363d;color:#c9d1d9}
.ptz-steps button.active{background:#1f6feb;border-color:#58a6ff;color:#fff}
.dpad{display:grid;grid-template-columns:repeat(3,56px);grid-template-rows:repeat(3,44px);gap:6px;margin:2px 0}
.dpad button{padding:0;font-size:13px;background:#21262d;border:1px solid #30363d;touch-action:none}
.dpad button:hover{background:#30363d}
.dpad button.active,.dpad button:active{background:#1f6feb;border-color:#58a6ff}
.dpad button.ctr{background:#0891b2;font-size:12px}
.dpad .sp{visibility:hidden}
.ptz-foot{font-family:monospace;font-size:11px;color:#8b949e}
.hint{color:#8b949e;font-size:12px;margin:4px 12px 10px;font-family:monospace}
.toast{display:inline-block;margin:4px 0 2px;padding:3px 10px;border-radius:5px;font-family:monospace;font-size:12px;color:#58a6ff;background:#161b22;border:1px solid #30363d;min-height:16px}</style>
<header><b>YOLO26 + MediaPipe + OSNet</b><span id=mb class="mode group">GROUP</span><span id=m class=badge>connecting...</span>
<button id=zb onclick="fetch('/toggle_zoom').then(r=>r.json()).then(u)">Auto-Zoom</button>
<button id=bb onclick="fetch('/toggle_boxes').then(r=>r.json()).then(u)">Boxes: ON</button>
<button id=fb onclick="this.disabled=true;fetch('/toggle_fov').then(r=>r.json()).then(u).finally(()=>setTimeout(()=>this.disabled=false,1500))">FOV</button>
<button id=gb class=warn onclick="fetch('/unlock_group').then(r=>r.json()).then(u)">Reset Group</button>
<button id=cb class=cap onclick="doCap()">Capture (0)</button></header>
<div id=ct class=toast>Press [Capture] or key [C] to save | Manual PTZ: Click or Hold D-Pad / Arrow keys / WASD</div>
<div class=stage>
<img src='/stream.mjpg'>
<div id=ptzPanel class=ptz>
<div class=ptz-title>Manual Control</div>
<button id=pm class=off style="width:100%" onclick="ptzModeToggle()">Manual PTZ: OFF (AUTO)</button>
<button id=tm style="width:100%" onclick="toggleTrackMode()">Mode: GROUP (To SPEAKER)</button>
<button id=ns class=off style="width:100%" onclick="nextSpeaker()" disabled>Next Speaker [N]</button>
<div id=pa class=ptz-meta>Servo: -- | Pan: 90.0 deg | Tilt: 90.0 deg</div>
<div class=ptz-steps>
<button id=st3 onclick="setPtzStep(3)">3 deg</button>
<button id=st6 class=active onclick="setPtzStep(6)">6 deg</button>
<button id=st12 onclick="setPtzStep(12)">12 deg</button>
</div>
<div class=dpad>
<span class=sp></span>
<button id=bu title="Tilt Up (Up/W)" onpointerdown="ptzPress(0,-1,event)" onpointerup="ptzRelease(event)" onpointercancel="ptzRelease(event)" onlostpointercapture="ptzRelease(event)">&uarr;<br>Up</button>
<span class=sp></span>
<button id=bl title="Pan Left (Left/A)" onpointerdown="ptzPress(-1,0,event)" onpointerup="ptzRelease(event)" onpointercancel="ptzRelease(event)" onlostpointercapture="ptzRelease(event)">&larr; L</button>
<button id=bc class=ctr title="Center / Home (H)" onclick="ptzCmd('/manual_ptz?cmd=center')">CTR</button>
<button id=br title="Pan Right (Right/D)" onpointerdown="ptzPress(1,0,event)" onpointerup="ptzRelease(event)" onpointercancel="ptzRelease(event)" onlostpointercapture="ptzRelease(event)">R &rarr;</button>
<span class=sp></span>
<button id=bd title="Tilt Down (Down/S)" onpointerdown="ptzPress(0,1,event)" onpointerup="ptzRelease(event)" onpointercancel="ptzRelease(event)" onlostpointercapture="ptzRelease(event)">Down<br>&darr;</button>
<span class=sp></span>
</div>
<div class=ptz-foot>[M] PTZ Auto/Manual | [T] Mode<br>[N] Next ID | [H] Center | [WASD]</div>
</div>
</div>
<div class=hint>Gestures (1.0s pause buffer): [OPEN PALM 3.0s] Lock Speaker / Unlock Group / Switch Lock | [2 OPEN PALMS 3.0s] Unlock Group | [PEACE SIGN 2-Fingers 2.0s] Capture Photo -&gt; captures/</div>
<script>let lastCap='';
let ptzStep=6, holdTimer=null, jogTimer=null, jogActive=false, pressActive=false, activeDir=null, lastKeyJogAt=0, keyJogActive=false;
function setPtzStep(s){
  ptzStep=s;
  ['st3','st6','st12'].forEach(id=>document.getElementById(id).className=(id===('st'+s)?'active':''));
}
function applyPtzRes(d){
  if(!d)return;
  if(d.error){document.getElementById('ct').textContent=`PTZ: ${d.error}`;return;}
  if('pan_deg' in d&&'tilt_deg' in d){
    document.getElementById('pa').textContent=`Servo: ${d.servo_state||(d.servo_enabled===false?'OFF':'ON')} | Pan: ${Number(d.pan_deg).toFixed(1)} deg | Tilt: ${Number(d.tilt_deg).toFixed(1)} deg`;
  }
  const pm=document.getElementById('pm');
  if('manual_mode' in d){
    pm.textContent=d.manual_mode?'Manual PTZ: ON (Switch AUTO)':'Manual PTZ: OFF (AUTO)';
    pm.className=d.manual_mode?'amber':'off';
  }
  const ct=document.getElementById('ct');
  if(d.servo_enabled!==false&&'pan_deg' in d){
    ct.textContent=`PTZ ${d.manual_mode?'MANUAL':'AUTO'} -> Pan: ${Number(d.pan_deg).toFixed(1)} deg | Tilt: ${Number(d.tilt_deg).toFixed(1)} deg (${d.servo_state||''})`;
  }
}
function ptzCmd(url){
  return fetch(url,{cache:'no-store'}).then(r=>r.json()).then(applyPtzRes).catch(()=>{});
}
function ptzModeToggle(){
  ptzCmd('/manual_ptz?cmd=mode&toggle=1');
}
function toggleTrackMode(){
  const tm=document.getElementById('tm');
  tm.disabled=true;
  fetch('/toggle_mode',{cache:'no-store'}).then(r=>r.json()).then(d=>{
    const ct=document.getElementById('ct');
    if(d.ok){
      const sp=(d.framing_mode==='speaker');
      ct.textContent=sp?'Manual Mode -> SPEAKER [ReID] (Locking target...)':'Manual Mode -> GROUP-TURBO (75% Cheb + 25% Cent)';
      setTimeout(()=>fetch('/metrics.json',{cache:'no-store'}).then(r=>r.json()).then(u).catch(()=>{}),120);
    }else{
      ct.textContent=`Mode toggle failed: ${d.error||'unknown'}`;
    }
  }).catch(()=>{}).finally(()=>setTimeout(()=>{tm.disabled=false;},160));
}
function nextSpeaker(){
  fetch('/toggle_mode?action=next',{cache:'no-store'}).then(r=>r.json()).then(d=>{
    const ct=document.getElementById('ct');
    if(d.ok){
      ct.textContent='Manual Mode -> Switching to next tracked speaker [ReID]...';
      setTimeout(()=>fetch('/metrics.json',{cache:'no-store'}).then(r=>r.json()).then(u).catch(()=>{}),120);
    }else{
      ct.textContent=`Switch speaker: ${d.error||'unavailable'}`;
    }
  }).catch(()=>{});
}
function sendJog(dx,dy){
  ptzCmd(`/manual_ptz?cmd=jog&dx=${dx}&dy=${dy}&rate=28&dur=0.45`);
}
function ptzPress(dx,dy,e){
  if(e){
    if(e.pointerType==='mouse'&&e.button!==0)return;
    e.preventDefault();
    try{e.currentTarget.setPointerCapture(e.pointerId);}catch(_){}
  }
  clearTimers();
  pressActive=true;jogActive=false;activeDir=[dx,dy];
  holdTimer=setTimeout(()=>{
    if(!pressActive)return;
    jogActive=true;
    sendJog(dx,dy);
    jogTimer=setInterval(()=>sendJog(dx,dy),140);
  },170);
}
function clearTimers(){
  if(holdTimer){clearTimeout(holdTimer);holdTimer=null;}
  if(jogTimer){clearInterval(jogTimer);jogTimer=null;}
}
function ptzRelease(e){
  if(e)e.preventDefault();
  if(!pressActive)return;
  const wasJog=jogActive, dir=activeDir;
  pressActive=false;jogActive=false;activeDir=null;
  clearTimers();
  if(wasJog){ptzCmd('/manual_ptz?cmd=stop');}
  else if(dir){ptzCmd(`/manual_ptz?cmd=step&dx=${dir[0]}&dy=${dir[1]}&step=${ptzStep}`);}
}
window.addEventListener('blur',()=>{
  if(pressActive||jogActive||keyJogActive){
    pressActive=false;jogActive=false;keyJogActive=false;activeDir=null;clearTimers();ptzCmd('/manual_ptz?cmd=stop');
  }
});
function showCap(d){
  const ct=document.getElementById('ct');
  if(d.last_capture&&d.last_capture!==lastCap){
    lastCap=d.last_capture;
    ct.textContent=`Captured #${d.capture_count||0}: ${d.last_capture} (_hud.jpg, _raw.jpg, .json) -> captures/`;
  }
}
function doCap(){
fetch('/capture').then(r=>r.json()).then(d=>{
  const ct=document.getElementById('ct');
  if(d.ok){lastCap=d.stem;ct.textContent=`Captured #${d.count}: ${d.stem} (_hud.jpg, _raw.jpg, .json) -> ${d.dir}`;document.getElementById('cb').textContent=`Capture (${d.count})`;}
  else{ct.textContent=`Capture failed: ${d.error||'unknown'}`;}
}).catch(()=>{});}
function keyToDir(k){
  if(k==='ArrowLeft'||k==='a'||k==='A')return[-1,0];
  if(k==='ArrowRight'||k==='d'||k==='D')return[1,0];
  if(k==='ArrowUp'||k==='w'||k==='W')return[0,-1];
  if(k==='ArrowDown'||k==='s'||k==='S')return[0,1];
  return null;
}
document.addEventListener('keydown',e=>{
  if(e.ctrlKey||e.altKey||e.metaKey)return;
  const tag=(e.target&&e.target.tagName)||'';
  if(tag==='INPUT'||tag==='TEXTAREA'||tag==='SELECT')return;
  if(!e.repeat&&(e.key==='c'||e.key==='C'||e.code==='Space')){e.preventDefault();doCap();return;}
  if(!e.repeat&&(e.key==='m'||e.key==='M')){e.preventDefault();ptzModeToggle();return;}
  if(!e.repeat&&(e.key==='t'||e.key==='T')){e.preventDefault();toggleTrackMode();return;}
  if(!e.repeat&&(e.key==='n'||e.key==='N')){e.preventDefault();nextSpeaker();return;}
  if(!e.repeat&&(e.key==='h'||e.key==='H')){e.preventDefault();ptzCmd('/manual_ptz?cmd=center');return;}
  const dir=keyToDir(e.key);
  if(dir){
    e.preventDefault();
    if(!e.repeat){
      keyJogActive=false;
      ptzCmd(`/manual_ptz?cmd=step&dx=${dir[0]}&dy=${dir[1]}&step=${ptzStep}`);
    }else{
      const nowMs=performance.now();
      if(!keyJogActive||(nowMs-lastKeyJogAt)>=140){
        keyJogActive=true;lastKeyJogAt=nowMs;
        sendJog(dir[0],dir[1]);
      }
    }
  }
});
document.addEventListener('keyup',e=>{
  if(keyJogActive&&keyToDir(e.key)){keyJogActive=false;ptzCmd('/manual_ptz?cmd=stop');}
});
function u(d){
const mb=document.getElementById('mb');
const trkBadge=(d.framing_mode==='speaker')?(d.locked_id!=null?`SPEAKER [ID:${d.locked_id} Sim:${(d.reid_sim||0).toFixed(2)}]`:'SPEAKER-SEARCH [ReID]'):'GROUP-TURBO (No-ReID)';
if(d.manual_mode){
  mb.textContent=`MANUAL PTZ [${Number(d.pan_deg||90).toFixed(1)}, ${Number(d.tilt_deg||90).toFixed(1)}] | ${trkBadge}`;
  mb.className='mode manual';
}else if(d.framing_mode==='speaker'){
  if(d.locked_id!=null){mb.textContent=`SPEAKER-LOCK [ID:${d.locked_id} Sim:${(d.reid_sim||0).toFixed(2)}]`;mb.className='mode lock';}
  else{mb.textContent='SPEAKER-SEARCH [ReID]';mb.className='mode search';}
}else{mb.textContent='GROUP-TURBO (No-ReID)';mb.className='mode group';}
const hTxt=(d.semantic_enabled===false)?'OFF (--no-semantic)':(d.hold_gesture?(d.hold_paused?`PAUSED ${d.hold_gesture} ${(d.hold_elapsed||0).toFixed(1)}/${(d.hold_target||3).toFixed(1)}s (buf ${(d.grace_rem||0).toFixed(1)}s)`:`${d.hold_gesture} ${(d.hold_elapsed||0).toFixed(1)}/${(d.hold_target||3).toFixed(1)}s`):(d.gesture_raw||'NONE'));
const rTxt=d.framing_mode==='speaker'?(d.reid_enrolled?`${d.reid_state||'LOCKED'} (${(d.reid_sim||0).toFixed(2)})`:'IDLE'):'OFF (Turbo)';
document.getElementById('m').textContent=`Pipeline: ${d.pipeline_fps||d.fps||0} FPS | AI: ${d.ai_fps||0} FPS | Model: ${d.model||''} (${d.ai_res||''}) | Cam: ${d.cam_res||''} | People: ${d.tracked_people||0} | Hand: ${hTxt} | ReID: ${rTxt} | Zoom: ${(d.zoom||1).toFixed(2)}x | Servo: ${d.servo_state||'OFF'} (${d.pan_deg||90},${d.tilt_deg||90}) | Temp: ${d.temp_c||0}C`;
const zb=document.getElementById('zb');zb.textContent=`Auto-Zoom: ${d.auto_zoom?'ON':'OFF'} (${(d.zoom||1).toFixed(2)}x)`;zb.className=d.auto_zoom?'':'off';
const bb=document.getElementById('bb');bb.textContent=`Boxes: ${d.show_boxes?'SHOW':'HIDE'}`;bb.className=d.show_boxes?'':'off';
const fb=document.getElementById('fb');const w=(d.fov_mode==='wide');fb.textContent=w?'FOV: 120 (Wide)':'FOV: 80 (Natural)';fb.className=w?'off':'';
const pm=document.getElementById('pm');pm.textContent=d.manual_mode?'Manual PTZ: ON (Switch AUTO)':'Manual PTZ: OFF (AUTO)';pm.className=d.manual_mode?'amber':'off';
const tm=document.getElementById('tm');
if(d.framing_mode==='speaker'){
  tm.textContent=(d.locked_id!=null)?`Mode: SPEAKER [ID:${d.locked_id}] (To GROUP)`:'Mode: SPEAKER [SEARCH] (To GROUP)';
  tm.className='cyan';
}else{
  tm.textContent='Mode: GROUP (To SPEAKER)';
  tm.className='';
}
const ns=document.getElementById('ns');
const canCycle=(d.framing_mode==='speaker'&&(d.tracked_people||0)>=2);
ns.disabled=!canCycle;
ns.className=canCycle?'warn':'off';
const pa=document.getElementById('pa');
if(d.servo_enabled===false){pa.textContent='Servo disabled (--enable-servo)';}
else{pa.textContent=`Servo: ${d.servo_state||'OFF'} | Pan: ${Number(d.pan_deg||90).toFixed(1)} deg | Tilt: ${Number(d.tilt_deg||90).toFixed(1)} deg`;}
document.getElementById('cb').textContent=`Capture (${d.capture_count||0})`;showCap(d);}
setInterval(()=>fetch('/metrics.json').then(r=>r.json()).then(u).catch(()=>{}),400);</script>"""
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(page)))
                    self.end_headers()
                    self.wfile.write(page)
                elif req_path == "/toggle_zoom":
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
                elif req_path == "/toggle_boxes":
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
                elif req_path.startswith("/toggle_fov") or req_path.startswith("/set_fov"):
                    if req_path.startswith("/set_fov"):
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
                elif req_path == "/unlock_group":
                    if stream.unlock_group_cb:
                        stream.unlock_group_cb()
                    with stream.metrics_lock:
                        stream.metrics["framing_mode"] = "group"
                        stream.metrics["auto_zoom"] = stream.auto_zoom
                        stream.metrics["show_boxes"] = stream.show_boxes
                        payload = json.dumps(stream.metrics).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif req_path == "/toggle_mode" or (
                    req_path == "/manual_ptz"
                    and (query_params.get("cmd", [""])[0] or "").strip().lower() == "track_mode"
                ):
                    if stream.mode_toggle_cb:
                        res = stream.mode_toggle_cb(query_params)
                    else:
                        res = {"ok": False, "error": "Mode toggle callback unavailable"}
                    with stream.metrics_lock:
                        if res.get("ok") and "framing_mode" in res:
                            stream.metrics["framing_mode"] = res["framing_mode"]
                        payload = json.dumps(res).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif req_path == "/manual_ptz":
                    if stream.ptz_cb:
                        res = stream.ptz_cb(query_params)
                    else:
                        res = {
                            "ok": False,
                            "servo_enabled": False,
                            "manual_mode": False,
                            "error": "Servo disabled (--enable-servo required)",
                        }
                    with stream.metrics_lock:
                        if "manual_mode" in res:
                            stream.metrics["manual_mode"] = bool(res["manual_mode"])
                        if "servo_enabled" in res:
                            stream.metrics["servo_enabled"] = bool(res["servo_enabled"])
                        if "servo_state" in res:
                            stream.metrics["servo_state"] = res["servo_state"]
                        if "pan_deg" in res:
                            stream.metrics["pan_deg"] = res["pan_deg"]
                        if "tilt_deg" in res:
                            stream.metrics["tilt_deg"] = res["tilt_deg"]
                        payload = json.dumps(res).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif req_path == "/capture":
                    res = stream.save_capture()
                    payload = json.dumps(res).encode("utf-8")
                    self.send_response(200 if res.get("ok") else 503)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif req_path == "/metrics.json":
                    with stream.metrics_lock:
                        stream.metrics["auto_zoom"] = stream.auto_zoom
                        stream.metrics["show_boxes"] = stream.show_boxes
                        stream.metrics["zoom"] = round(stream.current_zoom, 2)
                        stream.metrics["capture_count"] = stream.capture_count
                        stream.metrics["last_capture"] = stream.last_capture_stem
                        payload = json.dumps(stream.metrics).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif req_path == "/snapshot.jpg":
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
                elif req_path == "/stream.mjpg":
                    try:
                        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
                        self.connection.settimeout(5.0)
                    except OSError:
                        pass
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

    def _compute_crop_window(
        self,
        src_w: int,
        src_h: int,
        tracks: list,
        hub_anchor: tuple[float, float] | None,
        framing_mode: str = "group",
        locked_id: int | None = None,
    ) -> tuple[int, int, int, int]:
        """Compute ultra-slow, gentle lossless 720p digital zoom crop [x0, y0, cw, ch] with deadband & slew limit."""
        now = time.monotonic()
        dt = 0.04 if self._last_crop_t is None else max(0.005, min(0.25, now - self._last_crop_t))
        self._last_crop_t = now

        if self._zoom_cx is None or self._zoom_cy is None:
            self._zoom_cx, self._zoom_cy = 0.5 * src_w, 0.5 * src_h

        raw_target_z = 1.0
        target_cx, target_cy = 0.5 * src_w, 0.5 * src_h

        zoom_tracks = tracks
        if framing_mode == "speaker":
            zoom_tracks = [t for t in tracks if locked_id is not None and int(t[4]) == int(locked_id)]

        if self.auto_zoom and self.max_zoom > 1.01 and zoom_tracks:
            active_boxes = [t[:4] for t in zoom_tracks if not t[5]] or [t[:4] for t in zoom_tracks]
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
        tj_enc: _TurboJpegEncoder | None = None
        try:
            tj_enc = _TurboJpegEncoder(self.out_w, self.out_h, self.quality)
            self.jpeg_backend = "libjpeg-turbo NEON"
            print(f"[Stream] JPEG encoder: libjpeg-turbo NEON (zero-alloc, q={self.quality})", flush=True)
        except Exception:
            tj_enc = None
            self.jpeg_backend = "opencv"
        seq = 0
        try:
            while not self.render_slot.stop.is_set():
                seq, packet = self.render_slot.get(seq, timeout=0.5)
                if packet is None:
                    continue
                now = time.monotonic()
                interval = self.min_publish_interval if self.active_clients > 0 else max(0.5, self.min_publish_interval)
                if self.active_clients > 0:
                    if self._next_publish_t <= 0.0 or (now - self._next_publish_t) > interval:
                        self._next_publish_t = now + interval
                    else:
                        self._next_publish_t += interval
                self.last_publish = now

                frame, detections, tracks, head_targets, hub_anchor, comfort_px, hud_prefix = packet[:7]
                hud_meta = packet[7] if len(packet) > 7 else None
                sh, sw = frame.shape[:2]
                f_mode = hud_meta.get("framing_mode", "group") if hud_meta else "group"
                l_id = hud_meta.get("locked_id") if hud_meta else None
                x0, y0, cw, ch = self._compute_crop_window(sw, sh, tracks, hub_anchor, framing_mode=f_mode, locked_id=l_id)
                if hud_meta is not None:
                    hud_meta = dict(hud_meta)
                    hud_meta["zoom"] = self.current_zoom
                hud_full = f"{hud_prefix} Zoom:{self.current_zoom:.2f}x"
                vis = self.draw_hud(
                    frame, detections, tracks, head_targets, hub_anchor, comfort_px, hud_full,
                    crop_xywh=(x0, y0, cw, ch), out_wh=(self.out_w, self.out_h),
                    show_boxes=self.show_boxes, hud_meta=hud_meta,
                )
                data = tj_enc.encode(vis) if tj_enc is not None else None
                if data is None:
                    ok, encoded = cv2.imencode(".jpg", vis, encode_params)
                    if ok:
                        data = encoded.tobytes()
                if data is not None:
                    with self._capture_lock:
                        self._last_raw_bgr = frame
                        self._last_hud_meta = hud_meta
                    with self.condition:
                        self.jpeg = data
                        self.sequence += 1
                        self.condition.notify_all()
        finally:
            if tj_enc is not None:
                tj_enc.close()

    def _prepare_capture_snapshot(self, fallback_bgr: np.ndarray | None = None) -> tuple[dict | None, str]:
        with self._capture_lock:
            raw_bgr = self._last_raw_bgr.copy() if self._last_raw_bgr is not None else (fallback_bgr.copy() if fallback_bgr is not None else None)
            hud_meta = dict(self._last_hud_meta) if self._last_hud_meta is not None else {}
        with self.condition:
            hud_jpeg = self.jpeg
        if raw_bgr is None:
            return None, "No frame available yet"
        with self._capture_lock:
            now_dt = datetime.now()
            stem = now_dt.strftime("cap_%Y%m%d_%H%M%S_") + f"{now_dt.microsecond // 1000:03d}"
            self.capture_count += 1
            count = self.capture_count
            self.last_capture_stem = stem
        with self.metrics_lock:
            self.metrics["capture_count"] = count
            self.metrics["last_capture"] = stem
            metrics_copy = dict(self.metrics)
        return {
            "stem": stem,
            "count": count,
            "now_dt": now_dt,
            "hud_jpeg": hud_jpeg,
            "raw_bgr": raw_bgr,
            "hud_meta": hud_meta,
            "metrics_copy": metrics_copy,
        }, ""

    def save_capture(self) -> dict:
        """Save latest annotated HUD JPEG, clean raw 720p BGR JPEG, and debug JSON into `capture_dir`."""
        snap, err = self._prepare_capture_snapshot()
        if snap is None:
            return {"ok": False, "error": err}
        out = write_capture_files(
            self.capture_dir,
            snap["stem"],
            snap["hud_jpeg"],
            snap["raw_bgr"],
            snap["hud_meta"],
            snap["metrics_copy"],
            snap["now_dt"],
        )
        out["count"] = snap["count"]
        return out

    def save_capture_async(self, fallback_bgr: np.ndarray | None = None) -> dict:
        """Snapshot latest frame under lock and write capture files off-thread with zero tracking stall."""
        snap, err = self._prepare_capture_snapshot(fallback_bgr=fallback_bgr)
        if snap is None:
            return {"ok": False, "error": err}
        threading.Thread(
            target=write_capture_files,
            args=(
                self.capture_dir,
                snap["stem"],
                snap["hud_jpeg"],
                snap["raw_bgr"],
                snap["hud_meta"],
                snap["metrics_copy"],
                snap["now_dt"],
            ),
            name="capture-writer",
            daemon=True,
        ).start()
        return {
            "ok": True,
            "stem": snap["stem"],
            "dir": str(self.capture_dir),
            "count": snap["count"],
        }

    @staticmethod
    def _draw_top_hud_bar(vis: np.ndarray, ow: int, hud_text: str, hud_meta: dict | None) -> None:
        if hud_meta is None:
            cv2.rectangle(vis, (0, 0), (ow, 24), (15, 15, 15), -1)
            cv2.putText(vis, hud_text, (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)
            return

        cv2.rectangle(vis, (0, 0), (ow, 46), (14, 18, 24), -1)
        cv2.line(vis, (0, 46), (ow, 46), (55, 65, 81), 1)
        f_scale_top = 0.44 if ow >= 800 else 0.34
        f_scale_sub = 0.38 if ow >= 800 else 0.30

        mode = hud_meta.get("framing_mode", "group")
        lid = hud_meta.get("locked_id")
        sim = float(hud_meta.get("reid_sim", 0.0))
        if mode == "speaker":
            if lid is not None:
                short_mode = f"LOCK:{lid}({sim:.2f})"
                top_color = (255, 235, 0)
            else:
                short_mode = "SEARCH[ReID]"
                top_color = (0, 195, 255)
            short_trk = "FCG+ReID"
        else:
            short_mode = "GROUP"
            top_color = (120, 255, 150)
            short_trk = "FCG-Turbo"

        if hud_meta.get("manual_mode"):
            short_mode = f"MANUAL|{short_mode}"
            top_color = (80, 175, 255)

        pipeline_fps = float(hud_meta.get("pipeline_fps", hud_meta.get("fps", 0.0)))
        ai_fps = float(hud_meta.get("ai_fps", 0.0))
        zoom_v = float(hud_meta.get("zoom", 1.0))

        line1 = f"Pipeline:{pipeline_fps:4.1f} FPS | AI:{ai_fps:4.1f} FPS | {short_mode} | P:{int(hud_meta.get('n_people', 0))}"

        g_short_map = {"PEACE_SIGN": "PEACE2", "OPEN_PALM": "PALM", "TWO_PALMS": "2PALM"}
        hold_g = hud_meta.get("hold_gesture")
        if not hud_meta.get("semantic_enabled", True):
            hand_str = "OFF" if ow < 800 else "OFF (--no-semantic)"
        elif hold_g:
            elapsed_v = float(hud_meta.get("hold_elapsed", 0.0))
            target_v = float(hud_meta.get("hold_target", 3.0))
            g_disp = g_short_map.get(str(hold_g), str(hold_g)) if ow < 800 else str(hold_g)
            if hud_meta.get("hold_paused"):
                if ow < 800:
                    hand_str = f"PAUSE {g_disp} {elapsed_v:.1f}/{target_v:.1f}s"
                else:
                    hand_str = f"PAUSED {g_disp} {elapsed_v:.1f}/{target_v:.1f}s (buf {float(hud_meta.get('grace_rem', 0.0)):.1f}s)"
            else:
                hand_str = f"{g_disp} {elapsed_v:.1f}/{target_v:.1f}s"
        else:
            raw_g = str(hud_meta.get("gesture_raw", "NONE"))
            hand_str = g_short_map.get(raw_g, raw_g) if ow < 800 else raw_g

        line2 = (
            f"Model:{hud_meta.get('model', '')}({hud_meta.get('ai_res', '')}) | "
            f"Cam:{hud_meta.get('cam_res', '')} | Trk:{short_trk} | Hand:{hand_str} | Z:{zoom_v:.2f}x"
        )
        cv2.putText(vis, line1, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, f_scale_top, top_color, 1, cv2.LINE_AA)
        cv2.putText(vis, line2, (8, 37), cv2.FONT_HERSHEY_SIMPLEX, f_scale_sub, (205, 215, 225), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_hand_overlay(vis: np.ndarray, hud_meta: dict | None, tx, ty, sx: float, ow: int, oh: int) -> None:
        if not hud_meta:
            return
        hold_g = hud_meta.get("hold_gesture")
        hold_action = hud_meta.get("hold_action")
        hold_paused = bool(hud_meta.get("hold_paused", False))

        prog = float(hud_meta.get("hold_progress", 0.0))
        palm_center = hud_meta.get("palm_center")
        if hold_g and palm_center is not None and (prog > 0.0 or hold_paused):
            pcx, pcy = tx(float(palm_center[0])), ty(float(palm_center[1]))
            palm_px = float(hud_meta.get("palm_size", 60.0)) * sx
            rad = max(22, min(50, int(round(palm_px * 0.45))))
            owner_tid = hud_meta.get("owner_tid")
            ring_col = (
                (0, 215, 255)
                if hold_paused
                else (
                    (60, 255, 120)
                    if hold_action == "ENROLL_LOCK"
                    else ((235, 95, 255) if hold_action == "CAPTURE_PHOTO" else (40, 165, 255))
                )
            )
            cv2.circle(vis, (pcx, pcy), rad, (45, 45, 45), 4, cv2.LINE_AA)
            cv2.ellipse(vis, (pcx, pcy), (rad, rad), 0, -90, -90 + int(round(360.0 * prog)), ring_col, 4, cv2.LINE_AA)
            if hold_action == "ENROLL_LOCK":
                action_tag = f"LOCK ID:{owner_tid}" if owner_tid is not None else "LOCK SPEAKER"
            elif hold_action == "CAPTURE_PHOTO":
                action_tag = "CAPTURE PHOTO"
            else:
                action_tag = "GROUP MODE"
            g_lbl = "2-PALMS" if hold_g == "TWO_PALMS" else ("PEACE-2" if hold_g == "PEACE_SIGN" else "OPEN-PALM")
            elapsed_v = float(hud_meta.get("hold_elapsed", 0.0))
            target_v = float(hud_meta.get("hold_target", 3.0))
            if hold_paused:
                grace_rem = float(hud_meta.get("grace_rem", 0.0))
                pill = f"PAUSED {g_lbl} {elapsed_v:.1f}/{target_v:.1f}s (buf {grace_rem:.1f}s) -> {action_tag}"
            else:
                pill = f"HOLD {g_lbl} {elapsed_v:.1f}/{target_v:.1f}s -> {action_tag}"
            tw, th = cv2.getTextSize(pill, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0]
            bx1 = max(6, min(ow - tw - 16, pcx - tw // 2 - 6))
            by1 = max(52, pcy - rad - th - 16)
            cv2.rectangle(vis, (bx1, by1), (bx1 + tw + 12, by1 + th + 10), (14, 18, 24), -1)
            cv2.rectangle(vis, (bx1, by1), (bx1 + tw + 12, by1 + th + 10), ring_col, 1)
            cv2.putText(vis, pill, (bx1 + 6, by1 + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.48, ring_col, 1, cv2.LINE_AA)

        banner = hud_meta.get("banner_text", "")
        if banner and time.monotonic() < float(hud_meta.get("banner_until", 0.0)):
            tw, th = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)[0]
            bx1 = max(8, (ow - tw) // 2 - 12)
            by1 = max(56, oh - th - 28)
            cv2.rectangle(vis, (bx1, by1), (bx1 + tw + 24, by1 + th + 16), (12, 24, 34), -1)
            cv2.rectangle(vis, (bx1, by1), (bx1 + tw + 24, by1 + th + 16), (255, 235, 0), 2)
            cv2.putText(vis, banner, (bx1 + 12, by1 + th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 255, 255), 2, cv2.LINE_AA)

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
        hud_meta: dict | None = None,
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

        min_label_y = 62 if hud_meta is not None else 34
        cx1, cy1, cx2, cy2 = comfort_px
        cv2.rectangle(vis, (tx(cx1), ty(cy1)), (tx(cx2), ty(cy2)), (95, 95, 95), 1)
        cv2.drawMarker(vis, (tx(0.5 * (cx1 + cx2)), ty(0.5 * (cy1 + cy2))), (230, 230, 230), cv2.MARKER_CROSS, 16, 1)

        for box, _conf in detections:
            if _conf < 0.35:
                continue
            bx, by, bw, bh = box
            cv2.rectangle(vis, (tx(bx), ty(by)), (tx(bx + bw), ty(by + bh)), (255, 170, 0), 1)

        framing_mode = hud_meta.get("framing_mode", "group") if hud_meta else "group"
        locked_id = hud_meta.get("locked_id") if hud_meta else None
        reid_sim = float(hud_meta.get("reid_sim", 0.0)) if hud_meta else 0.0

        # In SPEAKER mode, show unlocked bystanders as thin muted gray boxes so multi-person status stays transparent
        if framing_mode == "speaker" and hud_meta:
            for tid, bx, sc, lost in hud_meta.get("active_boxes", []):
                if locked_id is not None and int(tid) == int(locked_id):
                    continue
                b1x, b1y, b2x, b2y = tx(bx[0]), ty(bx[1]), tx(bx[2]), ty(bx[3])
                cv2.rectangle(vis, (b1x, b1y), (b2x, b2y), (130, 135, 145), 1)
                cv2.putText(
                    vis, f"ID {tid} (idle) {sc:.2f}",
                    (max(4, b1x), max(min_label_y, b1y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 155, 165), 1, cv2.LINE_AA,
                )

        for trk in tracks:
            x1, y1, x2, y2, track_id, lost_or_occ, score = trk[:7]
            is_locked = (framing_mode == "speaker") and (locked_id is not None) and (int(track_id) == int(locked_id))
            if is_locked:
                color = (0, 165, 255) if lost_or_occ else (255, 235, 0)
                thick = 3
                lbl = f"LOCKED ID {track_id} ({'coast' if lost_or_occ else f'Sim:{reid_sim:.2f}'})"
            else:
                if framing_mode == "speaker":
                    continue
                color = (0, 165, 255) if lost_or_occ else (0, 235, 80)
                thick = 2
                lbl = f"ID {track_id} ({'coast' if lost_or_occ else 'trk'}) {score:.2f}"
            p1x, p1y, p2x, p2y = tx(x1), ty(y1), tx(x2), ty(y2)
            cv2.rectangle(vis, (p1x, p1y), (p2x, p2y), color, thick)
            cv2.putText(
                vis, lbl,
                (max(4, p1x), max(min_label_y, p1y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48 if is_locked else 0.45, color, 1, cv2.LINE_AA,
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
                vis, f"Group({len(dots_sorted)})",
                (hx + 10, max(min_label_y, hy - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 0), 1, cv2.LINE_AA,
            )

        MjpegStream._draw_hand_overlay(vis, hud_meta, tx, ty, sx, ow, oh)
        MjpegStream._draw_top_hud_bar(vis, ow, hud_text, hud_meta)
        return vis

    def start(self) -> None:
        self.http_thread.start()
        self.encoder_thread.start()

    def submit(self, packet: tuple, metrics: dict) -> None:
        with self.metrics_lock:
            self.metrics = metrics
        now = time.monotonic()
        if self.active_clients > 0:
            if now >= self._next_publish_t:
                self.render_slot.put(packet)
        elif (now - self.last_publish) >= max(0.5, self.min_publish_interval):
            self.render_slot.put(packet)

    def close(self) -> None:
        self.render_slot.close()
        with self.condition:
            self.condition.notify_all()
        self.server.shutdown()
        self.server.server_close()
        self.encoder_thread.join(timeout=2)
        self.http_thread.join(timeout=2)
