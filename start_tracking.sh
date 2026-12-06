#!/usr/bin/env bash
# ============================================================================
#  YOLO26 RPi5 Active Tracking - full pipeline launcher
#  Usage:
#    ./start_tracking.sh            -> restart in background (log: run.log)
#    ./start_tracking.sh fg         -> run in foreground (Ctrl+C to stop)
#    ./start_tracking.sh stop       -> stop the running pipeline
#  Override any setting inline, e.g.:  FPS=30 FOV=wide ./start_tracking.sh
# ============================================================================

# ---------------- EDIT SETTINGS HERE ----------------
FPS="${FPS:-40}"                 # Max camera + tracking FPS (natural: up to ~120, wide: max 56)
STREAM_FPS="${STREAM_FPS:-24}"   # Max FPS of the web MJPEG stream (lower = cooler CPU)
FOV="${FOV:-natural}"            # natural (~80 deg) | wide (~120 deg); also switchable in web UI
MODEL="${MODEL:-model_occ_320x576}"
TILT_SIGN="${TILT_SIGN:-1}"
PORT="${PORT:-8080}"
EXTRA_ARGS="${EXTRA_ARGS:-}"     # e.g. "--hide-boxes --no-auto-zoom --max-zoom 1.3"
# ----------------------------------------------------

DIR=/home/pi/speaker_tracking
PY=/home/pi/ai_env/bin/python
cd "$DIR" || exit 1

stop_pipeline() {
    if pgrep -f "$DIR/run_tracking.py" >/dev/null 2>&1; then
        echo "Stopping pipeline (returning servo to idle)..."
        pkill -INT -f "$DIR/run_tracking.py" 2>/dev/null || true
        for _ in $(seq 1 20); do
            pgrep -f "$DIR/run_tracking.py" >/dev/null || break
            sleep 0.5
        done
        pkill -9 -f "$DIR/run_tracking.py" 2>/dev/null || true
    fi
}

CMD=("$PY" -u "$DIR/run_tracking.py"
     --model "$DIR/$MODEL"
     --enable-servo --stream --stream-port "$PORT"
     --tilt-sign "$TILT_SIGN"
     --fps "$FPS" --stream-fps "$STREAM_FPS"
     --fov-mode "$FOV")
# shellcheck disable=SC2206
CMD+=($EXTRA_ARGS)

case "${1:-bg}" in
    stop)
        stop_pipeline; echo "Stopped."; exit 0 ;;
    fg)
        stop_pipeline
        echo "Running: ${CMD[*]}"
        exec "${CMD[@]}" ;;
    *)
        stop_pipeline
        nohup "${CMD[@]}" > "$DIR/run.log" 2>&1 < /dev/null &
        echo $! > "$DIR/run.pid"
        echo "Started PID $(cat "$DIR/run.pid")  ->  http://$(hostname -I | awk '{print $1}'):$PORT/"
        echo "Log: tail -f $DIR/run.log" ;;
esac
