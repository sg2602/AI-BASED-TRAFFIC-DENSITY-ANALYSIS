import os
import cv2
import time
import serial
from collections import deque
from flask import Flask, render_template_string, Response, jsonify
from flask_socketio import SocketIO
from ultralytics import YOLO

# ----------------------------- CONFIGURATION -----------------------------
VIDEO_SEQUENCE = ["vid.mp4", "vid8.mp4", "vid9.mp4","vid7.mp4"]  # Add your video file paths here
SERIAL_PORT = os.getenv("SERIAL_PORT", "COM5")  # Example: COM5
BAUD_RATE = int(os.getenv("BAUD_RATE", "115200"))
USE_ESP32 = os.getenv("USE_ESP32", "1") == "1"


# Fixed density thresholds (weighted, smoothed count)
LOW_THRESH = float(os.getenv("LOW_THRESH", "8"))
MEDIUM_THRESH = float(os.getenv("MEDIUM_THRESH", "14"))

# Green times (seconds)
GREEN_TIMES = {"LOW": 8, "MEDIUM": 15, "HIGH": 25}
YELLOW_DURATION = int(os.getenv("YELLOW_DURATION", "4"))
RED_DURATION = int(os.getenv("RED_DURATION", "5"))

# 3-frame moving average
MAX_HISTORY = 3
ALLOWED_CLASSES = ["car", "bus", "truck", "motorcycle", "bicycle"]
VEHICLE_WEIGHTS = {
    "bus": 2.2,
    "truck": 2.0,
    "car": 1.0,
    "motorcycle": 0.6,
    "bicycle": 0.4,
}

# Performance tuning
FRAME_SKIP = int(os.getenv("FRAME_SKIP", "2"))      # process every 2nd frame
RESIZE_WIDTH = int(os.getenv("RESIZE_WIDTH", "640"))  # reduce resolution

# ----------------------------- INIT -----------------------------
app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

print("Loading YOLO model...")
model = YOLO("yolov8n.pt")

# Serial status globals
esp32_status = "DISABLED"
last_serial_command = "None"
last_serial_retry = 0.0
SERIAL_RETRY_INTERVAL = 3.0

# Serial connection (ESP32) - optional
ser = None
if not USE_ESP32:
    print("ESP32 disabled. Running in dashboard-only mode.")

# Global state
state = "RED"
timer_start = time.time()
current_green_duration = 0
density_label = "LOW"
count_history = deque(maxlen=MAX_HISTORY)
smoothed_count = 0
persistent_total = 0
frame_counter = 0
last_vehicle_count = 0
decision_reason = "Waiting for enough frames to estimate density."
display_density_label = "LOW"
display_decision_reason = "Waiting for traffic measurements..."
manual_mode = False
manual_timer_start = 0
previous_state = ""

# ----------------------------- HELPER FUNCTIONS -----------------------------
def try_connect_esp32(force=False):
    global ser, esp32_status, last_serial_retry, last_serial_command
    if not USE_ESP32:
        return False

    now = time.time()
    if not force and (now - last_serial_retry) < SERIAL_RETRY_INTERVAL:
        return bool(ser and ser.is_open)

    last_serial_retry = now
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        time.sleep(1.5)
        ser.write(b"RED\n")
        last_serial_command = "RED"
        esp32_status = f"CONNECTED ({SERIAL_PORT} @ {BAUD_RATE})"
        print(f"[SERIAL] Connected to ESP32 on {SERIAL_PORT}")
        return True
    except Exception as e:
        ser = None
        esp32_status = f"ERROR ({e})"
        print(f"[SERIAL] Connect failed: {e}")
        return False


if USE_ESP32:
    try_connect_esp32(force=True)


def send_to_esp32(cmd):
    global last_serial_command, esp32_status
    if USE_ESP32 and not (ser and ser.is_open):
        try_connect_esp32()

    if USE_ESP32 and ser and ser.is_open:
        ser.write(f"{cmd}\n".encode())
        last_serial_command = cmd
        esp32_status = f"CONNECTED ({SERIAL_PORT} @ {BAUD_RATE})"
        print(f"ESP32 << {cmd}")
        try:
            ack = ser.readline().decode(errors="ignore").strip()
            if ack:
                print(f"ESP32 >> {ack}")
        except Exception:
            pass
    elif USE_ESP32:
        esp32_status = "NOT CONNECTED"
        print(f"ESP32 << {cmd} (skipped; serial unavailable)")

def get_density_and_time(cnt):
    if cnt >= MEDIUM_THRESH:
        return "HIGH", GREEN_TIMES["HIGH"]
    elif cnt >= LOW_THRESH:
        return "MEDIUM", GREEN_TIMES["MEDIUM"]
    else:
        return "LOW", GREEN_TIMES["LOW"]

# ----------------------------- VIDEO STREAM GENERATOR -----------------------------
def generate_frames():
    global state, timer_start, current_green_duration, density_label
    global count_history, smoothed_count, persistent_total, frame_counter, last_vehicle_count
    global decision_reason, display_density_label, display_decision_reason, manual_mode, manual_timer_start, previous_state

    # Preload all video capture objects to eliminate I/O lag during transitions
    video_index = 0
    caps = []
    for v in VIDEO_SEQUENCE:
        c = cv2.VideoCapture(v)
        if not c.isOpened():
            print(f"Error opening video {v}")
        caps.append(c)

    if not caps or all(not c.isOpened() for c in caps):
        print("Error opening all videos")
        return

    cap = caps[video_index]

    # Get original FPS for time‑based frame skipping
    orig_fps = cap.get(cv2.CAP_PROP_FPS)
    if orig_fps <= 0:
        orig_fps = 30
    frame_delay = 1.0 / orig_fps

    send_to_esp32("RED")

    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret:
            # Video ended: reset current video to frame 0 and switch to the next capture object instantly
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            video_index = (video_index + 1) % len(caps)
            cap = caps[video_index]
            
            orig_fps = cap.get(cv2.CAP_PROP_FPS)
            if orig_fps <= 0:
                orig_fps = 30
            frame_delay = 1.0 / orig_fps
            continue

        frame_counter += 1
        # Skip frames to speed up
        if frame_counter % FRAME_SKIP != 0:
            # Still need to control frame rate to avoid sending too fast
            elapsed = time.time() - start_time
            if elapsed < frame_delay:
                time.sleep(frame_delay - elapsed)
            continue

        # Resize frame for faster processing
        h, w = frame.shape[:2]
        new_w = RESIZE_WIDTH
        new_h = int(h * (new_w / w))
        frame = cv2.resize(frame, (new_w, new_h))

        # YOLO detection
        results = model(frame, verbose=False, conf=0.4)
        detections = results[0].boxes

        # Count weighted vehicles (bus/truck contribute more than car; bicycle less)
        vehicle_count = 0
        weighted_count = 0.0
        class_counts = {k: 0 for k in ALLOWED_CLASSES}
        for box in detections:
            cls = int(box.cls[0])
            name = model.names[cls]
            if name in ALLOWED_CLASSES:
                vehicle_count += 1
                class_counts[name] += 1
                weighted_count += VEHICLE_WEIGHTS[name]

        # Approximate unique flow: only add positive increments against previous frame.
        increment = max(0, vehicle_count - last_vehicle_count)
        persistent_total += increment
        last_vehicle_count = vehicle_count

        # Smoothing
        count_history.append(weighted_count)
        smoothed_count = sum(count_history) / len(count_history)

        if frame_counter % (FRAME_SKIP * 5) == 0:
            print(
                "[DENSITY] "
                f"raw_count={vehicle_count} "
                f"weighted={weighted_count:.2f} "
                f"smoothed3={smoothed_count:.2f} "
                f"classes={class_counts} "
                f"thresholds(low={LOW_THRESH:.1f}, medium={MEDIUM_THRESH:.1f})"
            )

        # State machine (using smoothed count)
        now = time.time()
        
        if manual_mode:
            if (now - manual_timer_start) >= 10:
                print("[TRANSITION] MANUAL -> RED | reason=override_timer_completed")
                manual_mode = False
                send_to_esp32("RED")
                state = "RED"
                timer_start = now
        else:
            if state == "RED":
                if (now - timer_start) >= RED_DURATION:
                    density_label, green_time = get_density_and_time(smoothed_count)
                    current_green_duration = green_time
                    send_to_esp32(f"GREEN:{current_green_duration}")
                    state = "GREEN"
                    timer_start = now
                    display_density_label = density_label
                    display_decision_reason = (
                        f"Decision locked for this cycle: density={density_label}, "
                        f"so GREEN={current_green_duration}s "
                        f"(weighted smoothed3={smoothed_count:.2f}, "
                        f"LOW<{LOW_THRESH:.1f}, MEDIUM<{MEDIUM_THRESH:.1f}, HIGH>={MEDIUM_THRESH:.1f})."
                    )
                    print(
                        "[TRANSITION] RED -> GREEN | "
                        f"density={density_label} | "
                        f"raw={vehicle_count} weighted={weighted_count:.2f} smoothed3={smoothed_count:.2f} | "
                        f"thresholds(low={LOW_THRESH:.1f}, medium={MEDIUM_THRESH:.1f}) | "
                        f"green={current_green_duration}s"
                    )
            elif state == "GREEN":
                if (now - timer_start) >= current_green_duration:
                    send_to_esp32("YELLOW")
                    state = "YELLOW"
                    timer_start = now
                    print("[TRANSITION] GREEN -> YELLOW | reason=green_timer_completed")
            elif state == "YELLOW":
                if (now - timer_start) >= YELLOW_DURATION:
                    send_to_esp32("RED")
                    state = "RED"
                    timer_start = now
                    print("[TRANSITION] YELLOW -> RED | reason=safety_transition_completed")

        if manual_mode:
            decision_reason = "MANUAL OVERRIDE ACTIVE - Emergency force green for 10s!"
            display_decision_reason = decision_reason
        else:
            if state == "GREEN":
                decision_reason = (
                    f"Green is active for {current_green_duration}s because density is {density_label} "
                    f"(weighted smoothed3={smoothed_count:.2f}, low<{LOW_THRESH:.1f}, "
                    f"medium={LOW_THRESH:.1f}-{MEDIUM_THRESH - 0.01:.1f}, high>={MEDIUM_THRESH:.1f})."
                )
            elif state == "YELLOW":
                decision_reason = (
                    "Yellow is fixed for 4s as a safety transition before RED."
                )
            else:
                decision_reason = (
                    "Red is fixed for 5s. System keeps updating weighted smoothed3 continuously for the next cycle decision."
                )

        # Keep display values frozen during GREEN/YELLOW, live preview only during RED.
        if state == "RED":
            preview_density, preview_green = get_density_and_time(smoothed_count)
            display_density_label = preview_density
            display_decision_reason = (
                f"Sampling in RED (5s). If RED ended now, next GREEN would be {preview_green}s "
                f"because preview density={preview_density} "
                f"(weighted smoothed3={smoothed_count:.2f})."
            )

        # Annotate frame (for dashboard)
        annotated = results[0].plot()
        cv2.putText(annotated, f"State: {state}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(annotated, f"Vehicles (smoothed): {smoothed_count:.1f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Encode as JPEG
        ret, buffer = cv2.imencode('.jpg', annotated)
        if not ret:
            continue

        # Send to web browser
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

        # Emit real‑time data to dashboard (SocketIO)
        socketio.emit('update', {
            'smoothed_count': round(smoothed_count, 1),
            'state': state,
            'density_label': display_density_label,
            'persistent_total': persistent_total,
            'esp32_enabled': USE_ESP32,
            'low_thresh': round(LOW_THRESH, 1),
            'medium_thresh': round(MEDIUM_THRESH, 1),
            'decision_reason': display_decision_reason,
            'esp32_status': esp32_status,
            'last_serial_command': last_serial_command,
            'green_time_left': max(0, 10 - (now - manual_timer_start)) if manual_mode else (max(0, current_green_duration - (now - timer_start)) if state == "GREEN" else 0),
            'yellow_time_left': max(0, YELLOW_DURATION - (now - timer_start)) if state == "YELLOW" else 0,
            'red_time_left': max(0, RED_DURATION - (now - timer_start)) if state == "RED" else 0,
            'class_counts': class_counts
        })

        # Frame rate control (original video speed)
        elapsed = time.time() - start_time
        if elapsed < frame_delay:
            time.sleep(frame_delay - elapsed)

    cap.release()

# ----------------------------- FLASK ROUTES -----------------------------
@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/current_data')
def current_data():
    return jsonify({
        'smoothed_count': smoothed_count,
        'state': state,
        'density_label': display_density_label,
        'persistent_total': persistent_total,
        'esp32_enabled': USE_ESP32,
        'low_thresh': LOW_THRESH,
        'medium_thresh': MEDIUM_THRESH,
        'decision_reason': display_decision_reason,
        'esp32_status': esp32_status,
        'last_serial_command': last_serial_command
    })

@socketio.on('manual_override')
def handle_manual_override():
    global manual_mode, manual_timer_start, previous_state, state, current_green_duration
    print("[MANUAL OVERRIDE] Triggered from dashboard.")
    previous_state = state
    manual_mode = True
    state = "GREEN"
    current_green_duration = 10
    manual_timer_start = time.time()
    send_to_esp32("GREEN:10")

# ----------------------------- HTML DASHBOARD (Chart.js) -----------------------------
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Traffic Control Dashboard</title>
    <script src="https://cdn.socket.io/4.5.0/socket.io.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-base: #06090f;
            --bg-card: rgba(18, 22, 29, 0.65);
            --border-glow: rgba(255, 255, 255, 0.08);
            --accent: #00d2ff;
            --accent-glow: rgba(0, 210, 255, 0.4);
            --text-main: #f8fafc;
            --text-mutated: #94a3b8;
            
            --red-light: #ff2a55;
            --red-glow: rgba(255, 42, 85, 0.5);
            --yellow-light: #ffb800;
            --yellow-glow: rgba(255, 184, 0, 0.5);
            --green-light: #00f260;
            --green-glow: rgba(0, 242, 96, 0.5);
        }

        body { 
            font-family: 'Inter', -apple-system, sans-serif; 
            background: var(--bg-base); 
            background-image: 
                radial-gradient(circle at 15% 10%, rgba(0, 210, 255, 0.06), transparent 350px), 
                radial-gradient(circle at 85% 90%, rgba(0, 242, 96, 0.04), transparent 450px),
                radial-gradient(circle at 50% 50%, rgba(255, 42, 85, 0.02), transparent 600px);
            color: var(--text-main); 
            margin: 0; 
            padding: 2.5rem; 
            min-height: 100vh;
            box-sizing: border-box;
            line-height: 1.6;
        }

        h1 { 
            text-align: center; 
            font-size: 2.6rem;
            font-weight: 800;
            background: linear-gradient(135deg, #ffffff 0%, #a5b4fc 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-top: 0;
            margin-bottom: 2.5rem;
            letter-spacing: -0.03em;
            text-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }

        .dashboard-container { 
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 28px;
            max-width: 1440px;
            margin: 0 auto;
        }

        @media (max-width: 1024px) {
            .dashboard-container { grid-template-columns: 1fr; }
        }

        .card { 
            background: var(--bg-card); 
            backdrop-filter: blur(24px) saturate(150%);
            -webkit-backdrop-filter: blur(24px) saturate(150%);
            border: 1px solid var(--border-glow);
            border-radius: 24px; 
            padding: 28px; 
            box-shadow: 0 16px 40px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255,255,255,0.05);
            transition: transform 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275), box-shadow 0.4s ease, border-color 0.4s ease;
            position: relative;
            overflow: visible;
        }
        
        .card::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0; height: 100%;
            background: linear-gradient(180deg, rgba(255,255,255,0.03) 0%, transparent 100%);
            border-radius: 24px;
            pointer-events: none;
        }

        .card:hover {
            transform: translateY(-4px);
            box-shadow: 0 24px 60px rgba(0, 0, 0, 0.5), 0 0 20px rgba(0, 210, 255, 0.1);
            border-color: rgba(255, 255, 255, 0.15);
        }

        .video-wrapper {
            position: relative;
            width: 100%;
            border-radius: 16px;
            overflow: hidden;
            box-shadow: 0 10px 30px rgba(0,0,0,0.6), 0 0 0 1px rgba(255,255,255,0.08);
            background: #000;
        }

        .video-wrapper::after {
            content: "• LIVE SIGNAL";
            position: absolute;
            top: 20px;
            right: 20px;
            background: rgba(255, 42, 85, 0.85);
            color: #fff;
            padding: 6px 14px;
            border-radius: 8px;
            font-size: 0.75rem;
            font-weight: 800;
            letter-spacing: 0.05em;
            backdrop-filter: blur(8px);
            box-shadow: 0 4px 15px rgba(255, 42, 85, 0.4);
            animation: pulse-live 2.5s infinite ease-in-out;
        }

        @keyframes pulse-live {
            0% { box-shadow: 0 0 0 0 rgba(255, 42, 85, 0.6); }
            50% { box-shadow: 0 0 0 12px rgba(255, 42, 85, 0); }
            100% { box-shadow: 0 0 0 0 rgba(255, 42, 85, 0); }
        }

        .video-feed { 
            width: 100%; 
            display: block;
            object-fit: cover;
            border-radius: 16px;
        }

        .chart-container { 
            margin-top: 32px; 
            height: 300px; 
            position: relative;
        }

        .stats-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 20px;
        }

        .stat-box { 
            background: linear-gradient(145deg, rgba(255,255,255,0.03), rgba(255,255,255,0.01));
            border: 1px solid rgba(255,255,255,0.06);
            padding: 20px 24px; 
            border-radius: 20px; 
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.02);
            transition: all 0.3s ease;
        }

        .stat-box:hover {
            background: linear-gradient(145deg, rgba(255,255,255,0.05), rgba(255,255,255,0.02));
            border-color: rgba(255,255,255,0.1);
        }

        .stat-header {
            font-size: 0.8rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--text-mutated);
            font-weight: 700;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
        }

        .stat-value { 
            font-size: 2.8rem; 
            font-weight: 800; 
            color: #fff;
            margin: 4px 0;
            line-height: 1;
            letter-spacing: -0.02em;
            text-shadow: 0 2px 10px rgba(0,0,0,0.3);
        }

        .state-container {
            display: flex;
            align-items: center;
            justify-content: center;
            margin-top: 16px;
            margin-bottom: 8px;
        }

        .state-badge { 
            font-size: 1.6rem; 
            font-weight: 800;
            padding: 14px 36px; 
            border-radius: 16px; 
            text-align: center;
            text-shadow: 0 2px 4px rgba(0,0,0,0.3);
            transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275);
            display: inline-block;
            width: 100%;
            letter-spacing: 0.08em;
            position: relative;
            overflow: hidden;
        }

        .state-badge::before {
            content: '';
            position: absolute;
            top: -50%; left: -50%; width: 200%; height: 200%;
            background: radial-gradient(circle, rgba(255,255,255,0.2) 0%, transparent 60%);
            opacity: 0;
            transition: opacity 0.3s;
        }
        .state-badge:hover::before { opacity: 1; }

        .RED { 
            background: linear-gradient(135deg, #ff4d6d, var(--red-light)); 
            color: #fff;
            box-shadow: 0 8px 24px var(--red-glow), inset 0 2px 0 rgba(255,255,255,0.2); 
            border: 1px solid #ff758f;
        }
        .GREEN { 
            background: linear-gradient(135deg, #20bf55, var(--green-light)); 
            color: #fff;
            box-shadow: 0 8px 24px var(--green-glow), inset 0 2px 0 rgba(255,255,255,0.2); 
            border: 1px solid #7fed9f;
        }
        .YELLOW { 
            background: linear-gradient(135deg, #fbc531, var(--yellow-light)); 
            color: #2f3640;
            text-shadow: none;
            box-shadow: 0 8px 24px var(--yellow-glow), inset 0 2px 0 rgba(255,255,255,0.4); 
            border: 1px solid #fce38a;
        }

        .explain-box {
            background: linear-gradient(145deg, rgba(0, 210, 255, 0.08), rgba(0, 210, 255, 0.02));
            border-left: 4px solid var(--accent);
            padding: 18px 20px;
            border-radius: 0 16px 16px 0;
            margin-top: 12px;
            box-shadow: 0 4px 15px rgba(0,0,0,0.2);
        }

        .explain-box .stat-header {
            color: var(--accent);
            margin-bottom: 6px;
        }

        #decisionReason {
            font-size: 0.95rem;
            color: #cbd5e1;
            font-weight: 500;
        }

        .meta-info {
            display: flex;
            flex-direction: column;
            gap: 8px;
            font-size: 0.9rem;
            margin-top: 12px;
            color: var(--text-mutated);
        }

        .meta-info span {
            display: flex;
            align-items: center;
            padding: 8px 12px;
            background: #0f1115;
            border-radius: 10px;
            border: 1px solid rgba(255,255,255,0.05);
            box-shadow: inset 0 2px 4px rgba(0,0,0,0.2);
        }
        
        .meta-info span strong {
            margin-left: auto !important;
            font-weight: 700;
            color: #fff;
            letter-spacing: 0.05em;
        }

        .status-indicator {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            margin-right: 10px;
            position: relative;
        }
        
        .status-indicator::after {
            content: '';
            position: absolute;
            top: -4px; left: -4px; right: -4px; bottom: -4px;
            border-radius: 50%;
            border: 1px solid currentColor;
            opacity: 0.5;
            animation: pulse-ring 2s cubic-bezier(0.215, 0.61, 0.355, 1) infinite;
        }

        @keyframes pulse-ring {
            0% { transform: scale(0.8); opacity: 0.5; }
            100% { transform: scale(2); opacity: 0; }
        }
        
        .status-ok { background: var(--green-light); color: var(--green-light); box-shadow: 0 0 10px var(--green-glow); }
        .status-err { background: var(--red-light); color: var(--red-light); box-shadow: 0 0 10px var(--red-glow); }

        .traffic-light-container {
            display: flex;
            align-items: center;
            justify-content: center;
            margin-top: 16px;
            margin-bottom: 12px;
        }
        
        .tl-body {
            background: linear-gradient(180deg, #2d3436 0%, #171a21 100%);
            padding: 12px;
            border-radius: 24px;
            display: inline-flex;
            gap: 12px;
            box-shadow: inset 0 2px 0 rgba(255,255,255,0.1), 0 10px 20px rgba(0,0,0,0.6);
            border: 1px solid #111;
        }
        
        .tl-circle {
            width: 32px;
            height: 32px;
            border-radius: 50%;
            background: #0a0b0e;
            opacity: 0.4;
            transition: all 0.3s ease;
            box-shadow: inset 0 2px 6px rgba(0,0,0,0.9), 0 1px 0 rgba(255,255,255,0.1);
        }
        
        .tl-circle.active.red {
            background: radial-gradient(circle at 35% 35%, #ff7675, var(--red-light));
            box-shadow: 0 0 24px var(--red-glow), inset 0 -2px 6px rgba(0,0,0,0.4);
            opacity: 1;
        }
        .tl-circle.active.yellow {
            background: radial-gradient(circle at 35% 35%, #ffeaa7, var(--yellow-light));
            box-shadow: 0 0 24px var(--yellow-glow), inset 0 -2px 6px rgba(0,0,0,0.4);
            opacity: 1;
        }
        .tl-circle.active.green {
            background: radial-gradient(circle at 35% 35%, #55efc4, var(--green-light));
            box-shadow: 0 0 24px var(--green-glow), inset 0 -2px 6px rgba(0,0,0,0.4);
            opacity: 1;
        }

        /* Modern Emergency Button */
        #btnOverride {
            margin-top: 20px; 
            padding: 16px; 
            width: 100%; 
            border-radius: 14px; 
            border: 1px solid rgba(255,255,255,0.2); 
            background: linear-gradient(135deg, #ff2a55, #ff4d6d);
            color: white; 
            font-family: 'Inter', sans-serif;
            font-size: 1.05rem;
            font-weight: 800; 
            letter-spacing: 0.08em;
            cursor: pointer; 
            transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
            box-shadow: 0 8px 24px rgba(255, 42, 85, 0.4), inset 0 2px 0 rgba(255,255,255,0.3);
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 12px;
            text-transform: uppercase;
        }

        #btnOverride:hover {
            transform: translateY(-2px);
            box-shadow: 0 12px 32px rgba(255, 42, 85, 0.6), inset 0 2px 0 rgba(255,255,255,0.4);
            background: linear-gradient(135deg, #ff4d6d, #ff2a55);
        }

        #btnOverride:active {
            transform: translateY(2px);
            box-shadow: 0 2px 8px rgba(255, 42, 85, 0.4), inset 0 4px 8px rgba(0,0,0,0.2);
        }

        footer { 
            text-align: center; 
            margin-top: 48px; 
            font-size: 0.85rem; 
            color: var(--text-mutated); 
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 16px;
            font-weight: 500;
        }
        
        footer::before, footer::after {
            content: "";
            height: 1px;
            background: linear-gradient(to right, transparent, rgba(255,255,255,0.15), transparent);
            flex-grow: 1;
            max-width: 250px;
        }
    </style>
</head>
<body>
    <h1>AI Traffic Density Control System</h1>
    <div class="dashboard-container">
        <!-- Main Video & Chart Area -->
        <div class="card" style="display: flex; flex-direction: column;">
            <div class="video-wrapper">
                <img class="video-feed" src="/video_feed" alt="Live Traffic Feed">
            </div>
            <div class="chart-container">
                <canvas id="trendChart"></canvas>
            </div>
        </div>

        <!-- Sidebar Stats Grid -->
        <div class="stats-grid">
            <!-- Signal State -->
            <div class="card stat-box" style="padding: 24px;">
                <div class="stat-header" style="text-align:center;">Current Signal Phase</div>
                <div class="traffic-light-container">
                    <div class="tl-body">
                        <div class="tl-circle red" id="tlRed"></div>
                        <div class="tl-circle yellow" id="tlYellow"></div>
                        <div class="tl-circle green" id="tlGreen"></div>
                    </div>
                </div>
                <div class="state-container">
                    <div class="state-badge" id="stateLabel">---</div>
                </div>
                <div style="text-align:center; margin-top: 12px; font-size: 1.1rem; font-weight: 500; color: #fff;" id="timerDisplay">
                    --
                </div>
            </div>

            <!-- Vehicle Counts -->
            <div class="card stat-box">
                <div class="stat-header">Traffic Density</div>
                <div style="display: flex; justify-content: space-between; align-items: baseline;">
                    <div class="stat-value" id="smoothedCount">0</div>
                    <div style="font-size: 1.2rem; font-weight: 600; color: var(--accent);" id="densityLabel">--</div>
                </div>
                <!-- Composition Donut Chart -->
                <div style="height: 140px; width: 100%; margin-top: 10px; margin-bottom: 20px; position: relative;">
                    <canvas id="compositionChart"></canvas>
                </div>
                <div class="meta-info">
                    <span id="thresholdLabel" style="font-size: 0.8rem; opacity: 0.8;">Thresholds: --</span>
                    <span>Total Vol: <strong id="persistentTotal" style="margin-left:4px; color:#fff;">0</strong></span>
                </div>
            </div>

            <!-- Controller Info -->
            <div class="card stat-box">
                <div class="stat-header">System Status</div>
                <div class="meta-info" style="margin-top: 0;">
                    <span>Mode: <strong id="modeDisplay" style="color:#fff; margin-left:4px;">Dashboard-only</strong></span>
                    <span style="display: flex; align-items: center;">
                        Link: 
                        <div class="status-indicator status-err" id="esp32Dot" style="margin-left: 8px;"></div>
                        <strong id="esp32Status" style="color:#fff;">DISABLED</strong>
                    </span>
                    <span><strong id="esp32Command" style="color:#fff;">Last cmd: None</strong></span>
                </div>
                <!-- MANUAL OVERRIDE BUTTON -->
                <button id="btnOverride" style="margin-top: 15px; padding: 10px; width: 100%; border-radius: 8px; border: none; background: #e74c3c; color: white; font-weight: bold; cursor: pointer; transition: 0.3s; box-shadow: 0 4px 15px rgba(231, 76, 60, 0.4);">
                    🚨 Emergency Green (10s)
                </button>
            </div>

            <!-- Logic / Reason -->
            <div class="explain-box">
                <div class="stat-header">Decision Logic</div>
                <div id="decisionReason">Waiting for traffic measurements to initialize system logic...</div>
            </div>
        </div>
    </div>
    
    <footer>Powered by YOLOv8 Vision & Adaptive Thresholds</footer>

    <script>
        const socket = io();
        let chart;
        let compChart;

        // Custom chart plugin for glow effect
        const neonGlowPlugin = {
            id: 'neonGlow',
            beforeDatasetsDraw: (chart) => {
                const ctx = chart.ctx;
                ctx.save();
                ctx.shadowColor = 'rgba(52, 152, 219, 0.5)';
                ctx.shadowBlur = 10;
                ctx.shadowOffsetX = 0;
                ctx.shadowOffsetY = 0;
            },
            afterDatasetsDraw: (chart) => {
                chart.ctx.restore();
            }
        };

        function initChart() {
            const ctx = document.getElementById('trendChart').getContext('2d');
            Chart.defaults.color = 'rgba(255, 255, 255, 0.5)';
            Chart.defaults.font.family = "'Inter', sans-serif";
            
            chart = new Chart(ctx, {
                type: 'line',
                data: { 
                    labels: [], 
                    datasets: [{ 
                        label: 'Weighted Vehicles', 
                        data: [], 
                        borderColor: '#3498db', 
                        backgroundColor: 'rgba(52, 152, 219, 0.1)',
                        borderWidth: 3,
                        pointBackgroundColor: '#fff',
                        pointBorderColor: '#3498db',
                        pointBorderWidth: 2,
                        pointRadius: 3,
                        pointHoverRadius: 6,
                        fill: true,
                        tension: 0.4
                    }] 
                },
                options: { 
                    responsive: true, 
                    maintainAspectRatio: false, 
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            backgroundColor: 'rgba(15, 23, 30, 0.9)',
                            titleFont: { family: 'Inter', size: 13 },
                            bodyFont: { family: 'Inter', size: 14, weight: 'bold' },
                            padding: 12,
                            cornerRadius: 8,
                            displayColors: false
                        }
                    },
                    scales: { 
                        y: { 
                            beginAtZero: true,
                            grid: { color: 'rgba(255, 255, 255, 0.05)', drawBorder: false },
                            border: { display: false }
                        },
                        x: {
                            grid: { display: false, drawBorder: false },
                            border: { display: false },
                            ticks: { maxTicksLimit: 8 }
                        }
                    },
                    interaction: {
                        intersect: false,
                        mode: 'index',
                    },
                },
                plugins: [neonGlowPlugin]
            });

            // Initialize Composition Chart (Donut)
            const compCtx = document.getElementById('compositionChart').getContext('2d');
            compChart = new Chart(compCtx, {
                type: 'doughnut',
                data: {
                    labels: ['Car', 'Bus', 'Truck', 'Motorcycle', 'Bicycle'],
                    datasets: [{
                        data: [0, 0, 0, 0, 0],
                        backgroundColor: [
                            'rgba(52, 152, 219, 0.8)',   // Car
                            'rgba(155, 89, 182, 0.8)',   // Bus
                            'rgba(230, 126, 34, 0.8)',   // Truck
                            'rgba(46, 204, 113, 0.8)',   // Motorcycle
                            'rgba(241, 196, 15, 0.8)'    // Bicycle
                        ],
                        borderWidth: 0
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    cutout: '75%',
                    plugins: {
                        legend: { 
                            display: true,
                            position: 'right',
                            labels: {
                                color: '#d1d5db',
                                font: { family: 'Inter', size: 10 },
                                boxWidth: 10,
                                padding: 8
                            }
                        },
                        tooltip: {
                            backgroundColor: 'rgba(15, 23, 30, 0.9)',
                            titleFont: { family: 'Inter', size: 12 },
                            bodyFont: { family: 'Inter', size: 12 },
                            displayColors: true
                        }
                    }
                }
            });
        }

        socket.on('update', (data) => {
            // Update Stats
            // Sometimes python sends integer depending on python logic, .toFixed deals with numbers
            document.getElementById('smoothedCount').innerText = Number(data.smoothed_count).toFixed(1);
            
            // Update State Badge
            const stateLabel = document.getElementById('stateLabel');
            stateLabel.innerText = data.state;
            stateLabel.className = `state-badge ${data.state}`;
            
            // Update Real-time Traffic Light
            document.getElementById('tlRed').className = 'tl-circle red' + (data.state === 'RED' ? ' active' : '');
            document.getElementById('tlYellow').className = 'tl-circle yellow' + (data.state === 'YELLOW' ? ' active' : '');
            document.getElementById('tlGreen').className = 'tl-circle green' + (data.state === 'GREEN' ? ' active' : '');
            
            // Update other info
            document.getElementById('densityLabel').innerText = data.density_label;
            document.getElementById('thresholdLabel').innerText = 
                `Low < ${data.low_thresh} | Med ${data.low_thresh}-${(data.medium_thresh - 0.1).toFixed(1)} | High >= ${data.medium_thresh}`;
            
            document.getElementById('persistentTotal').innerText = data.persistent_total;
            document.getElementById('modeDisplay').innerText = data.esp32_enabled ? 'ESP32 Active' : 'Dashboard-only';
            
            // ESP32 Status parsing
            const statusStr = String(data.esp32_status).toLowerCase();
            const isConnected = statusStr.includes("connected");
            document.getElementById('esp32Status').innerText = data.esp32_status;
            document.getElementById('esp32Dot').className = isConnected ? 'status-indicator status-ok' : 'status-indicator status-err';
            
            document.getElementById('esp32Command').innerText = `Cmd: ${data.last_serial_command}`;
            document.getElementById('decisionReason').innerText = data.decision_reason;

            // Timer Logic
            let timerText = '';
            if (data.state === 'GREEN') {
                timerText = `🟢  ${Number(data.green_time_left).toFixed(0)}s remaining`;
                document.getElementById('timerDisplay').style.color = 'var(--green-light)';
            }
            else if (data.state === 'YELLOW') {
                timerText = `🟡  ${Number(data.yellow_time_left).toFixed(0)}s remaining`;
                document.getElementById('timerDisplay').style.color = 'var(--yellow-light)';
            }
            else if (data.state === 'RED') {
                timerText = `🔴  ${Number(data.red_time_left).toFixed(0)}s remaining`;
                document.getElementById('timerDisplay').style.color = 'var(--red-light)';
            }
            document.getElementById('timerDisplay').innerText = timerText;

            // Update Chart
            if (!chart) initChart();
            
            // Update Composition Chart
            if (data.class_counts && compChart) {
                compChart.data.datasets[0].data = [
                    data.class_counts['car'] || 0,
                    data.class_counts['bus'] || 0,
                    data.class_counts['truck'] || 0,
                    data.class_counts['motorcycle'] || 0,
                    data.class_counts['bicycle'] || 0
                ];
                compChart.update();
            }
            const now = new Date();
            const timeString = now.getHours().toString().padStart(2, '0') + ':' + 
                               now.getMinutes().toString().padStart(2, '0') + ':' + 
                               now.getSeconds().toString().padStart(2, '0');
                               
            if (chart.data.labels.length > 40) {
                chart.data.labels.shift();
                chart.data.datasets[0].data.shift();
            }
            chart.data.labels.push(timeString);
            chart.data.datasets[0].data.push(data.smoothed_count);
            chart.update();
        });
        
        // Setup initial chart
        initChart();

        // Manual Override Listener
        document.getElementById('btnOverride').addEventListener('click', () => {
            socket.emit('manual_override');
        });
    </script>
</body>
</html>
"""

# ----------------------------- RUN -----------------------------
if __name__ == '__main__':
    print("Dashboard: http://127.0.0.1:5000")
    socketio.run(app, host='127.0.0.1', port=5000, debug=True, use_reloader=False)