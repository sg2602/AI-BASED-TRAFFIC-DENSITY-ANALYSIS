import cv2
import time
import serial
from ultralytics import YOLO

# --- CONFIGURATION ---
VIDEO_PATH = "vid5.mp4"
THRESHOLD_TRIGGER =4
GREEN_TIMES = {"LIGHT": 8, "MEDIUM": 15, "HIGH": 25}
YELLOW_DURATION = 4
ALLOWED_CLASSES = ["car", "bus", "truck", "motorcycle"]

# --- SERIAL SETUP ---
try:
    ser = serial.Serial('COM5', 9600, timeout=1)
    time.sleep(2) 
    ser.write(b'R') 
    print("\n" + "="*60)
    print("      AI TRAFFIC DENSITY CONTROL SYSTEM: ONLINE")
    print("      Hardware: ESP32 Connected on COM5")
    print("="*60)
except Exception as e:
    ser = None
    print(f"\n[!] Serial Error: {e}. Running in Simulation Mode (No Hardware).")

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(VIDEO_PATH)

state = "RED"
timer_start = 0
current_green_duration = 0
frame_id = 0

def get_density_and_time(count):
    if count > 15: return "HIGH", GREEN_TIMES["HIGH"]
    elif count > 8: return "MEDIUM", GREEN_TIMES["MEDIUM"]
    else: return "LIGHT", GREEN_TIMES["LIGHT"]

# --- MAIN LOOP ---
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("\n" + "-"*60)
        print("      VIDEO STREAM ENDED: FINALIZING SYSTEM")
        print("-"*60)
        break # STOPPING INSTEAD OF LOOPING AS REQUESTED

    frame_id += 1
    results = model(frame, verbose=False, conf=0.4)
    count = sum(1 for b in results[0].boxes if model.names[int(b.cls[0])] in ALLOWED_CLASSES)
    now = time.time()

    # --- STATE MACHINE LOGIC (Same Logic, Better Output) ---
    if state == "RED":
        # System only acts if vehicle count reaches THRESHOLD_TRIGGER
        if count >= THRESHOLD_TRIGGER:
            density_label, green_time = get_density_and_time(count)
            current_green_duration = green_time
            state = "GREEN"
            timer_start = now
            if ser: ser.write(f"G{current_green_duration}".encode()) 
            
            # --- CLEAR EXPLANATION FOR LOGS ---
            print(f"\n[EVENT: TRIGGER DETECTED at Frame {frame_id}]")
            print(f"  > Observation: {count} vehicles detected.")
            print(f"  > Analysis: Density is '{density_label}'.")
            print(f"  > Action: Switching to GREEN light.")
            print(f"  > Reasoning: High demand. Allocating {current_green_duration}s for clearing.")
            
    elif state == "GREEN":
        elapsed = now - timer_start
        if elapsed >= current_green_duration:
            state = "YELLOW"
            timer_start = now
            if ser: ser.write(b'Y') 
            
            print(f"\n[EVENT: GREEN PHASE EXPIRED at Frame {frame_id}]")
            print(f"  > Action: Switching to YELLOW light.")
            print(f"  > Reasoning: Allocated time finished. Providing safety buffer.")

    elif state == "YELLOW":
        if (now - timer_start) >= YELLOW_DURATION:
            state = "RED"
            if ser: ser.write(b'R') 
            
            print(f"\n[EVENT: CYCLE COMPLETE at Frame {frame_id}]")
            print(f"  > Action: Returning to RED light.")
            print(f"  > Reasoning: Intersection cleared. Returning to observation mode.")

    # --- UI RENDERING (SAME AS YOURS) ---
    annotated = results[0].plot()
    cv2.rectangle(annotated, (10, 10), (330, 130), (0, 0, 0), -1)
    
    color = (0,0,255) if state=="RED" else (0,255,0)
    if state=="YELLOW": color=(0,255,255)
    
    cv2.putText(annotated, f"STATE: {state}", (20, 50), 1, 2, color, 2)
    cv2.putText(annotated, f"CARS: {count}", (20, 90), 1, 1.5, (255,255,255), 2)
    
    if state == "GREEN":
        rem = max(0, int(current_green_duration - (now - timer_start)))
        cv2.putText(annotated, f"CLEARING: {rem}s", (20, 120), 1, 1, (0,255,0), 1)

    cv2.imshow("AI Traffic System", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()