import face_recognition
import cv2
import numpy as np
import time
import pickle
import csv
import os
import sys
from datetime import datetime

# "webcam" for laptop/PC, "pi" for Raspberry Pi camera, "rtsp" for 5G camera
CAMERA_SOURCE = "webcam"
RTSP_URL = "rtsp://username:password@camera-ip:554/stream"

ATTENDANCE_FILE = "attendance.csv"
UNKNOWN_DIR = "unknown_faces"
UNKNOWN_LOG = "unknown_log.csv"
UNKNOWN_COOLDOWN = 30  # seconds between two unknown snapshots
THRESHOLD = 0.45
PROCESS_EVERY = 3
FRAME_SIZE = (480, 360)  # rtsp frames are resized to this

# load encodings
if not os.path.exists("encodings.pickle"):
    print("[ERROR] encodings.pickle not found, run train.py first")
    sys.exit()
with open("encodings.pickle", "rb") as f:
    data = pickle.load(f)
known_encodings = data["encodings"]
known_names = data["names"]
if len(known_encodings) == 0:
    print("[ERROR] No encodings found, run train.py again")
    sys.exit()

if not os.path.exists(ATTENDANCE_FILE) or os.path.getsize(ATTENDANCE_FILE) == 0:
    with open(ATTENDANCE_FILE, "w", newline="") as f:
        csv.writer(f).writerow(["Name", "Entry", "Exit"])

# check that the file has Name,Entry,Exit columns
with open(ATTENDANCE_FILE, "r", newline="") as f:
    header = next(csv.reader(f))
if header != ["Name", "Entry", "Exit"]:
    print("[ERROR] attendance.csv has a different format, rename or delete it")
    sys.exit()
attendance = {}

os.makedirs(UNKNOWN_DIR, exist_ok=True)
if not os.path.exists(UNKNOWN_LOG) or os.path.getsize(UNKNOWN_LOG) == 0:
    with open(UNKNOWN_LOG, "w", newline="") as f:
        csv.writer(f).writerow(["Date", "Time", "Image"])
last_unknown_time = 0


def connect_camera():
    print("[INFO] Connecting...")
    cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# camera setup
if CAMERA_SOURCE == "pi":
    from picamera2 import Picamera2
    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(
        main={"format": "XRGB8888", "size": (640, 480)}
    ))
    picam2.start()
elif CAMERA_SOURCE == "rtsp":
    cap = connect_camera()
else:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if CAMERA_SOURCE != "pi" and not cap.isOpened():
    print("[ERROR] Camera not opened")
    sys.exit()
print("[INFO] System started...")

frame_count = 0
last_boxes = []
last_names = []

while True:
    frame_count += 1

    if CAMERA_SOURCE == "pi":
        frame = picam2.capture_array()
        # XRGB8888 gives 4 channels, convert to normal BGR
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    elif CAMERA_SOURCE == "rtsp":
        # drop old frames to reduce delay
        for _ in range(2):
            cap.grab()
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[WARNING] Reconnecting...")
            cap.release()
            time.sleep(1)
            cap = connect_camera()
            continue
        frame = cv2.resize(frame, FRAME_SIZE)
    else:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Could not read frame")
            break

    # detection only on every 3rd frame
    if frame_count % PROCESS_EVERY == 0:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")
        names = []
        if len(boxes) > 0:
            encodings = face_recognition.face_encodings(rgb, boxes)
            for encoding in encodings:
                distances = face_recognition.face_distance(known_encodings, encoding)
                best_idx = np.argmin(distances)
                name = "Unknown"
                if distances[best_idx] < THRESHOLD:
                    name = known_names[best_idx]
                names.append(name)

        # save results to draw on next frames (empty when no face)
        last_boxes = boxes
        last_names = names

        # entry
        for name in names:
            if name != "Unknown" and name not in attendance:
                entry_time = datetime.now().strftime("%H:%M:%S")
                attendance[name] = {"entry": entry_time, "exit": None}
                with open(ATTENDANCE_FILE, "a", newline="") as f:
                    csv.writer(f).writerow([name, entry_time, ""])
                print(f"[ENTRY] {name}")

        # unknown face snapshot, at most one every UNKNOWN_COOLDOWN seconds
        for (top, right, bottom, left), name in zip(boxes, names):
            if name == "Unknown" and time.time() - last_unknown_time >= UNKNOWN_COOLDOWN:
                now = datetime.now()
                image_path = f"{UNKNOWN_DIR}/{now.strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
                cv2.imwrite(image_path, frame[top:bottom, left:right])
                with open(UNKNOWN_LOG, "a", newline="") as f:
                    csv.writer(f).writerow([now.strftime("%Y-%m-%d"),
                                            now.strftime("%H:%M:%S"), image_path])
                last_unknown_time = time.time()
                print(f"[UNKNOWN] {image_path}")

    # draw last result, green for known and red for unknown
    for (top, right, bottom, left), name in zip(last_boxes, last_names):
        color = (0, 255, 0)
        if name == "Unknown":
            color = (0, 0, 255)
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, name, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # exit (manual)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("e") or key == ord("E"):
        for name in last_names:
            if name in attendance and attendance[name]["exit"] is None:
                exit_time = datetime.now().strftime("%H:%M:%S")
                attendance[name]["exit"] = exit_time
                with open(ATTENDANCE_FILE, "r", newline="") as f:
                    rows = list(csv.reader(f))
                # fill only the latest row of this person with empty exit
                for row in reversed(rows):
                    if len(row) == 3 and row[0] == name and row[2] == "":
                        row[2] = exit_time
                        break
                with open(ATTENDANCE_FILE, "w", newline="") as f:
                    csv.writer(f).writerows(rows)
                print(f"[EXIT] {name}")

    cv2.putText(frame, "Press E to Exit | Q to Quit", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow("Attendance System", frame)
    if key in (ord("q"), ord("Q")):
        break

if CAMERA_SOURCE == "pi":
    picam2.stop()
else:
    cap.release()
cv2.destroyAllWindows()
