import cv2
import os
import time
import face_recognition

# "webcam" for laptop/PC, "pi" for Raspberry Pi camera
CAMERA_SOURCE = "webcam"
NUM_PHOTOS = 20      # stops by itself after these many photos
CAPTURE_GAP = 1.0    # seconds between photos, time to change face angle


def create_folder(name):
    path = os.path.join("dataset", name)
    os.makedirs(path, exist_ok=True)
    return path


def capture_photos(name):
    folder = create_folder(name)

    if CAMERA_SOURCE == "pi":
        from picamera2 import Picamera2
        picam2 = Picamera2()
        picam2.configure(picam2.create_preview_configuration(
            main={"format": "XRGB8888", "size": (640, 480)}
        ))
        picam2.start()
    else:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not cap.isOpened():
            print("[ERROR] Camera not opened")
            return

    time.sleep(2)
    print("[INFO] Turn your head slightly")
    print(f"[INFO] Taking {NUM_PHOTOS} photos, press Q to stop early")
    count = 0
    saved = 0
    last_time = 0

    while saved < NUM_PHOTOS:
        if CAMERA_SOURCE == "pi":
            frame = picam2.capture_array()
            # XRGB8888 gives 4 channels, convert to normal BGR
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        else:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Could not read frame")
                break
            frame = cv2.resize(frame, (640, 480))

        if time.time() - last_time >= CAPTURE_GAP:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(rgb, model="hog")
            # save only when exactly one face is seen
            if len(boxes) == 1:
                count += 1
                # skip numbers already used so old photos are not overwritten
                while os.path.exists(os.path.join(folder, f"{name}_{count}.jpg")):
                    count += 1
                filename = f"{name}_{count}.jpg"
                cv2.imwrite(os.path.join(folder, filename), frame)
                saved += 1
                last_time = time.time()
                print(f"[INFO] Saved {filename} ({saved}/{NUM_PHOTOS})")

        # draw text on a copy so the saved photo stays clean
        display = frame.copy()
        cv2.putText(display, f"Saved {saved}/{NUM_PHOTOS}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Capture", display)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
            break

    print(f"[INFO] Done, {saved} photos saved in {folder}")

    if CAMERA_SOURCE == "pi":
        picam2.stop()
    else:
        cap.release()
    cv2.destroyAllWindows()


name = input("Enter person name: ").strip()
if name == "":
    print("[ERROR] Name cannot be empty")
else:
    capture_photos(name)
