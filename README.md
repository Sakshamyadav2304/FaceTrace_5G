# FaceTrace 5G

Face recognition attendance system that runs on a Raspberry Pi 5 as an edge device. It works with the Pi Camera or a 5G IP camera over RTSP, and also runs on a normal PC with a webcam.

Manual attendance is slow and allows proxy attendance. Here the faces are recognised on the device itself, entry is marked automatically and exit is marked by pressing E.

## Features

- Automatic entry and manual exit (E key), saved in `attendance.csv`
- Unknown faces saved as snapshots with a 30 second cooldown (never marked in attendance)
- Works with webcam, Pi Camera or 5G camera (RTSP)
- Face detection on every 3rd frame, RTSP frames resized to 480x360 with auto reconnect

## How it works

1. `capture.py` asks for the person's name and takes 20 photos automatically. A photo is saved only when exactly one face is visible.
2. `train.py` finds the face in each photo using the HOG model, converts it into a 128-d encoding and saves all encodings in `encodings.pickle`.
3. `attendance_system.py` compares faces in the live video with the saved encodings. If the distance is below 0.45 the person is known, otherwise the face is marked "Unknown".
   - Known person: entry time is saved the first time they are seen in a run
   - Unknown person: a cropped snapshot is saved in `unknown_faces/`
   - Pressing E saves the exit time for the known people in the frame

HOG is used instead of CNN because it is fast enough to run in real time on the Pi's CPU.

## Hardware and software

- Raspberry Pi 5 (8 GB), Pi Camera, 5G IP camera (RTSP), laptop webcam for testing
- Python 3, OpenCV, face_recognition (dlib), NumPy, imutils, picamera2 (Pi only)

## Lab results (5G Lab, JIIT)

| Test | Result | Accuracy |
|---|---|---|
| Known user, normal light | 49/50 | 98% |
| Known user, low light | 25/30 | 83.3% |
| Multiple faces in frame | 18/20 | 90% |
| Unknown user (no entry logged) | 20/20 | 100% |
| Manual exit with E | 30/30 | 100% |

Works best when the person is 1-2 m from the camera.

## Improvements after lab testing

- Automatic dataset capture, saves a photo only when exactly one face is visible
- Training skips bad images and prints a summary
- Unknown face logging with snapshots
- One script for all three cameras and clearer error messages

## Setup

Windows:

```
git clone https://github.com/Sakshamyadav2304/FaceTrace_5G.git
cd FaceTrace_5G
python -m venv venv
venv\Scripts\activate
pip install dlib-bin opencv-python numpy imutils
pip install --no-deps face_recognition
pip install face_recognition_models Click Pillow
```

dlib-bin is used because dlib usually fails to build on Windows. If you get a `pkg_resources` error, run `pip install "setuptools<81"`.

Linux / Raspberry Pi:

```
git clone https://github.com/Sakshamyadav2304/FaceTrace_5G.git
cd FaceTrace_5G
python3 -m venv --system-site-packages venv
source venv/bin/activate
pip install -r requirements.txt
```

On the Pi, first install picamera2 with `sudo apt install python3-picamera2 cmake`. dlib is built from source here, so it takes some time.

## Usage

```
python capture.py
python train.py
python attendance_system.py
```

To add a new person, run `capture.py` with their name and then run `train.py` again.

Keys (click on the camera window first):
- E: mark exit for known people in the frame
- Q: quit (also stops `capture.py` early)

## Settings

These are at the top of the scripts:

- `CAMERA_SOURCE`: `"webcam"`, `"pi"` or `"rtsp"` (`"rtsp"` only in `attendance_system.py`)
- `RTSP_URL`: stream URL of the 5G camera
- `THRESHOLD = 0.45`: lower value means stricter matching
- `PROCESS_EVERY = 3`: run detection on every 3rd frame
- `UNKNOWN_COOLDOWN = 30`: seconds between two unknown snapshots
- `NUM_PHOTOS = 20` and `CAPTURE_GAP = 1.0`: number of photos and gap in seconds (`capture.py`)

## Output

`attendance.csv`

```
Name,Entry,Exit
Saksham Yadav,10:15:32,13:40:05
```

`unknown_log.csv` (snapshots are saved in `unknown_faces/`)

```
Date,Time,Image
2026-12-06,10:20:11,unknown_faces/2026-12-06_10-20-11.jpg
```

## Project structure

```
FaceTrace_5G/
  capture.py             # take dataset photos
  train.py               # generate face encodings
  attendance_system.py   # live recognition and logging
  requirements.txt
  .gitignore
  README.md
  images/                # README screenshots
```

Created when you run the scripts: `dataset/`, `encodings.pickle`, `attendance.csv`, `unknown_faces/`, `unknown_log.csv`.

## Screenshots

<p align="center">
  <img src="images/architecture.png" width="600"><br>
  System architecture
</p>

<div align="center">
<table>
  <tr>
    <td align="center"><img src="images/lab_setup.png" width="250"><br>Lab setup</td>
    <td align="center"><img src="images/5g_camera_output.png" width="250"><br>5G camera output</td>
  </tr>
  <tr>
    <td align="center"><img src="images/pi_camera_output.png" width="250"><br>Pi Camera output</td>
    <td align="center"><img src="images/attendance_csv.png" width="250"><br>Attendance CSV</td>
  </tr>
</table>
</div>

## Limitations

- Accuracy drops in low light, with masks or when the face is turned away
- Exit has to be marked manually with the E key
- `attendance.csv` has no date column, so restarting the script marks the same person again

## Future scope

- Date-wise attendance
- Automatic exit when a person is not seen for some time
- Cloud database for storing attendance
- CNN model for better results with masks and low light
- Multiple 5G cameras for different entrances

## Team

- Saksham Yadav
- Devyansh Roy
- Aniket Raj

Developed at the 5G Lab, JIIT Noida (2026), under the guidance of Dr. Abhijeet Upadhya.
