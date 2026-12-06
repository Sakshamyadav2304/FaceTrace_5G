# FaceTrace 5G

FaceTrace 5G is an edge-computing based attendance system using face recognition. It runs on a Raspberry Pi 5 as the edge device and takes video from the Pi Camera or from a 5G IP camera over RTSP. The same code also runs on a normal PC with a webcam.

## Problem Statement

Manual attendance with registers or ID cards takes time and allows proxy attendance. Camera based systems that send video to a server over normal Wi-Fi or internet can be slow. The aim of this project was to build an attendance system that recognises faces on the edge device itself, takes video from a camera over a 5G network, and saves attendance automatically.

## Features

- Automatic entry: when a known face is recognised, the name and entry time are saved in `attendance.csv` (once per person per run).
- Manual exit: pressing E saves the exit time for the known people currently in the frame.
- Unknown face logging: a cropped photo of the unknown face is saved in `unknown_faces/` and a row is added to `unknown_log.csv`. A 30 second cooldown stops the same person from being logged every few frames. Unknown faces are never written to `attendance.csv`.
- Green box and name for known faces, red box and "Unknown" for unknown faces.
- Three camera sources: laptop webcam, Raspberry Pi Camera (picamera2) and 5G IP camera (RTSP).
- Face detection runs only on every 3rd frame to keep the video smooth.
- For RTSP: old frames are dropped to reduce delay, frames are resized to 480x360, and the camera reconnects if the stream drops.
- Automatic dataset capture: `capture.py` takes 20 photos by itself and saves a photo only when exactly one face is in the frame.

## How it works

```
capture.py -> dataset/<name>/*.jpg -> train.py -> encodings.pickle -> attendance_system.py -> attendance.csv
                                                                                           -> unknown_log.csv, unknown_faces/
```

1. **capture.py** asks for the person's name and opens the camera. It saves 20 photos (640x480) in `dataset/<name>/` as `<name>_<count>.jpg`, about one every second. A photo is saved only when the HOG detector finds exactly one face. It stops by itself after 20 photos.
2. **train.py** reads every image in `dataset/`, finds the face using the HOG model and converts it into a 128-d face encoding with the `face_recognition` library (dlib). The folder name is used as the person's name. Images that cannot be read, or have no face or more than one face, are skipped. All encodings and names are saved in `encodings.pickle`.
3. **attendance_system.py** loads `encodings.pickle` and reads frames from the selected camera. On every 3rd frame it detects faces (HOG), makes their encodings and compares them with the known encodings using face distance. If the smallest distance is below 0.45 the face gets that person's name, otherwise it is marked "Unknown". A known face is logged as entry the first time it is seen in a run, an unknown face is saved as a snapshot, and E logs the exit.

HOG was chosen instead of the CNN model because it is much faster on a CPU, so it can run in real time on the Raspberry Pi 5.

## Hardware and Software

**Hardware**
- Raspberry Pi 5 (8 GB RAM) as the edge device
- Raspberry Pi Camera Module 3
- 5G IP camera streaming over RTSP on the 5G Lab network
- Laptop with webcam (for development and testing)

**Software**
- Python 3
- OpenCV
- face_recognition (dlib, HOG model)
- NumPy, imutils
- picamera2 (only on Raspberry Pi)
- pickle and csv (Python standard library)

## Lab testing results (5G Lab, JIIT)

These results are from the testing done for our minor project in the 5G Lab. Accuracy = (correct recognitions / total attempts) x 100.

| Test Category | Total Attempts | Successful Logs | Accuracy | Remarks |
|---|---|---|---|---|
| Known user (normal light) | 50 | 49 | 98% | Reliable in normal lighting |
| Known user (low light) | 30 | 25 | 83.3% | Accuracy drops in dim light |
| Multiple faces in frame | 20 | 18 | 90% | Occasional delay but logged correctly |
| Unknown user | 20 | 20 | 100% | Labelled "Unknown", no attendance entry |
| Manual exit (E key) | 30 | 30 | 100% | Exit updated correctly for all active entries |

Recognition worked best when the person was about 1-2 m from the camera.

## Improvements after lab testing

- Automatic dataset capture with a face check, so only photos with exactly one face are saved.
- Training skips bad images (unreadable, no face or more than one face) and prints a summary.
- Unknown face logging with a snapshot and a 30 second cooldown.
- One `attendance_system.py` for webcam, Pi Camera and RTSP, selected with `CAMERA_SOURCE`.
- Better error handling: clear messages when `encodings.pickle` is missing or empty, the camera does not open, or `attendance.csv` has different columns.

## How to Run

### 1. Setup on PC (Windows)

```
git clone https://github.com/Sakshamyadav2304/FaceTrace_5G.git
cd FaceTrace_5G
python -m venv venv
venv\Scripts\activate
```

On Windows, `dlib` (needed by face_recognition) usually fails to build, so install the prebuilt `dlib-bin` and then install face_recognition without its dependencies:

```
pip install dlib-bin opencv-python numpy imutils
pip install --no-deps face_recognition
pip install face_recognition_models Click Pillow
```

If you get a `pkg_resources` error when importing face_recognition, run `pip install "setuptools<81"`.

Do not use `pip install -r requirements.txt` on Windows, because it tries to build dlib from source.

### Setup on Linux

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Here dlib is built from source, so cmake and a C++ compiler are needed and it can take some time.

### Setup on Raspberry Pi 5

picamera2 is installed from apt, not pip. Create the venv with `--system-site-packages` so it can use it:

```
sudo apt update
sudo apt install python3-picamera2 cmake
python3 -m venv --system-site-packages venv
source venv/bin/activate
pip install -r requirements.txt
```

Building dlib on the Pi takes a long time.

### 2. Choose the camera

At the top of `capture.py`:

```python
CAMERA_SOURCE = "webcam"   # "webcam" or "pi"
```

At the top of `attendance_system.py`:

```python
CAMERA_SOURCE = "webcam"   # "webcam", "pi" or "rtsp"
RTSP_URL = "rtsp://username:password@camera-ip:554/stream"
```

For the 5G camera, set `CAMERA_SOURCE = "rtsp"` and put your camera's RTSP URL in `RTSP_URL`. Other values that can be changed at the top of the files are `THRESHOLD`, `PROCESS_EVERY`, `UNKNOWN_COOLDOWN`, `NUM_PHOTOS` and `CAPTURE_GAP`.

### 3. Run the scripts

```
python capture.py
python train.py
python attendance_system.py
```

Run `capture.py` once for each person (it asks for the name), then run `train.py` again every time a new person is added. While capturing, turn your head slightly so the photos have different angles.

### Keys

Click on the camera window first so it receives the key press.

| Script | Key | Action |
|---|---|---|
| capture.py | Q | Stop early (photos are taken automatically) |
| attendance_system.py | E | Log exit for known people in the frame |
| attendance_system.py | Q | Quit |

## Output Files

**attendance.csv** - one row per person per run. E fills the empty Exit cell of that person's latest row.

```
Name,Entry,Exit
Saksham Yadav,10:15:32,13:40:05
```

**unknown_log.csv** - one row per unknown face snapshot

```
Date,Time,Image
2026-12-06,10:20:11,unknown_faces/2026-12-06_10-20-11.jpg
```

**unknown_faces/** - cropped face images of unknown people, named by date and time.

These files, the dataset and `encodings.pickle` contain faces and names, so they are in `.gitignore` and are not pushed to GitHub.

## Project Structure

```
FaceTrace_5G/
    images/                 screenshots for this README
    .gitignore
    README.md
    attendance_system.py    real-time recognition and attendance logging
    capture.py              captures face photos for the dataset
    requirements.txt        Python libraries used
    train.py                creates encodings.pickle from the dataset

Created when you run the scripts (not in the repo):
    dataset/                photos from capture.py
    encodings.pickle        face encodings from train.py
    attendance.csv          attendance records
    unknown_log.csv         unknown face log
    unknown_faces/          unknown face snapshots
```

## Limitations

- HOG accuracy drops in very dim or very bright light.
- Masks, sunglasses or a face turned more than about 45 degrees make matching difficult.
- Works best when the person is about 1-2 m from the camera.
- Exit has to be logged manually with the E key.
- `attendance.csv` has no date column, and entry is logged once per run, so restarting the script logs the same person again.
- The unknown face cooldown is shared, so two different unknown people within 30 seconds give only one snapshot.
- Pickle and CSV files are fine for a small lab but not for thousands of users.
- The Raspberry Pi 5 can heat up and slow down during long runs.

## Future Scope

- Date-wise attendance, so one file can keep records of many days.
- Automatic exit when a person is not seen for some time, instead of pressing E.
- Store attendance in a cloud database (Firebase, AWS or Azure) with automatic reports.
- Use deep learning models (CNN, FaceNet) for better results with masks and bad lighting.
- Connect multiple 5G cameras for different entrances to one edge device.
- Mobile app with entry and exit notifications.
- Connect recognition to door access control.

## Screenshots

**System architecture**

![System architecture](images/architecture.png)

**Lab setup** - Raspberry Pi 5 with the Pi Camera in the 5G Lab

![Lab setup](images/lab_setup.png)

**Pi Camera output**

![Pi Camera output](images/pi_camera_output.png)

**5G camera output**

![5G camera output](images/5g_camera_output.png)

**Attendance CSV**

![Attendance CSV](images/attendance_csv.png)

## Team

- Saksham Yadav
- Devyansh Roy
- Aniket Raj

Developed at the 5G Lab, JIIT Noida (2026), under the guidance of Dr. Abhijeet Upadhya.
