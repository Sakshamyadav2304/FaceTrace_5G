import os
from imutils import paths
import face_recognition
import pickle
import cv2

print("[INFO] Processing faces...")
imagePaths = list(paths.list_images("dataset"))
encodings = []
names = []
skipped = 0

for (i, imagePath) in enumerate(imagePaths):
    print(f"[INFO] {i+1}/{len(imagePaths)}")
    # folder name is the person name
    name = imagePath.split(os.path.sep)[-2]
    image = cv2.imread(imagePath)
    if image is None:
        print(f"[SKIP] Could not read {imagePath}")
        skipped += 1
        continue
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    boxes = face_recognition.face_locations(rgb, model="hog")
    if len(boxes) == 0:
        print(f"[SKIP] No face found in {imagePath}")
        skipped += 1
        continue
    # more than one face would save other people under this name
    if len(boxes) > 1:
        print(f"[SKIP] More than one face in {imagePath}")
        skipped += 1
        continue

    faceEnc = face_recognition.face_encodings(rgb, boxes)
    for enc in faceEnc:
        encodings.append(enc)
        names.append(name)

print(f"[INFO] Images processed: {len(imagePaths)}")
print(f"[INFO] Images skipped: {skipped}")
print(f"[INFO] Encodings saved: {len(encodings)}")

if len(encodings) == 0:
    print("[ERROR] No faces found, encodings.pickle not created")
else:
    data = {"encodings": encodings, "names": names}
    with open("encodings.pickle", "wb") as f:
        pickle.dump(data, f)
    print("[INFO] Training complete")
