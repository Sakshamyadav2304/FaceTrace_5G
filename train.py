import os
from imutils import paths
import face_recognition
import pickle
import cv2

print("[INFO] Processing faces...")
image_paths = list(paths.list_images("dataset"))
encodings = []
names = []
skipped = 0

for (i, image_path) in enumerate(image_paths):
    print(f"[INFO] {i+1}/{len(image_paths)}")
    # folder name is the person name
    name = image_path.split(os.path.sep)[-2]
    image = cv2.imread(image_path)
    if image is None:
        print(f"[SKIP] Could not read {image_path}")
        skipped += 1
        continue
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    boxes = face_recognition.face_locations(rgb, model="hog")
    if len(boxes) == 0:
        print(f"[SKIP] No face found in {image_path}")
        skipped += 1
        continue
    # more than one face would save other people under this name
    if len(boxes) > 1:
        print(f"[SKIP] More than one face in {image_path}")
        skipped += 1
        continue

    face_enc = face_recognition.face_encodings(rgb, boxes)
    for enc in face_enc:
        encodings.append(enc)
        names.append(name)

print(f"[INFO] Images processed: {len(image_paths)}")
print(f"[INFO] Images skipped: {skipped}")
print(f"[INFO] Encodings saved: {len(encodings)}")

if len(encodings) == 0:
    print("[ERROR] No faces found, encodings.pickle not created")
else:
    data = {"encodings": encodings, "names": names}
    with open("encodings.pickle", "wb") as f:
        pickle.dump(data, f)
    print("[INFO] Training complete")
