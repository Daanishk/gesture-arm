import cv2
import os
import time
import argparse
import csv
import urllib.request
import mediapipe as mp

from datetime import datetime
from mediapipe.tasks.python import BaseOptions, vision

CLASSES = ["open_palm", "thumbs_up", "peace", "call_me", "rock", "none"]

SAVE_FPS = 4
CLIP_IMAGES = 60

MODEL_PATH = "models/hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def load_detector():
    if not os.path.exists(MODEL_PATH):
        os.makedirs("models", exist_ok=True)

        print("Downloading hand detection model")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1
    )

    detector = vision.HandLandmarker.create_from_options(options)

    return detector


def find_hand(detector, frame, timestamp):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = detector.detect_for_video(image, timestamp)

    if len(result.hand_landmarks) == 0:
        return None

    h, w = frame.shape[:2]

    xs = []
    ys = []

    for point in result.hand_landmarks[0]:
        xs.append(int(point.x * w))
        ys.append(int(point.y * h))

    x1 = min(xs)
    y1 = min(ys)
    x2 = max(xs)
    y2 = max(ys)

    return x1, y1, x2, y2


def log_session(session):
    if os.path.exists("sessions.csv"):
        with open("sessions.csv", "r", newline="") as f:
            reader = csv.reader(f)

            for row in reader:
                if len(row) > 0 and row[0] == session:
                    print("Continuing existing session")
                    return

    print("Creating new session:", session)

    hand = input("Whose hand: ")
    notes = input("Recording conditions / notes: ")

    new_file = not os.path.exists("sessions.csv")

    with open("sessions.csv", "a", newline="") as f:
        writer = csv.writer(f)

        if new_file:
            writer.writerow(["session", "hand", "notes"])

        writer.writerow([session, hand, notes])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", type=int, required=True)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    session = "session_" + str(args.session).zfill(2)

    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        print("Could not open camera")
        return

    log_session(session)

    data_folder = os.path.join("data", session)
    counts = {}

    for name in CLASSES:
        folder = os.path.join(data_folder, name)
        os.makedirs(folder, exist_ok=True)

        counts[name] = 0

        for file in os.listdir(folder):
            if file.endswith(".jpg"):
                counts[name] += 1

    detector = load_detector()

    label = CLASSES[0]

    recording = False
    clip_count = 0
    last_save = 0

    start = time.monotonic()
    last_timestamp = -1

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        now = time.monotonic()

        timestamp = int((now - start) * 1000)

        if timestamp <= last_timestamp:
            timestamp = last_timestamp + 1

        last_timestamp = timestamp

        box = find_hand(detector, frame, timestamp)

        if recording:
            if now - last_save >= 1 / SAVE_FPS:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                path = os.path.join(data_folder, label, stamp + ".jpg")

                if cv2.imwrite(path, frame):
                    counts[label] += 1
                    clip_count += 1
                    last_save = now

                else:
                    print("Could not save image")
                    recording = False

                if clip_count >= CLIP_IMAGES:
                    recording = False
                    print("Finished recording", label)

        view = frame.copy()

        if box is not None:
            x1, y1, x2, y2 = box
            cv2.rectangle(view, (x1, y1), (x2, y2),
                          (0, 255, 0), 2)

        cv2.putText(view, label + ": " + str(counts[label]),
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)

        if recording:
            text = "REC " + str(clip_count) + "/" + str(CLIP_IMAGES)

            cv2.putText(view, text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2)

        cv2.imshow("collect", view)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if not recording:
            if ord("1") <= key <= ord("6"):
                label = CLASSES[key - ord("1")]
                print("Selected:", label)

        if key == ord(" "):
            if recording:
                recording = False
                print("Stopped recording")

            else:
                recording = True
                clip_count = 0
                last_save = now - 1 / SAVE_FPS
                print("Started recording", label)

    cap.release()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    main()