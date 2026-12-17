import cv2
import os
import time
import argparse
import csv
import urllib.request
import mediapipe as mp

from datetime import datetime
from mediapipe.tasks.python import BaseOptions, vision

CLASSES = ["finger_up", "finger_down", "thumb_left", "thumb_right", "fist", "open_palm", "none"]
SAVE_FPS = 4
CLIP_IMAGES = 60
MODEL_PATH = "models/hand_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"


def load_detector(image_mode=False):
    if not os.path.exists(MODEL_PATH):
        os.makedirs("models", exist_ok=True)
        print("Downloading hand detection model")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    mode = vision.RunningMode.VIDEO
    if image_mode:
        mode = vision.RunningMode.IMAGE

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mode,
        num_hands=1
    )

    return vision.HandLandmarker.create_from_options(options)


def find_hand(detector, frame, timestamp=None):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    if timestamp is None:
        result = detector.detect(image)
    else:
        result = detector.detect_for_video(image, timestamp)

    if len(result.hand_landmarks) == 0:
        return None

    h, w = frame.shape[:2]
    xs = []
    ys = []

    for point in result.hand_landmarks[0]:
        xs.append(int(point.x * w))
        ys.append(int(point.y * h))

    return min(xs), min(ys), max(xs), max(ys)


def crop_hand(frame, box):
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]

    # add some space around the hand
    pad = int(max(x2 - x1, y2 - y1) * 0.15)

    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)

    if x2 <= x1 or y2 <= y1:
        return None

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    h, w = crop.shape[:2]

    # resize without stretching the hand
    scale = 128 / max(h, w)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    crop = cv2.resize(crop, (new_w, new_h))

    # fill the remaining space with black
    top = (128 - new_h) // 2
    bottom = 128 - new_h - top
    left = (128 - new_w) // 2
    right = 128 - new_w - left

    crop = cv2.copyMakeBorder(
        crop, top, bottom, left, right,
        cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )

    return crop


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
    parser.add_argument("--session", type=int)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    if args.session is None:
        parser.error("--session is required for recording")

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

    for i in range(len(CLASSES)):
        print(i + 1, CLASSES[i])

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
                last_save = now

                if box is not None:
                    crop = crop_hand(frame, box)
                    if crop is not None:
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        path = os.path.join(data_folder, label, stamp + ".jpg")

                        if cv2.imwrite(path, crop):
                            counts[label] += 1
                            clip_count += 1
                        else:
                            print("Could not save image")
                            recording = False

                if clip_count >= CLIP_IMAGES:
                    recording = False
                    print("Finished recording", label)

        view = frame.copy()
        if box is not None:
            x1, y1, x2, y2 = box
            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)

        view = cv2.flip(frame, 1)

        cv2.putText(view, label + ": " + str(counts[label]),
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (255, 255, 255), 2)

        if recording:
            text = "REC " + str(clip_count) + "/" + str(CLIP_IMAGES)
            cv2.putText(view, text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2)

        cv2.imshow("collect", view)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if not recording:
            if ord("1") <= key < ord("1") + len(CLASSES):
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
