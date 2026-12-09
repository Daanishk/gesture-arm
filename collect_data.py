import cv2
import os
import time
import argparse
import csv
from datetime import datetime

CLASSES = ["open_palm", "thumbs_up", "peace", "call_me", "rock", "none"]

SAVE_FPS = 4
CLIP_IMAGES = 60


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

    label = CLASSES[0]

    recording = False
    clip_count = 0
    last_save = 0

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        now = time.monotonic()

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


if __name__ == "__main__":
    main()