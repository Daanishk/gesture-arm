import cv2
import os
import time
from datetime import datetime

CLASSES = ["open_palm", "thumbs_up", "peace", "call_me", "rock", "none"]

SAVE_FPS = 4
CLIP_IMAGES = 60

def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open camera")
        return

    counts = {}

    for name in CLASSES:
        folder = os.path.join("data", name)
        os.makedirs(folder, exist_ok=True)
        counts[name] = 0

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
                path = os.path.join("data", label, stamp + ".jpg")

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