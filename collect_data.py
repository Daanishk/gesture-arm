import cv2
import os
from datetime import datetime

CLASSES = ["open_palm", "thumbs_up", "peace", "call_me", "rock", "none"]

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

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        view = frame.copy()

        cv2.putText(view, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)

        cv2.imshow("collect", view)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if ord("1") <= key <= ord("6"):
            label = CLASSES[key - ord("1")]
            print("Selected:", label)

        if key == ord(" "):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = os.path.join("data", label, stamp + ".jpg")

            if cv2.imwrite(path, frame):
                counts[label] += 1
                print(label, counts[label])
            else:
                print("Could not save image")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()