import cv2
import os
from datetime import datetime

def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Could not open camera")
        return

    os.makedirs("data", exist_ok=True)
    count = 0

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        cv2.imshow("collect", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord(" "):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = os.path.join("data", stamp + ".jpg")

            if cv2.imwrite(path, frame):
                count += 1
                print("Saved image", count)
            else:
                print("Could not save image")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()