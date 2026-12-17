import cv2
import torch
import time
import argparse
import mujoco
import mujoco.viewer
from torch import nn
from torchvision import transforms

from collect_data import CLASSES, load_detector, find_hand, crop_hand
from robot_control import SCENE, control_robot


# Same CNN architecture as train_cnn.ipynb
class CNNModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_relu_stack = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(16*16*128, 128),
            nn.ReLU(),
            nn.Linear(128, len(CLASSES))
        )

    def forward(self, x):
        x = self.conv_relu_stack(x)
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


# https://docs.pytorch.org/tutorials/beginner/basics/saveloadrun_tutorial.html
# https://docs.pytorch.org/vision/stable/generated/torchvision.transforms.ToTensor.html

def predict(model, crop, preprocess, device):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    image = preprocess(rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        label = output.argmax(dim=1).item()

    return CLASSES[label]


# Reference for the simulation loop:
# https://mujoco.readthedocs.io/en/stable/python.html

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='models/gesture_cnn.pth')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = CNNModel().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()
    preprocess = transforms.ToTensor()

    robot_model = mujoco.MjModel.from_xml_path(SCENE)
    robot_data = mujoco.MjData(robot_model)

    cap = cv2.VideoCapture(0)
    detector = None

    try:
        if not cap.isOpened():
            print('Could not open camera')
            return

        detector = load_detector()
        last_timestamp = -1
        last_gesture = None
        same_count = 0
        next_move = 0
        start = time.monotonic()
        last_frame = start
        physics_time = 0
        dt = robot_model.opt.timestep

        with mujoco.viewer.launch_passive(robot_model, robot_data) as viewer:
            while viewer.is_running():
                ok, frame = cap.read()
                if not ok:
                    break

                timestamp = int((time.monotonic() - start) * 1000)
                timestamp = max(timestamp, last_timestamp + 1)
                last_timestamp = timestamp

                box = find_hand(detector, frame, timestamp)
                gesture = None
                if box is not None:
                    crop = crop_hand(frame, box)
                    if crop is not None:
                        gesture = predict(model, crop, preprocess, device)

                now = time.monotonic()

                # Wait for a stable gesture before moving the arm.
                if gesture != last_gesture:
                    last_gesture = gesture
                    same_count = 0
                    next_move = now + 0.2
                same_count += 1

                with viewer.lock():
                    if gesture not in (None, 'none') and same_count >= 3 and now >= next_move:
                        control_robot(robot_model, robot_data, gesture)
                        next_move = now + 0.2

                    # Catch up the physics between webcam frames.
                    physics_time += min(now - last_frame, 0.1)
                    last_frame = now
                    while physics_time >= dt:
                        mujoco.mj_step(robot_model, robot_data)
                        physics_time -= dt

                viewer.sync()

                text = gesture if gesture is not None else 'No hand detected'

                view = cv2.flip(frame, 1)
                cv2.putText(view, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (0, 255, 0), 2)
                cv2.imshow('predict', view)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if detector is not None:
            detector.close()


if __name__ == '__main__':
    main()
