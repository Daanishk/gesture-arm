import time
from queue import SimpleQueue

import mujoco
import mujoco.viewer

# SO-101 model: https://github.com/google-deepmind/mujoco_menagerie/tree/main/robotstudio_so101
SCENE = 'mujoco_menagerie/robotstudio_so101/scene.xml'


def move_joint(model, data, name, change):
    i = model.actuator(name).id
    low, high = model.actuator_ctrlrange[i]
    angle = data.ctrl[i] + change
    data.ctrl[i] = max(low, min(high, angle))


def control_robot(model, data, gesture):
    if gesture == 'finger_up':
        move_joint(model, data, 'shoulder_lift', -0.10)
    elif gesture == 'finger_down':
        move_joint(model, data, 'shoulder_lift', 0.10)
    elif gesture == 'thumb_left':
        move_joint(model, data, 'shoulder_pan', -0.10)
    elif gesture == 'thumb_right':
        move_joint(model, data, 'shoulder_pan', 0.10)
    elif gesture == 'fist':
        move_joint(model, data, 'gripper', -0.15)
    elif gesture == 'open_palm':
        move_joint(model, data, 'gripper', 0.15)
    # 'none' leaves the target positions unchanged


# Reference for the viewer and physics loop:
# https://mujoco.readthedocs.io/en/stable/python.html

def main():
    model = mujoco.MjModel.from_xml_path(SCENE)
    data = mujoco.MjData(model)

    gestures = ['finger_up', 'finger_down', 'thumb_left', 'thumb_right', 'fist', 'open_palm', 'none']
    keys = SimpleQueue()

    # The viewer calls this when a key is pressed.
    def key_callback(key):
        if ord('1') <= key < ord('1') + len(gestures):
            keys.put(key - ord('1'))

    print('Press 1-7 in the simulator to test gestures.')

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        while viewer.is_running():
            start = time.monotonic()

            with viewer.lock():
                while not keys.empty():
                    gesture = gestures[keys.get()]
                    control_robot(model, data, gesture)
                    print(gesture)

                mujoco.mj_step(model, data)

            viewer.sync()

            remaining = model.opt.timestep - (time.monotonic() - start)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == '__main__':
    main()
