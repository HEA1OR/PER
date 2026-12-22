"""RoboTwin adapter. Both end-effector poses use scalar-first quaternions."""

import numpy as np
from scipy.spatial.transform import Rotation


def proprioception(endpose):
    state = []
    for arm in ("left", "right"):
        pose = np.asarray(endpose[f"{arm}_endpose"])
        rotation = Rotation.from_quat(pose[3:7], scalar_first=True).as_matrix()
        state.extend([pose[:3], rotation[:, 0], rotation[:, 1], [endpose[f"{arm}_gripper"]]])
    return np.concatenate(state)


def quaternion(rep):
    # Use the two predicted columns to reconstruct an orthonormal frame.
    def unit(v):
        return v / (np.linalg.norm(v) + 1e-6)

    x = unit(rep[:3])
    y = unit(rep[3:] - np.dot(x, rep[3:]) * x)
    z = unit(np.cross(x, y))
    return Rotation.from_matrix(np.stack((x, y, z), axis=1)).as_quat(scalar_first=True)


def decode(action):
    # 20-D EEF predictions become 16-D commands, ordered left then right.
    return np.concatenate(
        [
            action[:3],
            quaternion(action[3:9]),
            action[9:10],
            action[10:13],
            quaternion(action[13:19]),
            action[19:20],
        ]
    )


def get_model(args):
    from twinvla.model.twinvla import TwinVLA

    return TwinVLA(pretrained_path=str(args["saved_model_path"]), device="cuda")


def eval(TASK_ENV, model, observation):
    views = observation["observation"]
    chunk = model.predict_action(
        f"robotwin_{TASK_ENV.task_name}",
        instruction=TASK_ENV.get_instruction(),
        proprio=proprioception(observation["endpose"]),
        image=views["head_camera"]["rgb"],
        image_wrist_l=views["left_camera"]["rgb"],
        image_wrist_r=views["right_camera"]["rgb"],
    )
    for action in chunk:
        TASK_ENV.take_action(decode(action), action_type="ee")
        TASK_ENV.get_obs()


def reset_model(model):
    pass
