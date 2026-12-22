"""Convert a single RoboTwin task and demonstration variant to LeRobot v2.1."""

import argparse
import json
from pathlib import Path
import random
import re

CAMERAS = {"cam_high": "head_camera", "cam_left_wrist": "left_camera", "cam_right_wrist": "right_camera"}
JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper"]
AUX = {f"{arm}_arm_{field}": 1 for arm in ("left", "right") for field in ("state", "state_hard", "dim")}
AUX.update(perception_arm_dim=1, perception_qpos=5)


def features(obs):
    motors = [f"{side}_{name}" for side in ("left", "right") for name in JOINTS]
    result = {
        name: dict(dtype="float32", shape=(14,), names=[motors]) for name in ("observation.state", "action")
    }
    for cam in CAMERAS:
        result[f"observation.images.{cam}"] = dict(
            dtype="image", shape=(3, 480, 640), names=["channels", "height", "width"]
        )
    if obs:
        for key, size in AUX.items():
            names = [key] if size == 1 else [f"perception_{k}" for k in ("r", "theta", "phi", "yaw", "pitch")]
            result[f"observation.{key}"] = dict(dtype="float32", shape=(size,), names=[names])
    return result


def segments(labels):
    import numpy as np

    edges = np.flatnonzero(np.any(labels[1:] != labels[:-1], axis=1)) + 1
    return np.r_[0, edges, len(labels)]


def role_targets(names, guard, window):
    """Delay a new observation role, then interpolate around the remaining transitions."""
    import numpy as np

    values = [(v.decode() if isinstance(v, bytes) else str(v)).strip("\0").strip().lower() for v in names]
    if set(values) - {"left", "right", "none"}:
        raise ValueError("Expected left, right or none for frame_tracking/observer_arm")
    hard = np.array([[v.startswith("left"), v.startswith("right")] for v in values], dtype=np.float32)
    edges = segments(hard)
    for a, b in zip(edges[:-1], edges[1:]):
        if a == 0 or hard[a].any():
            hard[a : min(a + guard, b)] = 0
    edges = segments(hard)
    soft = hard.copy()
    for i, t in enumerate(edges[1:-1], 1):
        n, m = t - edges[i - 1], edges[i + 1] - t
        tail = min(window, n if i == 1 else n // 2)
        head = min(window, m if i + 2 == len(edges) else (m + 1) // 2)
        x, y = hard[t - 1], hard[t]
        mid = (x + y) / 2
        u = np.linspace(0, 1, tail + 1, dtype=np.float32)[:-1, None]
        v = np.linspace(0, 1, head + 1, dtype=np.float32)[1:, None]
        soft[t - tail : t] = x * (1 - u) + mid * u
        soft[t : t + head] = mid * (1 - v) + y * v
    return soft, hard


def raw_columns(file, args):
    import numpy as np

    joints = file["joint_action"]
    q = np.column_stack([joints[k][:] for k in ("left_arm", "left_gripper", "right_arm", "right_gripper")])
    columns = {"observation.state": q[:-1], "action": q[1:]}
    if args.variant == "obs":
        tracking = file["frame_tracking"]
        soft, hard = role_targets(tracking["observer_arm"][:-1], args.guard, args.window)
        for i, side in enumerate(("left", "right")):
            prefix = f"observation.{side}_arm_"
            columns[prefix + "state"] = soft[:, i : i + 1]
            columns[prefix + "state_hard"] = hard[:, i : i + 1]
            columns[prefix + "dim"] = np.full((len(hard), 1), 6)
        columns["observation.perception_qpos"] = np.column_stack(
            [tracking["observer_in_operator_spherical"][:-1], tracking["observer_dir_offset_angles"][:-1]]
        )
        columns["observation.perception_arm_dim"] = np.full((len(hard), 1), 5)
    cameras = {key: file[f"observation/{name}/rgb"] for key, name in CAMERAS.items()}
    return columns, cameras


def aligned_columns(file, args):
    obs = file["observations"]
    columns = {"observation.state": obs["qpos"][:], "action": file["action"][:]}
    if args.variant == "obs":
        for key, size in AUX.items():
            columns[f"observation.{key}"] = obs[key][:].reshape(-1, size)
    return columns, {key: obs[f"images/{key}"] for key in CAMERAS}


def image(value, raw):
    import cv2
    import numpy as np

    if getattr(value, "ndim", 0) == 3:
        im = value
    else:
        im = cv2.imdecode(np.frombuffer(value, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("Unreadable camera frame")
    if raw:
        # Match the intermediate JPEG in the two-stage training data pipeline.
        ok, jpeg = cv2.imencode(".jpg", cv2.resize(im, (640, 480)))
        if not ok:
            raise ValueError("JPEG encoding failed")
        im = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    if im.shape != (480, 640, 3):
        raise ValueError(f"Unexpected image size {im.shape}")
    return im


def convert(args):
    import h5py
    import numpy as np
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    files = sorted(
        args.data.rglob("*.hdf5"),
        key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", str(p))],
    )
    if not files or args.output.exists():
        raise ValueError("Provide a directory of episodes and a new output path")
    if min(args.guard, args.window) < 0 or (args.limit is not None and args.limit < 1):
        raise ValueError("Use nonnegative guard/window lengths and a positive episode limit")
    wrong = "data_without_observer" if args.variant == "obs" else "data_with_observer"
    if any(wrong in path.parts for path in files):
        raise ValueError("Select only the directory corresponding to --variant")
    rng = random.Random(args.seed)
    schema = features(args.variant == "obs")
    ds = LeRobotDataset.create(
        repo_id=args.output.name,
        root=args.output,
        fps=50,
        robot_type="aloha",
        features=schema,
        use_videos=False,
    )
    for path in files[: args.limit]:
        with h5py.File(path, "r") as file:
            raw = "joint_action" in file
            if raw:
                prompt_file = path.parent.parent / "instructions" / (path.stem + ".json")
                columns, cameras = raw_columns(file, args)
            else:
                prompt_file = path.parent / "instructions.json"
                columns, cameras = aligned_columns(file, args)
            prompts = json.loads(prompt_file.read_text(encoding="utf-8"))["seen" if raw else "instructions"]
            if (
                not isinstance(prompts, list)
                or not prompts
                or not all(isinstance(v, str) and v.strip() for v in prompts)
            ):
                raise ValueError(f"Invalid instruction list in {prompt_file}")
            task = rng.choice(prompts)
            n = len(columns["action"])
            if not n or any(len(cam) != n + int(raw) for cam in cameras.values()):
                raise ValueError(f"Missing or misaligned images in {path}")
            for key, column in columns.items():
                if column.shape != (n, *schema[key]["shape"]):
                    raise ValueError(f"Unexpected {key} shape {column.shape} in {path}")
                columns[key] = column.astype(np.float32, copy=False)
            for i in range(n):
                frame = {key: value[i] for key, value in columns.items()}
                frame.update(
                    {f"observation.images.{key}": image(cam[i], raw) for key, cam in cameras.items()}
                )
                ds.add_frame(dict(frame, task=task))
            ds.save_episode()
        print(f"Saved {path.name} ({n} frames)", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=("obs", "plain"))
    parser.add_argument("--limit", type=int, help="Use only the first N episodes in natural order")
    parser.add_argument("--seed", type=int, default=0, help="Seed for per-episode instruction selection")
    parser.add_argument("--guard", type=int, default=25, help="Raw data only, observer settling frames")
    parser.add_argument(
        "--window", type=int, default=10, help="Raw data only, interpolation frames on each side"
    )
    return parser.parse_args()


if __name__ == "__main__":
    convert(parse_args())
