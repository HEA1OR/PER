"""Convert paired RoboTwin ALOHA HDF5 trajectories to TwinVLA RLDS/TFDS."""

import argparse
import io
import json
from pathlib import Path
from unittest import mock

import h5py
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import tensorflow_datasets as tfds


CAMERAS = {
    "image": "head_camera",
    "left_wrist_image": "left_camera",
    "right_wrist_image": "right_camera",
}


def pose20(f):
    arms = []
    for arm in ("left", "right"):
        pose = np.asarray(f[f"endpose/{arm}_endpose"], dtype=np.float32)
        grip = np.asarray(f[f"endpose/{arm}_gripper"], dtype=np.float32)[:, None]
        quat = pose[:, 3:7]
        if not np.all(np.isfinite(pose)) or not np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=1e-3):
            raise ValueError(f"Invalid {arm} end-effector pose")
        rot = Rotation.from_quat(quat, scalar_first=True).as_matrix()
        arms.append(np.concatenate((pose[:, :3], rot[:, :, 0], rot[:, :, 1], grip), axis=-1))
    return np.concatenate(arms, axis=-1).astype(np.float32)


def rgb(value):
    with Image.open(io.BytesIO(value)) as image:
        return np.asarray(image.convert("RGB").resize((320, 240), Image.Resampling.BILINEAR))


def episodes(paths):
    for path in paths:
        with h5py.File(path) as f:
            state = pose20(f)
            joint = np.asarray(f["joint_action/vector"], dtype=np.float32)
            cameras = {key: f[f"observation/{camera}/rgb"] for key, camera in CAMERAS.items()}
            length = len(state)
            if length < 2 or len(joint) != length or any(len(ds) != length for ds in cameras.values()):
                raise ValueError(f"Misaligned trajectory: {path}")
            if joint.shape[1] != 14 or not np.all(np.isfinite(joint)):
                raise ValueError(f"Invalid joint actions: {path}")
            instructions = json.loads((path.parent.parent / "instructions" / f"{path.stem}.json").read_text())
            seen = instructions["seen"]
            if not seen:
                raise ValueError(f"Missing seen instructions: {path}")
            steps = []
            for t in range(length - 1):
                obs = {key: rgb(ds[t]) for key, ds in cameras.items()}
                obs["eef_state"] = state[t]
                obs["joint_state"] = joint[t]
                steps.append(
                    {
                        "observation": obs,
                        "eef_action": state[t + 1],
                        "joint_action": joint[t + 1],
                        "language_instruction": seen,
                        "discount": np.float32(1),
                        "reward": np.float32(t == length - 2),
                        "is_first": t == 0,
                        "is_last": t == length - 2,
                        "is_terminal": t == length - 2,
                    }
                )
            yield path.stem, {"steps": steps, "episode_metadata": {"file_path": path.name}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--mode", choices=("observer", "wo_observer"), required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    source = args.data_root / args.task / "demo_clean_aloha"
    folder = "data_with_observer" if args.mode == "observer" else "data_without_observer"
    paths = sorted((source / folder).glob("episode*.hdf5"), key=lambda p: int(p.stem[7:]))
    if args.limit is not None:
        paths = paths[: args.limit]
    elif len(paths) != 100:
        raise ValueError(f"Expected 100 {args.mode} episodes for {args.task}, found {len(paths)}")
    if not paths:
        raise ValueError(f"No episodes for {args.task} {args.mode}")

    def info(self):
        image = tfds.features.Image(shape=(240, 320, 3), dtype=np.uint8, encoding_format="jpeg")
        return self.dataset_info_from_configs(
            features=tfds.features.FeaturesDict(
                {
                    "steps": tfds.features.Dataset(
                        {
                            "observation": tfds.features.FeaturesDict(
                                {
                                    **{key: image for key in CAMERAS},
                                    "eef_state": tfds.features.Tensor(shape=(20,), dtype=np.float32),
                                    "joint_state": tfds.features.Tensor(shape=(14,), dtype=np.float32),
                                }
                            ),
                            "eef_action": tfds.features.Tensor(shape=(20,), dtype=np.float32),
                            "joint_action": tfds.features.Tensor(shape=(14,), dtype=np.float32),
                            "language_instruction": tfds.features.Sequence(tfds.features.Text()),
                            "discount": tfds.features.Scalar(dtype=np.float32),
                            "reward": tfds.features.Scalar(dtype=np.float32),
                            "is_first": tfds.features.Scalar(dtype=np.bool_),
                            "is_last": tfds.features.Scalar(dtype=np.bool_),
                            "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                        }
                    ),
                    "episode_metadata": tfds.features.FeaturesDict({"file_path": tfds.features.Text()}),
                }
            )
        )

    def split_generators(self, dl_manager):
        return {"train": self._generate_examples(paths)}

    name = "Robotwin" + "".join(part.capitalize() for part in args.task.split("_"))
    builder_type = type(
        name,
        (tfds.core.GeneratorBasedBuilder,),
        {
            "VERSION": tfds.core.Version("1.0.0"),
            "_info": info,
            "_split_generators": split_generators,
            "_generate_examples": staticmethod(episodes),
        },
    )
    output = args.output_root / args.mode
    output.mkdir(parents=True, exist_ok=True)
    if (output / ("robotwin_" + args.task) / "1.0.0").exists():
        raise FileExistsError("Choose a new output root to avoid reusing stale records.")
    with mock.patch.object(tfds.core.DatasetInfo, "initialize_from_bucket"):
        builder = builder_type(data_dir=str(output))
    builder.download_and_prepare(download_config=tfds.download.DownloadConfig(try_download_gcs=False))
    print(f"Built {builder.name} {args.mode}: {len(paths)} episodes at {builder.data_path}")


if __name__ == "__main__":
    main()
