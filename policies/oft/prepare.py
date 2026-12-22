"""Write the OpenVLA-OFT ALOHA RLDS layout directly from aligned demonstration pairs."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import random

import h5py
import numpy as np
from PIL import Image
import tensorflow_datasets as tfds
from tensorflow_datasets.core.utils import gcs_utils


def rgb(value):
    with Image.open(BytesIO(bytes(value))) as image:
        return np.asarray(image.convert("RGB").resize((256, 256), Image.BICUBIC))


def read_steps(path):
    text = json.loads(path.with_name("instructions.json").read_text(encoding="utf-8"))["instructions"]
    if not text or not all(isinstance(item, str) and item.strip() for item in text):
        raise ValueError(f"Expected a nonempty list of instructions in {path.parent}")
    with h5py.File(path, "r") as episode:
        state = np.asarray(episode["observations/qpos"], dtype=np.float32)
        action = np.asarray(episode["action"], dtype=np.float32)
        views = episode["observations/images"]
        cameras = [views[k] for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")]
        n = len(action)
        if not n or state.shape != (n, 14) or action.shape != (n, 14) or any(len(v) != n for v in cameras):
            raise ValueError(f"Unaligned episode {path}")
        if not (np.isfinite(state).all() and np.isfinite(action).all()):
            raise ValueError(f"Non-finite values in {path}")
        for i in range(n):
            head, left, right = (rgb(camera[i]) for camera in cameras)
            # The external schema has an unused low-view field. Only three images enter OFT.
            obs = dict(
                image=head, low_cam_image=head, left_wrist_image=left, right_wrist_image=right, state=state[i]
            )
            last = i == n - 1
            yield dict(
                observation=obs,
                action=action[i],
                is_first=i == 0,
                is_last=last,
                is_terminal=last,
                reward=np.float32(last),
                discount=np.float32(1),
                language_instruction=text,
            )


class AlohaMoveCanPot(tfds.core.GeneratorBasedBuilder):
    """The dataset key is shared across tasks. Give every run its own data directory."""

    VERSION = tfds.core.Version("1.0.0")

    def _info(self):
        f = tfds.features
        obs = {
            key: f.Image(shape=(256, 256, 3), encoding_format="jpeg")
            for key in ("image", "left_wrist_image", "right_wrist_image", "low_cam_image")
        }
        obs["state"] = f.Tensor(shape=(14,), dtype=np.float32)
        step = dict(
            observation=obs,
            action=f.Tensor(shape=(14,), dtype=np.float32),
            language_instruction=f.Sequence(f.Text()),
            reward=np.float32,
            discount=np.float32,
            is_first=np.bool_,
            is_last=np.bool_,
            is_terminal=np.bool_,
        )
        return tfds.core.DatasetInfo(
            builder=self,
            features=f.FeaturesDict(dict(steps=f.Dataset(step), episode_metadata=dict(file_path=f.Text()))),
        )

    def _split_generators(self, dl_manager):
        return {name: self._generate_examples(paths) for name, paths in self.groups.items()}

    def _generate_examples(self, paths):
        for path in paths:
            key = path.parent.name + "/" + path.name
            yield key, {"steps": list(read_steps(path)), "episode_metadata": {"file_path": key}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    args = parser.parse_args()
    files = sorted(args.data.glob("episode_*/episode_*.hdf5"))
    if not files or not 0 <= args.val_fraction < 1:
        parser.error("Expected aligned HDF5 episodes and a validation fraction in [0, 1)")
    random.Random(42).shuffle(files)
    n = min(len(files) - 1, max(1, int(len(files) * args.val_fraction))) if args.val_fraction else 0
    gcs_utils._is_gcs_disabled = True
    if (args.output / "aloha_move_can_pot").exists():
        parser.error("Use a fresh TFDS root for each demonstration set")
    builder = AlohaMoveCanPot(data_dir=str(args.output.resolve()))
    builder.groups = {"train": files[:-n] if n else files}
    if n:
        builder.groups["val"] = files[-n:]
    builder.download_and_prepare()
