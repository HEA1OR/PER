"""Training and evaluation entry point for PER, the RAIL adaptation and pi0.5."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="cmd", required=True)
    for kind in ("stats", "train", "eval", "predict"):
        c = cmds.add_parser(kind)
        c.add_argument("--method", choices=["per", "rail", "pi05"], required=True)
        c.add_argument("--task", required=True)
        c.add_argument("--output", type=Path, required=True)
        c.add_argument(
            "--dry-run", action="store_true", help="Check arguments without loading model libraries"
        )
        if kind != "stats":
            c.add_argument("--checkpoint", type=Path, required=True)
        if kind in ("stats", "train"):
            c.add_argument("--data", type=Path, required=True)
        if kind == "stats":
            c.add_argument("--limit", type=positive, help="Smoke test only. Omit for training.")
        if kind == "train":
            c.add_argument("--stats", type=Path, required=True)
            c.add_argument("--steps", type=positive, default=20000)
            c.add_argument("--batch-size", type=positive, default=32)
            c.add_argument("--devices", type=positive, default=4, help="FSDP group size")
            c.add_argument("--workers", type=int, default=2)
            c.add_argument("--seed", type=int, default=42)
        if kind == "eval":
            c.add_argument("--robotwin", type=Path, required=True)
            c.add_argument("--scene", choices=["clean", "random"], required=True)
            c.add_argument("--seeds", type=Path, required=True)
            c.add_argument("--limit", type=positive)
        if kind == "predict":
            c.add_argument("--input", type=Path, required=True, help="One three-view RGB/state .npz")
            c.add_argument("--prompt", required=True)
    a = p.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", a.task) or a.task == "fake":
        p.error("Invalid task name")
    if a.cmd == "train" and (a.workers < 0 or a.batch_size % a.devices):
        p.error("Check worker count and batch divisibility")
    return a


def compute_stats(config, output, limit=None):
    import numpy as np
    from openpi.shared import normalize
    from openpi.training import data_loader
    from tqdm import trange

    dc = config.data.create(config.assets_dirs, config.model)
    raw = data_loader.create_torch_dataset(dc, config.model.action_horizon, config.model)
    ds = data_loader.TransformedDataset(raw, [*dc.repack_transforms.inputs, *dc.data_transforms.inputs])
    keys = ["state", "actions"]
    if config.name != "pi05":
        keys.append("perception_qpos")
    stats = {k: normalize.RunningStats() for k in keys}
    for idx in trange(min(len(ds), limit or len(ds)), desc="Training statistics"):
        item = ds[idx]
        for k in keys:
            x = np.asarray(item[k])
            if not np.all(np.isfinite(x)):
                raise ValueError(f"Non-finite {k} at frame {idx}")
            stats[k].update(x.reshape(-1, x.shape[-1]))
    normalize.save(output, {k: v.get_statistics() for k, v in stats.items()})


def main():
    a = parse()
    if a.dry_run:
        print(a)
        return
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    tok = Path(os.environ.get("PALIGEMMA_TOKENIZER", "")).expanduser().resolve()
    if not tok.is_file():
        raise SystemExit("Set PALIGEMMA_TOKENIZER to a local paligemma_tokenizer.model file.")
    os.environ["PALIGEMMA_TOKENIZER"] = str(tok)
    if a.cmd == "eval":
        args = [
            sys.executable,
            str(HERE.parent / "common" / "evaluate.py"),
            "--robotwin",
            str(a.robotwin.resolve()),
            "--task",
            a.task,
            "--method",
            a.method,
            "--scene",
            a.scene,
            "--seeds",
            str(a.seeds.resolve()),
            "--output",
            str(a.output.resolve()),
            "--checkpoint",
            str(a.checkpoint.resolve()),
            "--action-type",
            "qpos",
            "--policy",
            str(HERE / "adapter.py"),
        ]
        if a.limit:
            args += ["--limit", str(a.limit)]
        subprocess.run(args, check=True)
        return
    if a.output.exists():
        raise SystemExit("Choose a new output path.")
    if a.cmd == "predict":
        import numpy as np
        import adapter

        policy = adapter.load(a.method, a.task, a.checkpoint.resolve())
        with np.load(a.input, allow_pickle=False) as z:
            actions = adapter.predict(policy, z["state"], z["head"], z["left"], z["right"], a.prompt)
        a.output.parent.mkdir(exist_ok=True, parents=True)
        with a.output.open("xb") as f:
            np.save(f, actions, allow_pickle=False)
        return
    if not (a.data / "meta" / "info.json").is_file():
        raise SystemExit("--data must contain meta/info.json")
    os.environ["POLICY_DATA"] = str(a.data.resolve())
    from recipes import recipe

    if a.cmd == "stats":
        compute_stats(recipe(a.method, a.task), a.output, a.limit)
    else:
        from openpi.training import train

        if not (a.checkpoint / "_METADATA").is_file():
            raise SystemExit("Point --checkpoint to the base Orbax params directory.")
        cfg = recipe(
            a.method,
            a.task,
            a.stats.resolve(),
            params=a.checkpoint.resolve(),
            output=a.output.resolve(),
            steps=a.steps,
            batch=a.batch_size,
            devices=a.devices,
            workers=a.workers,
            seed=a.seed,
        )
        train.main(cfg)


if __name__ == "__main__":
    main()
