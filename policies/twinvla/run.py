"""Launch TwinVLA on a task-specific RLDS dataset or in RoboTwin."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TASKS = (
    "beat_block_hammer",
    "click_bell",
    "handover_mic",
    "hanging_mug",
    "move_stapler_pad",
    "place_bread_basket",
    "stamp_seal",
    "turn_switch",
)


def path(value):
    return Path(value).expanduser().resolve()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    test = commands.add_parser("eval")
    for sub in (train, test):
        sub.add_argument("--task", required=True, choices=TASKS)
        sub.add_argument("--checkpoint", required=True, type=path)
        sub.add_argument("--output", required=True, type=path)
        sub.add_argument("--dry-run", action="store_true")
    train.add_argument("--data", required=True, type=path, help="RLDS mode directory")
    train.add_argument("--gpus", type=int, default=4)
    train.add_argument("--global-batch", type=int, default=32)
    train.add_argument("--steps", type=int, default=20000)
    train.add_argument(
        "--exact-updates",
        action="store_true",
        help="Interpret --steps as an update count instead of the last step index.",
    )
    test.add_argument("--robotwin", required=True, type=path)
    test.add_argument("--scene", required=True, choices=("clean", "random"))
    test.add_argument("--seeds", required=True, type=path)
    args = cli.parse_args()

    common = ["--task", args.task, "--output", args.output, "--checkpoint", args.checkpoint]
    if args.command == "train":
        if min(args.steps, args.gpus, args.global_batch) < 1 or args.global_batch % args.gpus:
            cli.error("Use positive counts and a global batch divisible by the number of GPUs.")
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={args.gpus}",
            HERE / "train.py",
            *common,
            "--data",
            args.data,
            "--batch",
            args.global_batch // args.gpus,
            "--steps",
            args.steps,
        ]
        if args.exact_updates:
            cmd.append("--exact-updates")
        required = [args.data / f"robotwin_{args.task}" / "1.0.0" / "dataset_info.json"]
    else:
        cmd = [
            sys.executable,
            HERE.parents[1] / "common" / "evaluate.py",
            *common,
            "--robotwin",
            args.robotwin,
            "--scene",
            args.scene,
            "--seeds",
            args.seeds,
            "--policy",
            HERE / "adapter.py",
            "--action-type",
            "ee",
        ]
        required = [args.seeds, args.checkpoint / "singlevla_config" / "config.json", cmd[1]]

    cmd = list(map(str, cmd))
    print(shlex.join(cmd), flush=True)
    if args.dry_run:
        return
    for f in required + [
        args.checkpoint / n for n in ("config.json", "model.safetensors", "dataset_statistics.json")
    ]:
        if not f.is_file():
            cli.error(f"Missing file: {f}")
    if args.command == "train" and args.output.exists() and any(args.output.iterdir()):
        cli.error("Choose a fresh training output directory.")
    env = dict(
        os.environ, TOKENIZERS_PARALLELISM="false", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1"
    )
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
