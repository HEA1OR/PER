"""Train or evaluate the ALOHA OpenVLA-OFT baseline with a local RoboTwin checkout."""

import argparse
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
KEY = "aloha_move_can_pot"


@contextmanager
def model_view(source, parent):
    """Isolate upstream config edits and link the read-only model tensors."""
    with TemporaryDirectory(dir=parent, prefix="aloha_oft_") as tmp:
        path = Path(tmp)
        for f in source.iterdir():
            if f.is_file() and f.name != "training_state.pt":
                target = path / f.name
                if f.suffix in {".safetensors", ".bin", ".pt"}:
                    target.symlink_to(f.resolve())
                elif f.suffix in {".json", ".py", ".model", ".txt", ".tiktoken"}:
                    shutil.copyfile(f, target)
        yield path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "eval"])
    p.add_argument("--task", required=True)
    p.add_argument("--robotwin", type=Path, default=os.getenv("ROBOTWIN", "RoboTwin"))
    for name in ("checkpoint", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--data", type=Path, help="TFDS root for this task and variant")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--decay-step", type=int, default=5000)
    p.add_argument("--scene", choices=["clean", "random"])
    p.add_argument("--seeds", type=Path)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not a.task.replace("_", "").isalnum():
        p.error("Use a task identifier, not a path")
    root = a.robotwin.resolve()
    src = root / "policy/openvla-oft"
    output, ckpt = a.output.resolve(), a.checkpoint.resolve()
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        WANDB_MODE="disabled",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        TF_FORCE_GPU_ALLOW_GROWTH="true",
        TORCH_CUDNN_V8_API_DISABLED="1",
        OMP_NUM_THREADS="4",
        PYTHONPATH=os.pathsep.join(filter(None, [str(src), os.getenv("PYTHONPATH")])),
    )
    if not a.dry_run:
        for f in (src / "prismatic/vla/constants.py", ckpt / "config.json"):
            if not f.is_file():
                p.error(f"Missing {f}")

    def call(*args):
        cmd = [sys.executable, *map(str, args)]
        print(shlex.join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, cwd=src, env=env, check=True)

    if a.mode == "eval":
        if not a.seeds or not a.scene:
            p.error("eval requires --scene and --seeds")
        with nullcontext(ckpt) if a.dry_run else model_view(ckpt, None) as view:
            call(
                HERE.parents[1] / "common" / "evaluate.py",
                "--robotwin",
                root,
                "--task",
                a.task,
                "--output",
                output,
                "--checkpoint",
                view,
                "--scene",
                a.scene,
                "--seeds",
                a.seeds.resolve(),
                "--policy",
                HERE / "policy.py",
                "--action-type",
                "qpos",
            )
        return
    if not a.data or min(a.steps, a.decay_step) < 1:
        p.error("train requires --data and positive step counts")
    data = a.data.resolve()
    target = output / f"{a.task}--{a.steps}_chkpt"
    train = src / "vla-scripts/finetune.py"
    merge = src / "vla-scripts/merge_lora_weights_and_save.py"
    if not a.dry_run:
        for f in (train, merge, data / KEY / "1.0.0/dataset_info.json"):
            if not f.is_file():
                p.error(f"Missing {f}")
        if target.exists() or (output / a.task).exists():
            p.error("Choose a new --output directory for each task and variant")
        output.mkdir(parents=True, exist_ok=True)

    def fit(base):
        call(
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc-per-node=4",
            train,
            "--vla_path",
            base,
            "--data_root_dir",
            data,
            "--dataset_name",
            KEY,
            "--run_root_dir",
            output,
            "--run_id_override",
            a.task,
            "--batch_size",
            4,
            "--grad_accumulation_steps",
            2,
            "--max_steps",
            a.steps,
            "--save_freq",
            a.steps,
            "--save_latest_checkpoint_only",
            False,
            "--num_steps_before_decay",
            a.decay_step,
            "--learning_rate",
            "5e-4",
            "--use_lora",
            True,
            "--lora_rank",
            32,
            "--use_film",
            True,
            "--num_images_in_input",
            3,
            "--use_proprio",
            True,
            "--image_aug",
            True,
            "--use_l1_regression",
            True,
            "--use_diffusion",
            False,
            "--use_val_set",
            False,
            "--wandb_log_freq",
            50,
        )
        call(merge, "--base_checkpoint", base, "--lora_finetuned_checkpoint_dir", target)

    if a.dry_run:
        fit(ckpt)
    else:
        with model_view(ckpt, output) as base:
            fit(base)
        if not list(target.glob("model*.safetensors")):
            raise RuntimeError(f"No merged model found in {target}")
        print(f"Evaluation checkpoint: {target}")


if __name__ == "__main__":
    main()
