"""Paired, closed-loop RoboTwin evaluation from fixed seeds and prompts."""

import argparse
import contextlib
import csv
import importlib
import importlib.util
import json
import os
import sys
from copy import deepcopy
from pathlib import Path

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
SCENES = {"clean": "demo_clean_aloha", "random": "demo_randomized_aloha"}


def trials(path, task, scene, limit):
    obj = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(obj, dict):
        meta = obj.get("metadata", {})
        if meta.get("task_name", task) != task or meta.get("setting", scene) != scene:
            raise ValueError("The seed manifest belongs to another task or scene.")
        obj = obj["records"]
    if not isinstance(obj, list) or not obj:
        raise ValueError("Expected a nonempty list of seed/instruction records.")
    if limit is not None and not 1 <= limit <= len(obj):
        raise ValueError("The trial limit must be positive and within the manifest.")
    result = [(int(r["seed"]), r["instruction"]) for r in obj[:limit]]
    if len(set(s for s, _ in result)) != len(result):
        raise ValueError("Repeated trial seed.")
    if any(not isinstance(t, str) or not t.strip() for _, t in result):
        raise ValueError("Each trial needs a fixed language instruction.")
    return result


def config(a):
    import yaml

    def read(path):
        with path.open(encoding="utf-8") as f:
            return yaml.full_load(f)

    name = SCENES[a.scene]
    cfg = read(HERE / f"{name}.yml")
    from envs._GLOBAL_CONFIGS import CONFIGS_PATH

    file = read(Path(CONFIGS_PATH) / "_embodiment_config.yml")["aloha-agilex"]["file_path"]
    robot = read(Path(file) / "config.yml")
    robot.update(joint_stiffness=1000, joint_damping=200)
    cfg.update(
        task_name=a.task,
        task_config=name,
        policy_name=a.method or a.policy.parent.name,
        left_robot_file=file,
        right_robot_file=file,
        dual_arm_embodied=True,
        left_embodiment_config=robot,
        right_embodiment_config=deepcopy(robot),
        head_camera_h=360,
        head_camera_w=640,
        save_path=str(a.output),
        eval_mode=True,
        force_mplib_planner=True,
        eval_quiet=True,
        joint_stiffness_override=1000,
        joint_damping_override=200,
        topp_time_scale=20.0,
        pinocchio_ik_step_sign=1.0 if a.action_type == "ee" else -1.0,
    )
    return cfg


def load_policy(path):
    name = "_rollout_policy"
    spec = importlib.util.spec_from_file_location(name, path)
    policy = importlib.util.module_from_spec(spec)
    sys.modules[name] = policy
    spec.loader.exec_module(policy)
    return policy


def load_task(name):
    # Keep the experimental intrinsics even on releases with a narrower D435.
    camera = importlib.import_module("envs.camera.camera")
    camera.CONFIGS_PATH = str(HERE)
    module = importlib.import_module("envs." + name)
    if name == "hanging_mug":
        # This task samples the mug with rand_create_actor and the rack with rand_pose.
        def restrict(sample, xlim, ylim):
            def draw(*args, **kwargs):
                kwargs.update(xlim=list(xlim), ylim=list(ylim))
                return sample(*args, **kwargs)

            return draw

        module.rand_create_actor = restrict(module.rand_create_actor, (-0.15, -0.10), (-0.02, 0.02))
        module.rand_pose = restrict(module.rand_pose, (0.18, 0.28), (0.13, 0.18))
    return getattr(module, name)()


def run_trial(task, cfg, policy, model, index, seed, instruction, controls):
    from envs.utils.create_actor import UnStableError

    try:
        task.setup_demo(now_ep_num=index, seed=seed, is_test=True, **cfg)
    except UnStableError:
        # Keep the denominator and pairing fixed even after unstable initialization.
        with contextlib.suppress(Exception):
            task.close_env()
        print(f"Unstable initialization at seed {seed}", file=sys.stderr)
        return False
    try:
        controls.check(task, cfg)
        task.set_instruction(instruction=instruction)
        policy.reset_model(model)
        while task.take_action_cnt < task.step_lim:
            start = task.take_action_cnt
            policy.eval(task, model, task.get_obs())
            if task.eval_success:
                return True
            if task.take_action_cnt <= start:
                raise RuntimeError("The adapter did not advance the simulation.")
        return False
    finally:
        task.close_env(clear_cache=((index + 2) % cfg["clear_cache_freq"] == 0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--scene", required=True, choices=SCENES)
    p.add_argument("--method", choices=("pi05", "per", "rail"))
    p.add_argument("--action-type", choices=("qpos", "ee"), default="qpos")
    p.add_argument("--limit", type=int)
    p.add_argument("--seeds", type=Path)
    p.add_argument("--dry-run", action="store_true")
    for key in ("robotwin", "policy", "checkpoint", "output"):
        p.add_argument("--" + key, required=True, type=lambda s: Path(s).expanduser().resolve())
    a = p.parse_args()
    seeds = a.seeds or HERE / "seeds" / a.task / (a.scene + ".json")
    records = trials(seeds, a.task, a.scene, a.limit)
    print(f"{a.task} {a.scene}, {len(records)} trials, {a.action_type} commands", flush=True)
    if a.dry_run:
        return
    if not a.policy.is_file() or not a.checkpoint.exists():
        p.error("Provide an existing policy file and checkpoint.")
    log = a.output / "_episode_results.csv"
    summary = a.output / "summary.json"
    if log.exists() or summary.exists():
        p.error("Results already exist. Select a new output directory.")
    import rollout_control as controls

    os.chdir(a.robotwin)
    sys.path[:0] = [
        str(a.policy.parent),
        str(a.robotwin),
        str(a.robotwin / "script"),
        str(a.robotwin / "scripts"),
    ]
    sys.path.extend(str(a.robotwin / f) for f in ("policy", "description/utils"))
    cfg = config(a)
    from test_render import Sapien_TEST

    try:
        Sapien_TEST()
    except SystemExit as exc:
        raise RuntimeError("RoboTwin render check failed.") from exc
    task = load_task(a.task)
    controls.install(task, cfg)
    policy = load_policy(a.policy)
    arm_joints = cfg["left_embodiment_config"]["arm_joints_name"]
    model = policy.get_model(
        dict(
            saved_model_path=str(a.checkpoint),
            checkpoint_path=str(a.checkpoint),
            task_name=a.task,
            method=a.method,
            left_arm_dim=len(arm_joints[0]),
            right_arm_dim=len(arm_joints[1]),
            task_config=cfg["task_config"],
        )
    )
    task.suc = task.test_num = 0
    a.output.mkdir(parents=True, exist_ok=True)
    with log.open("x", encoding="utf-8", newline="") as fh, open(os.devnull, "w") as quiet:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "episode_index",
                "seed",
                "success",
                "cumulative_success",
                "cumulative_total",
                "cumulative_success_rate",
            ]
        )
        for i, (seed, prompt) in enumerate(records):
            with contextlib.redirect_stdout(quiet):
                ok = run_trial(task, cfg, policy, model, i, seed, prompt, controls)
            task.suc += int(ok)
            task.test_num += 1
            rate = task.suc / task.test_num
            writer.writerow([i, seed, int(ok), task.suc, task.test_num, f"{rate:.6f}"])
            fh.flush()
            print(f"{i+1}/{len(records)} seed={seed} success={int(ok)} rate={rate:.1%}", flush=True)
    result = dict(
        task=a.task,
        scene=a.scene,
        successes=task.suc,
        trials=task.test_num,
        success_rate=rate,
        action_type=a.action_type,
    )
    summary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
