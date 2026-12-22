"""Load local Orbax weights and execute one full chunk in RoboTwin."""

from pathlib import Path

import jax.numpy as jnp
import numpy as np

from openpi import transforms as tx
from openpi.models import model as base
from openpi.policies.policy import Policy
from recipes import recipe


def load(method, task, ckpt):
    files = list((ckpt / "assets").rglob("norm_stats.json"))
    if len(files) != 1:
        raise ValueError("Expected exactly one norm_stats.json under checkpoint/assets")
    cfg = recipe(method, task, files[0].parent)
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    params = base.restore_params(ckpt / "params", dtype=jnp.bfloat16)
    model = cfg.model.load(params)
    stats = {k: dc.norm_stats[k] for k in ("state", "actions")}
    return Policy(
        model,
        sample_kwargs={"num_steps": 10},
        transforms=[
            *dc.data_transforms.inputs,
            tx.Normalize(stats, use_quantiles=True),
            *dc.model_transforms.inputs,
        ],
        output_transforms=[
            *dc.model_transforms.outputs,
            tx.Unnormalize(stats, use_quantiles=True),
            *dc.data_transforms.outputs,
        ],
    )


def predict(policy, state, head, left, right, prompt):
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Expected 14 finite joint/gripper values")
    images = {}
    for name, rgb in zip(("cam_high", "cam_left_wrist", "cam_right_wrist"), (head, left, right)):
        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
            raise ValueError(f"Expected HWC uint8 RGB for {name}")
        images[name] = rgb.transpose(2, 0, 1).copy()
    output = policy.infer({"state": state, "images": images, "prompt": prompt})
    actions = np.asarray(output["actions"], dtype=np.float32)
    if actions.shape != (50, 14) or not np.isfinite(actions).all():
        raise ValueError("Invalid action chunk")
    return actions


def get_model(args):
    return load(args["method"], args["task_name"], Path(args["checkpoint_path"]))


def reset_model(model):
    # A fresh input is assembled at each replanning step. No history is kept.
    pass


def eval(TASK_ENV, model, observation):
    cams = observation["observation"]
    actions = predict(
        model,
        observation["joint_action"]["vector"],
        cams["head_camera"]["rgb"],
        cams["left_camera"]["rgb"],
        cams["right_camera"]["rgb"],
        TASK_ENV.get_instruction(),
    )
    for action in actions:
        TASK_ENV.take_action(action)
        TASK_ENV.get_obs()
        if TASK_ENV.eval_success or TASK_ENV.take_action_cnt >= TASK_ENV.step_lim:
            break
