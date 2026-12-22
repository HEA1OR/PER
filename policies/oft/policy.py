"""Three RGB cameras and a 14-D bimanual state, with 25 absolute joint targets."""

import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def get_model(args):
    # The external OFT package selects constants at import time from sys.argv.
    old_argv, old_dir = sys.argv, Path.cwd()
    try:
        sys.argv = ["aloha"]
        from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, PROPRIO_DIM
        from experiments.robot import openvla_utils as oft

        if (ACTION_DIM, PROPRIO_DIM, NUM_ACTIONS_CHUNK) != (14, 14, 25):
            raise ValueError("Use RoboTwin's ALOHA OpenVLA-OFT policy")
        cfg = SimpleNamespace(
            pretrained_checkpoint=args["saved_model_path"],
            unnorm_key="aloha_move_can_pot",
            use_l1_regression=True,
            use_diffusion=False,
            use_film=True,
            use_proprio=True,
            load_in_8bit=False,
            load_in_4bit=False,
            num_images_in_input=3,
            center_crop=True,
            num_open_loop_steps=25,
            lora_rank=32,
        )
        # The upstream loader resolves ./prismatic when syncing its HF model files.
        os.chdir(Path(oft.__file__).resolve().parents[2])
        vla = oft.get_vla(cfg)
        processor = oft.get_processor(cfg)
        head = oft.get_action_head(cfg, vla.llm_dim)
        proprio = oft.get_proprio_projector(cfg, vla.llm_dim, PROPRIO_DIM)
    finally:
        os.chdir(old_dir)
        sys.argv = old_argv

    def predict(obs, instruction):
        images = obs["observation"]
        inputs = dict(
            full_image=images["head_camera"]["rgb"],
            left_wrist_image=images["left_camera"]["rgb"],
            right_wrist_image=images["right_camera"]["rgb"],
            state=np.asarray(obs["joint_action"]["vector"], dtype=np.float32),
        )
        actions = oft.get_vla_action(
            cfg=cfg,
            vla=vla,
            processor=processor,
            obs=inputs,
            task_label=instruction,
            action_head=head,
            proprio_projector=proprio,
            use_film=True,
        )
        q = np.asarray(actions)
        if q.shape != (25, 14) or not np.isfinite(q).all():
            raise ValueError(f"Invalid ALOHA action chunk of shape {q.shape}")
        return q

    return predict


def eval(TASK_ENV, model, observation):
    for q in model(observation, TASK_ENV.get_instruction()):
        TASK_ENV.take_action(q)
        TASK_ENV.get_obs()


def reset_model(model):
    pass
