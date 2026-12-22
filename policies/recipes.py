"""Main experiments. The same pi05 recipe accepts either demonstration set."""

from pathlib import Path

from openpi import transforms as tx
from openpi.models.pi0_config import Pi0Config
from openpi.models.per_config import PERConfig
from openpi.models.pi0_rail import RailConfig
from openpi.shared import normalize
from openpi.training import config as cfg, optimizer, weight_loaders


def recipe(
    method,
    task,
    stats_dir=None,
    *,
    params=None,
    output=None,
    steps=20000,
    batch=32,
    devices=4,
    workers=2,
    seed=42,
):
    if method not in ("per", "pi05", "rail"):
        raise ValueError(method)
    stats = normalize.load(stats_dir) if stats_dir is not None else None
    assets = cfg.AssetsConfig()
    if stats is not None:
        assets = cfg.AssetsConfig(assets_dir=str(Path(stats_dir).parent), asset_id=Path(stats_dir).name)
    common = dict(repo_id=task, assets=assets, base_config=cfg.DataConfig(prompt_from_task=True))
    if method == "pi05":
        model = Pi0Config(pi05=True)
        data = cfg.LeRobotAlohaDataConfig(
            **common,
            repack_transforms=tx.Group(
                inputs=[
                    tx.RepackTransform(
                        {
                            "images": {
                                key: "observation.images." + key
                                for key in ("cam_high", "cam_left_wrist", "cam_right_wrist")
                            },
                            "state": "observation.state",
                            "actions": "action",
                            "prompt": "prompt",
                        }
                    )
                ]
            ),
        )
        schedule = optimizer.CosineDecaySchedule()
    else:
        data = cfg.LeRobotAlohaDataConfig(
            **common,
            adapt_to_pi=False,
            use_delta_joint_actions=False,
            repack_transforms=cfg._PER_REPACK_TRANSFORMS,
            action_sequence_keys=(
                "action",
                "observation.left_arm_state",
                "observation.right_arm_state",
                "observation.left_arm_state_hard",
                "observation.right_arm_state_hard",
                "observation.perception_qpos",
            ),
            extra_data_transforms=tx.Group(inputs=[tx.BuildRoleTrajectoryActionChunk()]),
        )
        schedule = optimizer.CosineDecaySchedule(
            warmup_steps=500, peak_lr=1e-5, decay_steps=20000, decay_lr=1e-6
        )
        if method == "rail":
            model = RailConfig(
                pi05=True,
                use_perception_expert=True,
                training_stage=3,
                role_token_count=0,
                per_action_context_tokens=0,
                perception_condition_mode="none",
                role_film_on_action=False,
                role_film_on_perception=False,
                role_switch_step=15000,
                role_loss_weight=1.0,
            )
        else:
            quantiles = {}
            if stats is not None:
                for src, name, width in (("actions", "action", 14), ("perception_qpos", "perception", 5)):
                    for key in ("q01", "q99"):
                        quantiles[name + "_" + key] = tuple(map(float, getattr(stats[src], key)[:width]))
            model = PERConfig(
                pi05=True,
                use_perception_expert=True,
                num_cond_tokens=0,
                perception_horizon=50,
                training_stage=3,
                perception_condition_mode="none",
                action_loss_mask_mode="all",
                perception_target_mode="perception_qpos",
                unified_stage1_steps=10000,
                unified_stage2_steps=15000,
                stage1_action_only=False,
                stage3_action_loss_mask_mode="all",
                stage3_perception_soft_loss_weight=0.0,
                stage3_action_observe_residual_loss_weight=0.0,
                joint_expert_attention_loss_weight=0.0,
                use_critic=True,
                critic_condition_token_mode="learned",
                per_action_context_tokens=0,
                motion_token_count=0,
                critic_mlp_layers=4,
                critic_mlp_width_mult=2,
                use_role_trajectory_condition=True,
                role_token_count=4,
                role_film_scale=0.05,
                role_film_on_perception=False,
                perception_train_start_step=15000,
                critic_predict_condition_start_step=15000,
                critic_flow_steps=16,
                critic_flow_loss_weight=0.05,
                critic_loss_start_step=0,
                alignment_start_step=15000,
                alignment_loss_weight=0.05,
                **quantiles,
            )
    return cfg.TrainConfig(
        name="rail_pi05_joint" if method == "rail" else method,
        exp_name="run",
        model=model,
        data=data,
        seed=seed,
        num_workers=workers,
        fsdp_devices=devices,
        batch_size=batch,
        num_train_steps=steps,
        save_interval=steps,
        keep_period=steps,
        save_train_state=False,
        checkpoint_base_dir=str(output or "./checkpoints"),
        lr_schedule=schedule,
        weight_loader=(
            weight_loaders.CheckpointWeightLoader(str(params))
            if params
            else weight_loaders.NoOpWeightLoader()
        ),
    )
