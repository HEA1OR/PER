# Adapted from openpi for PER.
"""Network dimensions and normalization metadata for PER and RAIL."""

import dataclasses
from typing import Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at


@dataclasses.dataclass(frozen=True)
class DualExpertConfig(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"
    perception_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore
    # If true, append a second diffusion expert (perception expert) after action expert.
    use_perception_expert: bool = False
    # Number of condition tokens extracted from action expert output and fed to perception expert.
    # Advanced PER configs may set this to 0 and rely on critic/latent tokens instead.
    num_cond_tokens: int = 5
    # Number of perception targets predicted by perception expert.
    perception_horizon: int = 5
    # 1: action-only pretrain; 2: action+perception with hard GT roles;
    # 3: action+perception with hard operate roles plus soft-GT observation losses.
    training_stage: int = 1
    # Overrides how perception expert receives action condition.
    # "stage": use training_stage; "gt": always GT action; "action": always action expert output;
    # "gt_then_action": use GT before perception_gt_cond_steps, then action expert output;
    # "none": do not feed action samples to perception expert.
    perception_condition_mode: Literal["stage", "gt", "action", "gt_then_action", "none"] = "stage"
    perception_gt_cond_steps: int = 0
    # "operate": action loss follows left/right critic GT masks; "all": train both arms.
    action_loss_mask_mode: Literal["operate", "all"] = "operate"
    # "action": perception target is an action subsample;
    # "perception_qpos": target is observation.perception_qpos, normalized by its own norm stats when present.
    perception_target_mode: Literal["action", "perception_qpos"] = "action"
    # Weights for action/perception diffusion losses.
    action_loss_weight: float = 1.0
    perception_loss_weight: float = 1.0
    # If > 0, steps before this value compute action loss only even when perception expert exists.
    unified_stage1_steps: int = 0
    # If > 0, steps at/after this value use stage-3 loss rules. If unset, training_stage is used.
    unified_stage2_steps: int = 0
    # Keep the first stage as action-only; this also disables action/perception interaction attention there.
    stage1_action_only: bool = True
    # Stage-specific action masks for the action objective.
    stage2_action_loss_mask_mode: Literal["operate", "all"] = "all"
    stage3_action_loss_mask_mode: Literal["operate", "all"] = "operate"
    # Weight of stage-3 soft-critic perception x0 loss.
    stage3_perception_soft_loss_weight: float = 1.0
    # Weight of (1 - soft critic) observation-arm action x0 residual loss in stage 3.
    stage3_action_observe_residual_loss_weight: float = 1.0
    # Scale action-loss gradients from the joint attention action output after stage 1.
    joint_expert_attention_loss_weight: float = 0.25
    # 0 means use the same diffusion step count as the action expert.
    perception_num_steps: int = 0
    # If true, perception loss uses a stop-gradient prefix KV cache, so it only updates perception branch params.
    isolate_perception_loss: bool = False
    # If true, instantiate a critic head over pooled VLM embeddings.
    use_critic: bool = False
    # If true, prepend two symbolic critic tokens to the action expert suffix.
    use_action_critic_condition: bool = False
    # If true, prepend critic condition tokens to the perception expert suffix too.
    use_perception_critic_condition: bool = False
    # "legacy_action_tokens" stores critic bits in action-dim coordinates before projection.
    # "learned" projects critic values + role id directly to expert token embeddings.
    critic_condition_token_mode: Literal["legacy_action_tokens", "learned"] = "legacy_action_tokens"
    # Number of learned latent query tokens prepended to the perception suffix.
    # The action expert deliberately has no latent query tokens, keeping it close
    # to the baseline pi05/PER action path.
    per_latent_query_tokens: int = 0
    # Optional critic-conditioned offset added to perception latent query tokens.
    # This reuses the learned critic-token projector, so it adds no new checkpoint leaves.
    per_latent_query_condition_mode: Literal["none", "hard_critic", "soft_critic", "soft_hard_critic"] = (
        "none"
    )
    per_latent_query_condition_scale: float = 0.25
    # Number of stop-gradient action hidden tokens exposed to the perception expert during training.
    per_action_context_tokens: int = 10
    # Motion tokens are built from frozen image embeddings: [e_t, e_t - e_t-k].
    use_motion_tokens: bool = False
    motion_token_count: int = 3
    motion_image_pairs: tuple[tuple[str, str], ...] = (
        ("base_0_rgb", "prev_base_0_rgb"),
        ("left_wrist_0_rgb", "prev_left_wrist_0_rgb"),
        ("right_wrist_0_rgb", "prev_right_wrist_0_rgb"),
    )
    # If true, train/sample action and perception suffixes in the same transformer call so
    # same-layer attention can exchange information between the two experts.
    per_joint_expert_attention: bool = False
    # If positive, add an x0-level soft-fusion loss for observation-arm dimensions:
    # critic * perception_expert + (1 - critic) * action_expert.
    perception_action_blend_loss_weight: float = 0.0
    # If true, inference returns the soft-fused observation trajectory as perception_interp.
    perception_soft_fusion: bool = False
    # Critic MLP hidden-layer count (not including output layer).
    # Legacy head uses 2 layers; set to 4 to double depth.
    critic_mlp_layers: int = 2
    # Critic hidden width multiplier relative to paligemma width.
    # Legacy head uses 1; set to 2 to double width.
    critic_mlp_width_mult: int = 1
    # Use critic as a short future role trajectory rather than a
    # single fixed role for the whole chunk.
    use_role_trajectory_condition: bool = False
    role_token_count: int = 4
    role_film_scale: float = 0.1
    role_film_on_action: bool = True
    role_film_on_perception: bool = True

    def __post_init__(self):
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)
        if self.num_cond_tokens < 0 or self.num_cond_tokens > 10:
            raise ValueError(f"num_cond_tokens must be in [0, 10], got {self.num_cond_tokens}")
        if self.perception_horizon < 1 or self.perception_horizon > self.action_horizon:
            raise ValueError(
                f"perception_horizon must be in [1, action_horizon], got {self.perception_horizon}"
            )
        if self.training_stage not in (1, 2, 3):
            raise ValueError(f"training_stage must be one of 1/2/3, got {self.training_stage}")
        if self.perception_condition_mode not in ("stage", "gt", "action", "gt_then_action", "none"):
            raise ValueError(
                "perception_condition_mode must be one of stage/gt/action/gt_then_action/none, "
                f"got {self.perception_condition_mode}"
            )
        if self.critic_condition_token_mode not in ("legacy_action_tokens", "learned"):
            raise ValueError(
                "critic_condition_token_mode must be one of legacy_action_tokens/learned, "
                f"got {self.critic_condition_token_mode}"
            )
        if self.per_latent_query_tokens < 0 or self.per_latent_query_tokens > 8:
            raise ValueError(f"per_latent_query_tokens must be in [0, 8], got {self.per_latent_query_tokens}")
        if self.per_latent_query_condition_mode not in (
            "none",
            "hard_critic",
            "soft_critic",
            "soft_hard_critic",
        ):
            raise ValueError(
                "per_latent_query_condition_mode must be one of none/hard_critic/soft_critic/soft_hard_critic, "
                f"got {self.per_latent_query_condition_mode}"
            )
        if self.per_latent_query_condition_mode != "none" and self.critic_condition_token_mode != "learned":
            raise ValueError(
                "per_latent_query_condition_mode requires critic_condition_token_mode='learned'."
            )
        if self.per_latent_query_condition_scale < 0:
            raise ValueError(
                "per_latent_query_condition_scale must be >= 0, "
                f"got {self.per_latent_query_condition_scale}"
            )
        if self.per_action_context_tokens < 0 or self.per_action_context_tokens > self.action_horizon:
            raise ValueError(
                "per_action_context_tokens must be in [0, action_horizon], "
                f"got {self.per_action_context_tokens}"
            )
        if self.motion_token_count < 0:
            raise ValueError(f"motion_token_count must be >= 0, got {self.motion_token_count}")
        if self.perception_action_blend_loss_weight < 0:
            raise ValueError(
                "perception_action_blend_loss_weight must be >= 0, "
                f"got {self.perception_action_blend_loss_weight}"
            )
        if self.per_joint_expert_attention and self.perception_condition_mode in ("action", "gt_then_action"):
            raise ValueError(
                "per_joint_expert_attention needs perception_condition_mode='none', 'gt', or stage-2 style conditioning; "
                f"got {self.perception_condition_mode!r}."
            )
        if self.perception_gt_cond_steps < 0:
            raise ValueError(f"perception_gt_cond_steps must be >= 0, got {self.perception_gt_cond_steps}")
        if self.unified_stage1_steps < 0:
            raise ValueError(f"unified_stage1_steps must be >= 0, got {self.unified_stage1_steps}")
        if self.unified_stage2_steps < 0:
            raise ValueError(f"unified_stage2_steps must be >= 0, got {self.unified_stage2_steps}")
        if (
            self.unified_stage2_steps
            and self.unified_stage1_steps
            and self.unified_stage2_steps < self.unified_stage1_steps
        ):
            raise ValueError(
                "unified_stage2_steps must be >= unified_stage1_steps when both are set, "
                f"got {self.unified_stage2_steps} < {self.unified_stage1_steps}"
            )
        if self.action_loss_mask_mode not in ("operate", "all"):
            raise ValueError(
                f"action_loss_mask_mode must be one of operate/all, got {self.action_loss_mask_mode}"
            )
        if self.stage2_action_loss_mask_mode not in ("operate", "all"):
            raise ValueError(
                "stage2_action_loss_mask_mode must be one of operate/all, "
                f"got {self.stage2_action_loss_mask_mode}"
            )
        if self.stage3_action_loss_mask_mode not in ("operate", "all"):
            raise ValueError(
                "stage3_action_loss_mask_mode must be one of operate/all, "
                f"got {self.stage3_action_loss_mask_mode}"
            )
        if self.stage3_perception_soft_loss_weight < 0:
            raise ValueError(
                "stage3_perception_soft_loss_weight must be >= 0, "
                f"got {self.stage3_perception_soft_loss_weight}"
            )
        if self.stage3_action_observe_residual_loss_weight < 0:
            raise ValueError(
                "stage3_action_observe_residual_loss_weight must be >= 0, "
                f"got {self.stage3_action_observe_residual_loss_weight}"
            )
        if self.joint_expert_attention_loss_weight < 0:
            raise ValueError(
                "joint_expert_attention_loss_weight must be >= 0, "
                f"got {self.joint_expert_attention_loss_weight}"
            )
        if self.perception_num_steps < 0:
            raise ValueError(f"perception_num_steps must be >= 0, got {self.perception_num_steps}")
        if self.perception_target_mode not in ("action", "perception_qpos"):
            raise ValueError(
                "perception_target_mode must be one of action/perception_qpos, "
                f"got {self.perception_target_mode}"
            )
        if self.critic_mlp_layers < 1:
            raise ValueError(f"critic_mlp_layers must be >= 1, got {self.critic_mlp_layers}")
        if self.critic_mlp_width_mult < 1:
            raise ValueError(f"critic_mlp_width_mult must be >= 1, got {self.critic_mlp_width_mult}")
        if self.role_token_count < 0 or self.role_token_count > self.action_horizon:
            raise ValueError(f"role_token_count must be in [0, action_horizon], got {self.role_token_count}")
        if self.role_film_scale < 0:
            raise ValueError(f"role_film_scale must be >= 0, got {self.role_film_scale}")

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                motion_images={
                    "prev_base_0_rgb": image_spec,
                    "prev_left_wrist_0_rgb": image_spec,
                    "prev_right_wrist_0_rgb": image_spec,
                },
                motion_image_masks={
                    "prev_base_0_rgb": image_mask_spec,
                    "prev_left_wrist_0_rgb": image_mask_spec,
                    "prev_right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
                left_arm_state=jax.ShapeDtypeStruct([batch_size], jnp.float32),
                right_arm_state=jax.ShapeDtypeStruct([batch_size], jnp.float32),
                left_arm_state_hard=jax.ShapeDtypeStruct([batch_size], jnp.float32),
                right_arm_state_hard=jax.ShapeDtypeStruct([batch_size], jnp.float32),
                left_arm_dim=jax.ShapeDtypeStruct([batch_size], jnp.float32),
                right_arm_dim=jax.ShapeDtypeStruct([batch_size], jnp.float32),
                perception_arm_dim=jax.ShapeDtypeStruct([batch_size], jnp.float32),
                perception_qpos=jax.ShapeDtypeStruct([batch_size, 5], jnp.float32),
                role_trajectory=jax.ShapeDtypeStruct([batch_size, self.action_horizon, 2], jnp.float32),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec


@dataclasses.dataclass(frozen=True)
class PERConfig(DualExpertConfig):
    perception_horizon: int = 50
    use_local_critic_token: bool = False
    perception_train_start_step: int = 10_000
    critic_predict_condition_start_step: int = 15_000
    alignment_start_step: int = 15_000
    alignment_loss_weight: float = 0.05
    action_q01: tuple[float, ...] = ()
    action_q99: tuple[float, ...] = ()
    perception_q01: tuple[float, ...] = ()
    perception_q99: tuple[float, ...] = ()
    critic_flow_width: int = 256
    critic_flow_layers: int = 3
    critic_flow_steps: int = 4
    critic_flow_loss_weight: float = 0.5
    critic_loss_start_step: int = 15_000
    critic_condition_before_suffix: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.action_q01 and len(self.action_q01) != 14:
            raise ValueError("action_q01 must contain the 14 physical Aloha action dimensions")
        if self.action_q99 and len(self.action_q99) != 14:
            raise ValueError("action_q99 must contain the 14 physical Aloha action dimensions")
        if self.perception_q01 and len(self.perception_q01) != 5:
            raise ValueError("perception_q01 must contain five spherical dimensions")
        if self.perception_q99 and len(self.perception_q99) != 5:
            raise ValueError("perception_q99 must contain five spherical dimensions")
        if self.critic_flow_width < 32:
            raise ValueError("critic_flow_width must be at least 32")
        if self.critic_flow_layers < 1:
            raise ValueError("critic_flow_layers must be positive")
        if self.critic_flow_steps < 1:
            raise ValueError("critic_flow_steps must be positive")
        if self.critic_flow_loss_weight < 0:
            raise ValueError("critic_flow_loss_weight must be non-negative")
        if self.critic_loss_start_step < 0:
            raise ValueError("critic_loss_start_step must be non-negative")

    def create(self, rng):
        from openpi.models.per import PER

        return PER(self, rngs=nnx.Rngs(rng))
