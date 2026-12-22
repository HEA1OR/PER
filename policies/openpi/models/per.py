# Adapted from openpi for PER.
"""PER. Roles and relative viewpoints condition one bimanual action chunk."""

from openpi.models.aloha_spherical_fk import observer_spherical_from_actions, wrapped_spherical_residual
import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models.per_config import PERConfig
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


def _interp_one_batch(actions: at.Float[at.Array, "s d"], source_t, target_t):
    """Linear interpolation of one action sequence in time."""

    def interp_dim(x: at.Float[at.Array, "s"]) -> at.Float[at.Array, "t"]:
        return jnp.interp(target_t, source_t, x)

    return jax.vmap(interp_dim, in_axes=1, out_axes=1)(actions)


def soft_critic_perception_weights(roles, *, action_dim: int, per_arm_dim: int):
    """Expand [left, right] soft roles into per-arm perception feature weights."""
    if per_arm_dim <= 0 or 2 * per_arm_dim > action_dim:
        raise ValueError(
            f"per_arm_dim must be positive and fit twice in action_dim, got {per_arm_dim=} {action_dim=}"
        )
    dim_index = jnp.arange(action_dim)
    left = (dim_index < per_arm_dim).astype(roles.dtype)
    right = jnp.logical_and(dim_index >= per_arm_dim, dim_index < 2 * per_arm_dim).astype(roles.dtype)
    return roles[..., 0, None] * left + roles[..., 1, None] * right


class DualExpertBase(_model.BaseModel):
    def __init__(self, config: PERConfig, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        self.use_perception_expert = config.use_perception_expert
        self.use_critic = config.use_critic
        self.use_action_critic_condition = config.use_action_critic_condition
        self.use_perception_critic_condition = config.use_perception_critic_condition
        self.critic_condition_token_mode = config.critic_condition_token_mode
        self.per_latent_query_tokens = config.per_latent_query_tokens
        self.per_latent_query_condition_mode = config.per_latent_query_condition_mode
        self.per_latent_query_condition_scale = config.per_latent_query_condition_scale
        self.per_action_context_tokens = config.per_action_context_tokens
        self.per_joint_expert_attention = config.per_joint_expert_attention
        self.perception_action_blend_loss_weight = config.perception_action_blend_loss_weight
        self.perception_soft_fusion = config.perception_soft_fusion
        self.use_motion_tokens = config.use_motion_tokens
        self.motion_token_count = config.motion_token_count
        self.motion_image_pairs = config.motion_image_pairs
        self.use_role_trajectory_condition = config.use_role_trajectory_condition
        self.role_token_count = config.role_token_count
        self.role_film_scale = config.role_film_scale
        self.role_film_on_action = config.role_film_on_action
        self.role_film_on_perception = config.role_film_on_perception
        self.num_cond_tokens = config.num_cond_tokens
        self.perception_horizon = config.perception_horizon
        self.training_stage = config.training_stage
        self.perception_condition_mode = config.perception_condition_mode
        self.perception_gt_cond_steps = config.perception_gt_cond_steps
        self.action_loss_mask_mode = config.action_loss_mask_mode
        self.perception_target_mode = config.perception_target_mode
        self.action_loss_weight = config.action_loss_weight
        self.perception_loss_weight = config.perception_loss_weight
        self.unified_stage1_steps = config.unified_stage1_steps
        self.unified_stage2_steps = config.unified_stage2_steps
        self.stage1_action_only = config.stage1_action_only
        self.stage2_action_loss_mask_mode = config.stage2_action_loss_mask_mode
        self.stage3_action_loss_mask_mode = config.stage3_action_loss_mask_mode
        self.stage3_perception_soft_loss_weight = config.stage3_perception_soft_loss_weight
        self.stage3_action_observe_residual_loss_weight = config.stage3_action_observe_residual_loss_weight
        self.joint_expert_attention_loss_weight = config.joint_expert_attention_loss_weight
        self.perception_num_steps = config.perception_num_steps
        self.isolate_perception_loss = config.isolate_perception_loss

        if self.use_perception_expert and not self.pi05:
            raise ValueError("Perception expert is currently supported only when pi05=True.")

        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)

        llm_configs = [paligemma_config, action_expert_config]
        use_adarms = [False, True] if config.pi05 else [False, False]

        if self.use_perception_expert:
            perception_expert_config = _gemma.get_config(config.perception_expert_variant)
            llm_configs.append(perception_expert_config)
            use_adarms.append(config.pi05)
        else:
            perception_expert_config = None
            self.perception_horizon = 0

        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=llm_configs,
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=use_adarms)
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)

        # Action expert projections.
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            # Keep the same names as the upstream pi05 action expert so pi05_base
            # checkpoints load these leaves directly.
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(
                2 * action_expert_config.width, action_expert_config.width, rngs=rngs
            )
            self.action_time_mlp_out = nnx.Linear(
                action_expert_config.width, action_expert_config.width, rngs=rngs
            )
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        if self.critic_condition_token_mode == "learned":
            self.action_critic_token_proj = nnx.Linear(3, action_expert_config.width, rngs=rngs)
        if self.use_role_trajectory_condition:
            self.action_role_token_proj = nnx.Linear(3, action_expert_config.width, rngs=rngs)
            self.action_role_film_proj = nnx.Linear(2, 2 * action_expert_config.width, rngs=rngs)
        # Perception expert projections and cond structure.
        if self.use_perception_expert:
            assert perception_expert_config is not None
            self.cond_mlp_in = nnx.Linear(config.action_dim, perception_expert_config.width, rngs=rngs)
            self.cond_mlp_out = nnx.Linear(
                perception_expert_config.width, perception_expert_config.width, rngs=rngs
            )
            self.cond_end_proj = nnx.Linear(1, perception_expert_config.width, rngs=rngs)
            self.perception_in_proj = nnx.Linear(config.action_dim, perception_expert_config.width, rngs=rngs)
            self.perception_out_proj = nnx.Linear(
                perception_expert_config.width, config.action_dim, rngs=rngs
            )
            if self.critic_condition_token_mode == "learned":
                self.perception_critic_token_proj = nnx.Linear(3, perception_expert_config.width, rngs=rngs)
            if self.use_role_trajectory_condition:
                self.perception_role_token_proj = nnx.Linear(3, perception_expert_config.width, rngs=rngs)
                self.perception_role_film_proj = nnx.Linear(2, 2 * perception_expert_config.width, rngs=rngs)
            if self.per_latent_query_tokens > 0:
                self.perception_latent_query_proj = nnx.Linear(
                    self.per_latent_query_tokens, perception_expert_config.width, rngs=rngs
                )
            if self.use_motion_tokens and self.motion_token_count > 0:
                self.motion_token_proj = nnx.Linear(
                    2 * paligemma_config.width, perception_expert_config.width, rngs=rngs
                )
            if config.pi05:
                self.perception_time_mlp_in = nnx.Linear(
                    perception_expert_config.width, perception_expert_config.width, rngs=rngs
                )
                self.perception_time_mlp_out = nnx.Linear(
                    perception_expert_config.width, perception_expert_config.width, rngs=rngs
                )

        # Optional critic head over pooled VLM prefix embeddings.
        if self.use_critic:
            critic_hidden = paligemma_config.width * int(config.critic_mlp_width_mult)
            critic_layers = int(config.critic_mlp_layers)
            self._critic_legacy_head = critic_layers == 2 and int(config.critic_mlp_width_mult) == 1
            self.critic_in = nnx.Linear(paligemma_config.width, critic_hidden, rngs=rngs)
            if self._critic_legacy_head:
                # Keep legacy names for backward compatibility with older critic checkpoints.
                self.critic_mid = nnx.Linear(critic_hidden, critic_hidden // 2, rngs=rngs)
                self.critic_out = nnx.Linear(critic_hidden // 2, 2, rngs=rngs)
                if self.use_role_trajectory_condition:
                    self.critic_sequence_out = nnx.Linear(
                        critic_hidden // 2, config.action_horizon * 2, rngs=rngs
                    )
            else:
                self.critic_hidden_layers = nnx.Dict(
                    {
                        f"layer_{i}": nnx.Linear(critic_hidden, critic_hidden, rngs=rngs)
                        for i in range(max(critic_layers - 1, 0))
                    }
                )
                self.critic_out = nnx.Linear(critic_hidden, 2, rngs=rngs)
                if self.use_role_trajectory_condition:
                    self.critic_sequence_out = nnx.Linear(critic_hidden, config.action_horizon * 2, rngs=rngs)

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    def _expert_inputs(self, prefix_tokens, action_tokens, perception_tokens=None):
        if self.use_perception_expert:
            return [prefix_tokens, action_tokens, perception_tokens]
        return [prefix_tokens, action_tokens]

    def _adarms_inputs(self, action_cond=None, perception_cond=None):
        if self.use_perception_expert:
            return [None, action_cond, perception_cond]
        return [None, action_cond]

    def _symbolic_critic_condition(
        self,
        obs: _model.Observation,
        critic_scores: at.Float[at.Array, "b 2"] | None = None,
    ) -> at.Float[at.Array, "b 2"]:
        batch_size = obs.state.shape[0]
        if critic_scores is not None:
            scores = jnp.asarray(critic_scores, dtype=obs.state.dtype)
            if scores.ndim == 3:
                scores = scores[:, 0, :]
            return (scores >= 0.5).astype(obs.state.dtype)

        if obs.left_arm_state_hard is not None and obs.right_arm_state_hard is not None:
            left = jnp.ravel(jnp.asarray(obs.left_arm_state_hard, dtype=obs.state.dtype))
            right = jnp.ravel(jnp.asarray(obs.right_arm_state_hard, dtype=obs.state.dtype))
        elif obs.left_arm_state is not None and obs.right_arm_state is not None:
            left = (jnp.ravel(jnp.asarray(obs.left_arm_state)) >= 0.5).astype(obs.state.dtype)
            right = (jnp.ravel(jnp.asarray(obs.right_arm_state)) >= 0.5).astype(obs.state.dtype)
        else:
            left = jnp.zeros((batch_size,), dtype=obs.state.dtype)
            right = jnp.zeros((batch_size,), dtype=obs.state.dtype)
        return jnp.stack([left, right], axis=-1)

    def _soft_critic_condition(
        self,
        obs: _model.Observation,
        critic_scores: at.Float[at.Array, "b 2"] | None = None,
    ) -> at.Float[at.Array, "b 2"]:
        if critic_scores is not None:
            scores = jnp.asarray(critic_scores, dtype=obs.state.dtype)
            if scores.ndim == 3:
                scores = scores[:, 0, :]
            return jnp.clip(scores, 0.0, 1.0)
        if obs.left_arm_state is not None and obs.right_arm_state is not None:
            left = jnp.ravel(jnp.asarray(obs.left_arm_state, dtype=obs.state.dtype))
            right = jnp.ravel(jnp.asarray(obs.right_arm_state, dtype=obs.state.dtype))
            return jnp.clip(jnp.stack([left, right], axis=-1), 0.0, 1.0)
        if getattr(obs, "role_trajectory", None) is not None:
            roles = jnp.asarray(obs.role_trajectory, dtype=obs.state.dtype)
            return jnp.clip(roles[:, 0, :], 0.0, 1.0)
        return self._symbolic_critic_condition(obs).astype(obs.state.dtype)

    def _role_trajectory_condition(
        self,
        obs: _model.Observation,
        *,
        horizon: int,
        critic_scores: at.Float[at.Array, "b 2"] | at.Float[at.Array, "b h 2"] | None = None,
        use_soft: bool = True,
        dtype=None,
    ) -> at.Float[at.Array, "b h 2"]:
        if critic_scores is not None:
            scores = jnp.asarray(critic_scores, dtype=dtype or obs.state.dtype)
            scores = jnp.clip(scores, 0.0, 1.0) if use_soft else (scores >= 0.5).astype(scores.dtype)
            if scores.ndim == 2:
                return jnp.broadcast_to(scores[:, None, :], (scores.shape[0], horizon, 2))
            if scores.shape[1] == horizon:
                return scores
            idx = self._uniform_indices(scores.shape[1], horizon)
            return jnp.take(scores, idx, axis=1)

        if getattr(obs, "role_trajectory", None) is not None:
            roles = jnp.asarray(obs.role_trajectory, dtype=dtype or obs.state.dtype)
            roles = jnp.clip(roles, 0.0, 1.0) if use_soft else (roles >= 0.5).astype(roles.dtype)
            if roles.shape[1] == horizon:
                return roles
            idx = self._uniform_indices(roles.shape[1], horizon)
            return jnp.take(roles, idx, axis=1)

        scores = self._soft_critic_condition(obs).astype(dtype or obs.state.dtype)
        if not use_soft:
            scores = (scores >= 0.5).astype(scores.dtype)
        return jnp.broadcast_to(scores[:, None, :], (scores.shape[0], horizon, 2))

    def _role_trajectory_tokens(
        self,
        obs: _model.Observation,
        *,
        dtype,
        projector: nnx.Linear,
        critic_scores: at.Float[at.Array, "b 2"] | at.Float[at.Array, "b h 2"] | None = None,
    ) -> at.Float[at.Array, "b r d"]:
        if not self.use_role_trajectory_condition or self.role_token_count <= 0:
            batch_size = obs.state.shape[0]
            return jnp.zeros((batch_size, 0, projector.out_features), dtype=dtype)

        roles = self._role_trajectory_condition(
            obs,
            horizon=self.action_horizon,
            critic_scores=critic_scores,
            use_soft=True,
            dtype=dtype,
        )
        idx = self._uniform_indices(self.action_horizon, self.role_token_count)
        roles = jnp.take(roles, idx, axis=1)
        if self.role_token_count == 1:
            pos = jnp.zeros((1,), dtype=dtype)
        else:
            pos = jnp.linspace(0.0, 1.0, self.role_token_count, dtype=dtype)
        pos = jnp.broadcast_to(pos[None, :, None], (roles.shape[0], self.role_token_count, 1))
        return projector(jnp.concatenate([roles, pos], axis=-1))

    def _apply_role_film(
        self,
        tokens: at.Float[at.Array, "b s d"],
        obs: _model.Observation,
        *,
        projector: nnx.Linear,
        critic_scores: at.Float[at.Array, "b 2"] | at.Float[at.Array, "b h 2"] | None = None,
    ) -> at.Float[at.Array, "b s d"]:
        if not self.use_role_trajectory_condition or self.role_film_scale <= 0:
            return tokens
        roles = self._role_trajectory_condition(
            obs,
            horizon=tokens.shape[1],
            critic_scores=critic_scores,
            use_soft=True,
            dtype=tokens.dtype,
        )
        gamma_beta = projector(roles)
        gamma, beta = jnp.split(gamma_beta, 2, axis=-1)
        scale = jnp.asarray(self.role_film_scale, dtype=tokens.dtype)
        gamma = scale * jnp.tanh(gamma)
        beta = scale * jnp.tanh(beta)
        return tokens * (1.0 + gamma) + beta

    def _critic_condition_action_tokens(
        self,
        obs: _model.Observation,
        *,
        dtype,
        critic_scores: at.Float[at.Array, "b 2"] | None = None,
    ) -> at.Float[at.Array, "b 2 d"]:
        critic = self._soft_critic_condition(obs, critic_scores=critic_scores).astype(dtype)
        tokens = jnp.zeros((critic.shape[0], 2, self.action_dim), dtype=dtype)
        tokens = tokens.at[:, 0, 0].set(critic[:, 0])
        if self.action_dim > 1:
            tokens = tokens.at[:, 1, 1].set(critic[:, 1])
        else:
            tokens = tokens.at[:, 1, 0].set(critic[:, 1])
        return tokens

    def _critic_condition_embedding_tokens(
        self,
        obs: _model.Observation,
        *,
        dtype,
        projector: nnx.Linear,
        critic_scores: at.Float[at.Array, "b 2"] | None = None,
        use_soft: bool = False,
    ) -> at.Float[at.Array, "b 2 d"]:
        if use_soft:
            critic = self._soft_critic_condition(obs, critic_scores=critic_scores).astype(dtype)
        else:
            critic = self._symbolic_critic_condition(obs, critic_scores=critic_scores).astype(dtype)
        role = jnp.asarray([0.0, 1.0], dtype=dtype)[None, :, None]
        role = jnp.broadcast_to(role, (critic.shape[0], 2, 1))
        critic_pair = jnp.broadcast_to(critic[:, None, :], (critic.shape[0], 2, 2))
        return projector(jnp.concatenate([critic_pair, role], axis=-1))

    def _resize_token_count(
        self,
        tokens: at.Float[at.Array, "b s d"],
        target_len: int,
    ) -> at.Float[at.Array, "b n d"]:
        if tokens.shape[1] == target_len:
            return tokens
        idx = self._uniform_indices(tokens.shape[1], target_len)
        return jnp.take(tokens, idx, axis=1)

    def _latent_query_tokens(
        self,
        obs: _model.Observation,
        *,
        batch_size: int,
        dtype,
        projector: nnx.Linear,
        critic_scores: at.Float[at.Array, "b 2"] | None = None,
        condition_projector: nnx.Linear | None = None,
    ) -> at.Float[at.Array, "b n d"]:
        basis = jnp.eye(self.per_latent_query_tokens, dtype=dtype)[None, :, :]
        basis = jnp.broadcast_to(
            basis, (batch_size, self.per_latent_query_tokens, self.per_latent_query_tokens)
        )
        query_tokens = projector(basis)

        if (
            self.per_latent_query_condition_mode == "none"
            or self.per_latent_query_condition_scale <= 0
            or condition_projector is None
        ):
            return query_tokens

        hard_tokens = self._critic_condition_embedding_tokens(
            obs,
            dtype=dtype,
            projector=condition_projector,
            critic_scores=critic_scores,
            use_soft=False,
        )
        mode = self.per_latent_query_condition_mode
        if mode == "hard_critic":
            condition_tokens = hard_tokens
        else:
            soft_tokens = self._critic_condition_embedding_tokens(
                obs,
                dtype=dtype,
                projector=condition_projector,
                critic_scores=critic_scores,
                use_soft=True,
            )
            if mode == "soft_critic":
                condition_tokens = soft_tokens
            elif mode == "soft_hard_critic":
                condition_tokens = 0.5 * (hard_tokens + soft_tokens)
            else:
                raise ValueError(f"Unsupported per_latent_query_condition_mode={mode!r}")

        condition_tokens = self._resize_token_count(condition_tokens, self.per_latent_query_tokens)
        return query_tokens + float(self.per_latent_query_condition_scale) * condition_tokens

    def _motion_condition_tokens(
        self,
        obs: _model.Observation,
        *,
        dtype,
    ) -> tuple[at.Float[at.Array, "b m d"], at.Bool[at.Array, "b m"]]:
        if (
            not self.use_motion_tokens
            or self.motion_token_count <= 0
            or obs.motion_images is None
            or obs.motion_image_masks is None
        ):
            batch_size = obs.state.shape[0]
            width = self.perception_in_proj.out_features
            return (
                jnp.zeros((batch_size, 0, width), dtype=dtype),
                jnp.zeros((batch_size, 0), dtype=jnp.bool_),
            )

        tokens = []
        masks = []
        for current_key, previous_key in self.motion_image_pairs[: self.motion_token_count]:
            if current_key not in obs.images or previous_key not in obs.motion_images:
                continue
            current_tokens, _ = self.PaliGemma.img(obs.images[current_key], train=False)
            previous_tokens, _ = self.PaliGemma.img(obs.motion_images[previous_key], train=False)
            current_emb = jax.lax.stop_gradient(jnp.mean(current_tokens, axis=1))
            previous_emb = jax.lax.stop_gradient(jnp.mean(previous_tokens, axis=1))
            motion_emb = jnp.concatenate([current_emb, current_emb - previous_emb], axis=-1).astype(dtype)
            tokens.append(self.motion_token_proj(motion_emb)[:, None, :])
            current_mask = obs.image_masks.get(current_key, jnp.ones(obs.state.shape[:-1], dtype=jnp.bool_))
            previous_mask = obs.motion_image_masks.get(
                previous_key, jnp.ones(obs.state.shape[:-1], dtype=jnp.bool_)
            )
            masks.append(jnp.logical_and(current_mask, previous_mask)[:, None])

        if not tokens:
            batch_size = obs.state.shape[0]
            width = self.perception_in_proj.out_features
            return (
                jnp.zeros((batch_size, 0, width), dtype=dtype),
                jnp.zeros((batch_size, 0), dtype=jnp.bool_),
            )
        return jnp.concatenate(tokens, axis=1), jnp.concatenate(masks, axis=1)

    def _critic_gt_observe_roles(
        self, obs: _model.Observation
    ) -> tuple[at.Bool[at.Array, "b"], at.Bool[at.Array, "b"]]:
        critic = self._symbolic_critic_condition(obs)
        return critic[:, 0] >= 0.5, critic[:, 1] >= 0.5

    @staticmethod
    def _sample_diffusion_time(rng: at.KeyArrayLike, batch_shape):
        return jax.random.beta(rng, 1.5, 1, batch_shape) * 0.999 + 0.001

    @staticmethod
    def _make_noisy_actions(
        noise_rng: at.KeyArrayLike,
        time: at.Float[at.Array, " b"],
        actions: _model.Actions,
    ) -> tuple[_model.Actions, _model.Actions]:
        noise = jax.random.normal(noise_rng, actions.shape)
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        return x_t, u_t

    def _time_embedding(
        self,
        timestep: at.Float[at.Array, " b"],
        out_dim: int,
        mlp_in: nnx.Linear,
        mlp_out: nnx.Linear,
    ) -> at.Float[at.Array, "b emb"]:
        time_emb = posemb_sincos(timestep, out_dim, min_period=4e-3, max_period=4.0)
        time_emb = mlp_in(time_emb)
        time_emb = nnx.swish(time_emb)
        time_emb = mlp_out(time_emb)
        time_emb = nnx.swish(time_emb)
        return time_emb

    @staticmethod
    def _uniform_indices(seq_len: int, target_len: int) -> at.Int[at.Array, " n"]:
        if target_len == 1:
            return jnp.zeros((1,), dtype=jnp.int32)
        return jnp.round(jnp.linspace(0, seq_len - 1, target_len)).astype(jnp.int32)

    def _subsample_actions(
        self,
        actions: at.Float[at.Array, "b h d"],
        target_len: int,
    ) -> at.Float[at.Array, "b n d"]:
        idx = self._uniform_indices(actions.shape[1], target_len)
        return jnp.take(actions, idx, axis=1)

    def _subsample_tokens(
        self,
        tokens: at.Float[at.Array, "b h d"],
        target_len: int,
    ) -> at.Float[at.Array, "b n d"]:
        if target_len <= 0:
            return tokens[:, :0, :]
        idx = self._uniform_indices(tokens.shape[1], target_len)
        return jnp.take(tokens, idx, axis=1)

    def _interpolate_actions(
        self,
        actions: at.Float[at.Array, "b s d"],
        target_len: int,
    ) -> at.Float[at.Array, "b t d"]:
        source_len = actions.shape[1]
        if source_len == target_len:
            return actions
        source_t = jnp.linspace(0.0, 1.0, source_len, dtype=actions.dtype)
        target_t = jnp.linspace(0.0, 1.0, target_len, dtype=actions.dtype)
        return jax.vmap(lambda x: _interp_one_batch(x, source_t, target_t))(actions)

    def _state_dim_masks(
        self,
        obs: _model.Observation,
        *,
        action_loss_mask_mode: str | None = None,
    ) -> tuple[at.Float[at.Array, "b d"], at.Float[at.Array, "b ph d"]]:
        """Build per-dimension masks for operate-action loss and observe-perception loss."""
        batch_size = obs.state.shape[0]

        # Action layout in padded 32-D vector:
        #   left action dims  -> [0, left_arm_dim + 1)   (+1 for gripper)
        #   right action dims -> [left_arm_dim + 1, left_arm_dim + 1 + right_arm_dim + 1)
        left_action_dim = (
            jnp.ravel(jnp.asarray(obs.left_arm_dim).astype(jnp.int32)) + 1
            if obs.left_arm_dim is not None
            else jnp.full((batch_size,), 7, dtype=jnp.int32)
        )
        left_action_dim = jnp.clip(left_action_dim, 0, self.action_dim)
        right_action_dim = (
            jnp.ravel(jnp.asarray(obs.right_arm_dim).astype(jnp.int32)) + 1
            if obs.right_arm_dim is not None
            else jnp.full((batch_size,), 7, dtype=jnp.int32)
        )
        right_action_dim = jnp.clip(right_action_dim, 0, self.action_dim - left_action_dim)

        # Perception layout in padded 32-D vector:
        #   left observe dims  -> [0, perception_arm_dim)
        #   right observe dims -> [perception_arm_dim, 2 * perception_arm_dim)
        # `perception_arm_dim` is the per-arm observation feature dimension.
        per_arm_dim = (
            jnp.ravel(jnp.asarray(obs.perception_arm_dim).astype(jnp.int32))
            if obs.perception_arm_dim is not None
            else jnp.full((batch_size,), 5, dtype=jnp.int32)
        )
        per_arm_dim = jnp.clip(per_arm_dim, 0, self.action_dim // 2)

        dim_idx = jnp.arange(self.action_dim)[None, :]
        action_left_mask = dim_idx < left_action_dim[:, None]
        action_right_start = left_action_dim[:, None]
        action_right_end = action_right_start + right_action_dim[:, None]
        action_right_mask = jnp.logical_and(dim_idx >= action_right_start, dim_idx < action_right_end)
        perception_left_mask = dim_idx < per_arm_dim[:, None]
        perception_right_start = per_arm_dim[:, None]
        perception_right_end = perception_right_start + per_arm_dim[:, None]
        perception_right_mask = jnp.logical_and(
            dim_idx >= perception_right_start, dim_idx < perception_right_end
        )

        left_observe, right_observe = self._critic_gt_observe_roles(obs)
        left_operate = jnp.logical_not(left_observe)
        right_operate = jnp.logical_not(right_observe)

        mode = self.action_loss_mask_mode if action_loss_mask_mode is None else action_loss_mask_mode
        if mode == "all":
            action_dim_mask = jnp.logical_or(action_left_mask, action_right_mask)
        else:
            action_dim_mask = jnp.logical_or(
                jnp.logical_and(action_left_mask, left_operate[:, None]),
                jnp.logical_and(action_right_mask, right_operate[:, None]),
            )
        perception_left_observe, perception_right_observe = self._perception_supervision_roles(obs)
        perception_dim_mask = jnp.logical_or(
            jnp.logical_and(perception_left_mask[:, None, :], perception_left_observe[:, :, None]),
            jnp.logical_and(perception_right_mask[:, None, :], perception_right_observe[:, :, None]),
        )
        return action_dim_mask.astype(jnp.float32), perception_dim_mask.astype(jnp.float32)

    def _perception_blend_dim_weights(
        self,
        obs: _model.Observation,
        critic_scores: at.Float[at.Array, "b 2"] | None = None,
    ) -> at.Float[at.Array, "b d"]:
        """Per-dimension soft weight for perception-vs-action fusion."""
        batch_size = obs.state.shape[0]
        scores = self._soft_critic_condition(obs, critic_scores=critic_scores).astype(obs.state.dtype)
        scores = jnp.clip(scores, 0.0, 1.0)
        per_arm_dim = (
            jnp.ravel(jnp.asarray(obs.perception_arm_dim).astype(jnp.int32))
            if obs.perception_arm_dim is not None
            else jnp.full((batch_size,), 5, dtype=jnp.int32)
        )
        per_arm_dim = jnp.clip(per_arm_dim, 0, self.action_dim // 2)

        dim_idx = jnp.arange(self.action_dim)[None, :]
        left_mask = dim_idx < per_arm_dim[:, None]
        right_mask = jnp.logical_and(dim_idx >= per_arm_dim[:, None], dim_idx < 2 * per_arm_dim[:, None])
        weights = jnp.zeros((batch_size, self.action_dim), dtype=obs.state.dtype)
        weights = weights + left_mask.astype(weights.dtype) * scores[:, 0:1]
        weights = weights + right_mask.astype(weights.dtype) * scores[:, 1:2]
        return weights

    def _blend_perception_with_action(
        self,
        obs: _model.Observation,
        action_x0: at.Float[at.Array, "b h d"],
        perception_x0_or_interp: at.Float[at.Array, "b h d"],
        critic_scores: at.Float[at.Array, "b 2"] | None = None,
    ) -> at.Float[at.Array, "b h d"]:
        weights = self._perception_blend_dim_weights(obs, critic_scores=critic_scores).astype(action_x0.dtype)
        return perception_x0_or_interp * weights[:, None, :] + action_x0 * (1.0 - weights[:, None, :])

    def _perception_supervision_roles(self, obs):
        hard = getattr(obs, "role_trajectory_hard", None)
        if hard is None:
            if getattr(obs, "role_trajectory", None) is not None:
                raise ValueError("PER perception supervision requires the true future hard role sequence")
            left, right = self._critic_gt_observe_roles(obs)
            return (
                jnp.repeat(left[:, None], self.perception_horizon, axis=1),
                jnp.repeat(right[:, None], self.perception_horizon, axis=1),
            )
        hard = jnp.asarray(hard)
        sampled = self._subsample_actions(hard, self.perception_horizon)
        valid = getattr(obs, "role_trajectory_valid", None)
        if valid is None:
            valid = jnp.ones(hard.shape[:2], dtype=jnp.bool_)
        indices = self._uniform_indices(hard.shape[1], self.perception_horizon)
        valid = jnp.take(jnp.asarray(valid, dtype=jnp.bool_), indices, axis=1)
        return jnp.logical_and(sampled[:, :, 0] >= 0.5, valid), jnp.logical_and(
            sampled[:, :, 1] >= 0.5, valid
        )

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    @at.typecheck
    def embed_action_suffix(
        self,
        obs: _model.Observation,
        noisy_actions: _model.Actions,
        timestep: at.Float[at.Array, " b"],
        critic_scores=None,
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        if self.use_action_critic_condition:
            if self.critic_condition_token_mode == "learned":
                critic_tokens = self._critic_condition_embedding_tokens(
                    obs,
                    dtype=noisy_actions.dtype,
                    projector=self.action_critic_token_proj,
                    critic_scores=critic_scores,
                    use_soft=True,
                )
            else:
                critic_action_tokens = self._critic_condition_action_tokens(
                    obs,
                    dtype=noisy_actions.dtype,
                    critic_scores=critic_scores,
                )
                critic_tokens = self.action_in_proj(critic_action_tokens)
            tokens.append(critic_tokens)
            input_mask.append(jnp.ones(critic_tokens.shape[:2], dtype=jnp.bool_))
            # Two critic tokens form one visible conditioning block before actions.
            ar_mask += [True, False]

        if self.use_role_trajectory_condition and self.role_token_count > 0:
            role_tokens = self._role_trajectory_tokens(
                obs,
                dtype=noisy_actions.dtype,
                projector=self.action_role_token_proj,
                critic_scores=critic_scores,
            )
            tokens.append(role_tokens)
            input_mask.append(jnp.ones(role_tokens.shape[:2], dtype=jnp.bool_))
            ar_mask += [True] + ([False] * (role_tokens.shape[1] - 1))

        action_tokens = self.action_in_proj(noisy_actions)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self._time_embedding(
                timestep,
                self.action_in_proj.out_features,
                self.time_mlp_in,
                self.time_mlp_out,
            )
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_emb = posemb_sincos(
                timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0
            )
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        if self.use_role_trajectory_condition and self.role_film_on_action:
            action_expert_tokens = self._apply_role_film(
                action_expert_tokens,
                obs,
                projector=self.action_role_film_proj,
                critic_scores=critic_scores,
            )
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    def _sample_perception_expert(
        self,
        observation: _model.Observation,
        prefix_tokens: at.Float[at.Array, "b p d"],
        prefix_mask: at.Bool[at.Array, "b p"],
        kv_cache,
        cond_actions: at.Float[at.Array, "b c d"],
        *,
        num_steps: int,
        noise: at.Float[at.Array, "b n d"],
        critic_scores: at.Float[at.Array, "b 2"] | None = None,
    ) -> at.Float[at.Array, "b n d"]:
        dt = -1.0 / num_steps
        batch_size = cond_actions.shape[0]

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_perception_suffix(
                observation,
                cond_actions,
                x_t,
                jnp.broadcast_to(time, batch_size),
                critic_scores=critic_scores,
            )
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            outputs, _ = self.PaliGemma.llm(
                self._expert_inputs(None, None, suffix_tokens),
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=self._adarms_inputs(None, adarms_cond),
            )
            v_t = self.perception_out_proj(outputs[2][:, -self.perception_horizon :])
            return x_t + dt * v_t, time + dt

        def cond(carry):
            _, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0

    @at.typecheck
    def embed_perception_suffix(
        self,
        obs,
        cond_actions,
        noisy_perception_actions,
        timestep,
        critic_scores=None,
        action_context_tokens=None,
    ):
        del cond_actions, action_context_tokens
        perception_tokens = self._embed_perception_noisy_actions(
            obs,
            noisy_perception_actions,
            critic_scores=critic_scores,
        )
        adarms_cond = self._time_embedding(
            timestep,
            self.perception_in_proj.out_features,
            self.perception_time_mlp_in,
            self.perception_time_mlp_out,
        )
        input_mask = jnp.ones(perception_tokens.shape[:2], dtype=jnp.bool_)
        ar_mask = jnp.asarray(
            [True] + [False] * (noisy_perception_actions.shape[1] - 1),
            dtype=jnp.bool_,
        )
        return perception_tokens, input_mask, ar_mask, adarms_cond

    def _local_condition_attention(self, action_hidden, perception_condition, observation, critic_scores):
        roles = self._role_trajectory_condition(
            observation,
            horizon=self.action_horizon,
            critic_scores=critic_scores,
            use_soft=True,
            dtype=action_hidden.dtype,
        )
        perception_condition = self._interpolate_actions(perception_condition, self.action_horizon)
        per_arm_dim = len(self.perception_q01) if self.perception_q01 else self.action_dim // 2
        perception_weights = soft_critic_perception_weights(
            roles,
            action_dim=self.action_dim,
            per_arm_dim=per_arm_dim,
        )
        # Apply the per-timestep soft critic before perception enters the action-side adapter.
        # For example, [0.9, 0.0] keeps 90% of the left block and exactly zero of the right block.
        perception_condition = perception_condition * perception_weights
        perception_token = self.per_action_perception_in(perception_condition)
        perception_token = nnx.swish(perception_token)
        perception_token = self.per_action_perception_out(perception_token)
        conditions = [perception_token]
        if self.use_local_critic_token:
            # One critic token is created for each action timestep. It is used
            # only by that timestep's local attention query.
            conditions.append(self.per_action_critic_proj(roles))
        conditions = jnp.stack(conditions, axis=-2)

        query = self.per_action_query_proj(action_hidden)
        key = self.per_action_key_proj(conditions)
        value = self.per_action_value_proj(conditions)
        logits = jnp.einsum("bhd,bhkd->bhk", query, key) * (query.shape[-1] ** -0.5)
        attended = jnp.einsum("bhk,bhkd->bhd", jax.nn.softmax(logits, axis=-1), value)
        attended = self.per_action_output_proj(attended)
        # Soft weighting already happened per arm above. This binary guard only preserves
        # the old invariant that critic=00 disables the complete conditioning adapter.
        observer_gate = (jnp.max(roles, axis=-1, keepdims=True) > 0).astype(action_hidden.dtype)
        learned_gate = jax.nn.sigmoid(self.per_action_gate_logit.value).astype(action_hidden.dtype)
        return action_hidden + learned_gate * observer_gate * attended

    def _prefix_forward(self, prefix_tokens, prefix_mask, prefix_ar_mask):
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        outputs, kv_cache = self.PaliGemma.llm(
            self._expert_inputs(prefix_tokens, None, None),
            mask=prefix_attn_mask,
            positions=positions,
        )
        return outputs, kv_cache

    def _suffix_forward(
        self, suffix_tokens, suffix_mask, suffix_ar_mask, prefix_mask, kv_cache, *, expert, adarms
    ):
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        embedded = self._expert_inputs(
            None,
            suffix_tokens if expert == "action" else None,
            suffix_tokens if expert == "perception" else None,
        )
        conditions = self._adarms_inputs(
            adarms if expert == "action" else None, adarms if expert == "perception" else None
        )
        outputs, _ = self.PaliGemma.llm(
            embedded,
            mask=full_attn_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=conditions,
        )
        return outputs[1 if expert == "action" else 2]

    def _critic_condition_for_step(self, observation, predicted_critic, step, dtype):
        gt = self._role_trajectory_condition(
            observation,
            horizon=self.action_horizon,
            critic_scores=None,
            use_soft=True,
            dtype=dtype,
        )
        predicted = self._role_trajectory_condition(
            observation,
            horizon=self.action_horizon,
            critic_scores=jax.lax.stop_gradient(predicted_critic),
            use_soft=True,
            dtype=dtype,
        )
        use_prediction = jnp.asarray(step) >= jnp.asarray(
            self.critic_predict_condition_start_step, dtype=jnp.asarray(step).dtype
        )
        return jnp.where(use_prediction, predicted, gt)

    def _extract_observer_perception(self, perception_actions, hard_roles):
        left = perception_actions[..., :5]
        right = perception_actions[..., 5:10]
        return jnp.where((hard_roles[..., 0] >= 0.5)[..., None], left, right)

    @staticmethod
    def _denormalize_quantile(value, q01, q99):
        return (value + 1.0) * 0.5 * (q99 - q01) + q01

    def _alignment_loss(self, action_x0, perception_x0, observation):
        if len(self.action_q01) != 14 or len(self.perception_q01) != 5:
            return jnp.zeros(action_x0.shape[:2], dtype=action_x0.dtype)
        action_q01 = jnp.asarray(self.action_q01, dtype=action_x0.dtype)
        action_q99 = jnp.asarray(self.action_q99, dtype=action_x0.dtype)
        perception_q01 = jnp.asarray(self.perception_q01, dtype=perception_x0.dtype)
        perception_q99 = jnp.asarray(self.perception_q99, dtype=perception_x0.dtype)
        hard_roles = self._role_trajectory_condition(
            observation,
            horizon=self.action_horizon,
            critic_scores=None,
            use_soft=False,
            dtype=action_x0.dtype,
        )
        action_physical = self._denormalize_quantile(action_x0[..., :14], action_q01, action_q99)
        action_spherical = observer_spherical_from_actions(action_physical, hard_roles)
        perception_norm = self._extract_observer_perception(jax.lax.stop_gradient(perception_x0), hard_roles)
        perception_physical = self._denormalize_quantile(
            perception_norm,
            perception_q01,
            perception_q99,
        )
        residual = wrapped_spherical_residual(action_spherical, perception_physical)
        residual = jnp.nan_to_num(residual, nan=0.0, posinf=10.0, neginf=-10.0)
        absolute = jnp.abs(residual)
        huber = jnp.where(absolute <= 1.0, 0.5 * residual**2, absolute - 0.5)
        exactly_one_observer = jnp.sum(hard_roles >= 0.5, axis=-1) == 1
        valid = getattr(observation, "role_trajectory_valid", None)
        if valid is not None:
            valid = self._subsample_actions(
                jnp.asarray(valid, dtype=jnp.bool_)[..., None], self.action_horizon
            )[..., 0]
            exactly_one_observer = jnp.logical_and(exactly_one_observer, valid)
        return jnp.mean(huber, axis=-1) * exactly_one_observer.astype(huber.dtype)

    def _sample_action_with_perception(
        self, observation, prefix_mask, kv_cache, perception_x0, critic_scores, *, num_steps, noise
    ):
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]

        def body(carry):
            x_t, time = carry
            suffix = self.embed_action_suffix(
                observation,
                x_t,
                jnp.broadcast_to(time, batch_size),
                critic_scores=critic_scores,
            )
            tokens, mask, ar_mask, adarms = suffix
            hidden = self._suffix_forward(
                tokens, mask, ar_mask, prefix_mask, kv_cache, expert="action", adarms=adarms
            )
            hidden = self._local_condition_attention(
                hidden[:, -self.action_horizon :], perception_x0, observation, critic_scores
            )
            velocity = self.action_out_proj(hidden)
            return x_t + dt * velocity, time + dt

        def condition(carry):
            return carry[1] >= -dt / 2

        return jax.lax.while_loop(condition, body, (noise, 1.0))[0]


class PER(DualExpertBase):
    """Use predicted critic and perception conditions after the configured switch.

    The perception branch runs before the action branch during training. Its
    outputs are stop-gradient conditions, so action and alignment losses update
    only the action path and the shared VLM, never perception-expert parameters.
    """

    critic_offset = 0
    observation_offset = 2
    arm_spherical_dim = 5

    def __init__(self, config, rngs: nnx.Rngs):
        super().__init__(config, rngs=rngs)
        width = self.action_in_proj.out_features
        self.perception_train_start_step = config.perception_train_start_step
        self.critic_predict_condition_start_step = config.critic_predict_condition_start_step
        self.alignment_start_step = config.alignment_start_step
        self.alignment_loss_weight = config.alignment_loss_weight
        # Keep static normalization metadata out of the NNX parameter/state tree.
        self.action_q01 = tuple(config.action_q01)
        self.action_q99 = tuple(config.action_q99)
        self.perception_q01 = tuple(config.perception_q01)
        self.perception_q99 = tuple(config.perception_q99)
        self.use_local_critic_token = getattr(config, "use_local_critic_token", False)

        self.per_action_perception_in = nnx.Linear(self.action_dim, width, rngs=rngs)
        self.per_action_perception_out = nnx.Linear(width, width, rngs=rngs)
        if self.use_local_critic_token:
            self.per_action_critic_proj = nnx.Linear(2, width, rngs=rngs)
        self.per_action_query_proj = nnx.Linear(width, width, rngs=rngs)
        self.per_action_key_proj = nnx.Linear(width, width, rngs=rngs)
        self.per_action_value_proj = nnx.Linear(width, width, rngs=rngs)
        self.per_action_output_proj = nnx.Linear(width, width, rngs=rngs)
        self.per_action_gate_logit = nnx.Param(jnp.asarray(-3.0, dtype=jnp.float32))

        # Preserve the projection initialization order of the training implementation.
        # The temporary layers are discarded before the parameter tree is collected.
        self.critic_flow_steps = int(config.critic_flow_steps)
        self.critic_flow_loss_weight = float(config.critic_flow_loss_weight)
        self.critic_loss_start_step = int(config.critic_loss_start_step)
        self.critic_condition_before_suffix = bool(config.critic_condition_before_suffix)
        flow_width = int(config.critic_flow_width)
        prefix_width = self.critic_in.in_features
        for legacy_name in (
            "critic_in",
            "critic_mid",
            "critic_out",
            "critic_hidden_layers",
            "critic_sequence_out",
        ):
            if hasattr(self, legacy_name):
                delattr(self, legacy_name)
        self.critic_flow_context = nnx.Linear(prefix_width, flow_width, rngs=rngs)
        self.critic_flow_state = nnx.Linear(self.action_horizon * 2, flow_width, rngs=rngs)
        self.critic_flow_time = nnx.Linear(1, flow_width, rngs=rngs)
        self.critic_flow_layers = nnx.Dict(
            {
                f"layer_{i}": nnx.Linear(flow_width, flow_width, rngs=rngs)
                for i in range(int(config.critic_flow_layers))
            }
        )
        self.critic_flow_out = nnx.Linear(flow_width, self.action_horizon * 2, rngs=rngs)
        self.critic_from_perception_output = True
        self.critic_condition_before_suffix = False
        for legacy_name in (
            "critic_flow_context",
            "critic_flow_state",
            "critic_flow_time",
            "critic_flow_layers",
            "critic_flow_out",
        ):
            if hasattr(self, legacy_name):
                delattr(self, legacy_name)
        width = self.perception_in_proj.out_features
        self.perception_critic_input_proj = nnx.Linear(self.action_dim + 2, width, rngs=rngs)
        delattr(self, "perception_out_proj")
        self.perception_out_proj = nnx.Linear(width, self.action_dim + 2, rngs=rngs)

        if self.action_dim != 32:
            raise ValueError("PER requires the original 32-dimensional expert output")
        delattr(self, "perception_critic_input_proj")
        delattr(self, "perception_out_proj")
        self.perception_out_proj = nnx.Linear(
            self.perception_in_proj.out_features, self.action_dim, rngs=rngs
        )

    def _pack_joint_perception(self, spherical, critic):
        observation = spherical[..., : 2 * self.arm_spherical_dim]
        padding = jnp.zeros(
            (*observation.shape[:-1], self.action_dim - 2 - 2 * self.arm_spherical_dim),
            dtype=observation.dtype,
        )
        if self.critic_offset == 0:
            return jnp.concatenate((critic, observation, padding), axis=-1)
        return jnp.concatenate((observation, critic, padding), axis=-1)

    def _spherical_from_joint(self, joint):
        spherical = joint[..., self.observation_offset : self.observation_offset + 2 * self.arm_spherical_dim]
        return jnp.pad(
            spherical,
            ((0, 0), (0, 0), (0, self.action_dim - spherical.shape[-1])),
        )

    def _embed_perception_noisy_actions(self, observation, noisy_perception_actions, *, critic_scores=None):
        return self.perception_in_proj(noisy_perception_actions)

    def _critic_from_perception_output(self, noisy_actions, timestep, velocity):
        x0 = noisy_actions - timestep[:, None, None] * velocity
        return jnp.clip(x0[..., self.critic_offset : self.critic_offset + 2], 0.0, 1.0)

    def _local_condition_attention(self, action_hidden, perception_condition, observation, critic_scores):
        return DualExpertBase._local_condition_attention(
            self,
            action_hidden,
            self._spherical_from_joint(perception_condition),
            observation,
            critic_scores,
        )

    def _alignment_loss(self, action_x0, perception_x0, observation):
        return DualExpertBase._alignment_loss(
            self, action_x0, self._spherical_from_joint(perception_x0), observation
        )

    def _perception_valid(self, observation):
        valid = observation.role_trajectory_valid
        if valid is None:
            return jnp.ones((observation.state.shape[0], self.perception_horizon), dtype=jnp.bool_)
        indices = self._uniform_indices(valid.shape[1], self.perception_horizon)
        return jnp.take(jnp.asarray(valid, dtype=jnp.bool_), indices, axis=1)

    def _perception_targets(self, actions, observation):
        if self.perception_target_mode == "action":
            spherical = self._subsample_actions(actions, self.perception_horizon)
        else:
            if observation.perception_qpos is None:
                raise ValueError("perception_qpos is required for spherical perception targets")
            qpos = jnp.asarray(observation.perception_qpos, dtype=actions.dtype)
            if qpos.ndim == 2:
                qpos = jnp.broadcast_to(
                    qpos[:, None, :], (qpos.shape[0], self.perception_horizon, qpos.shape[-1])
                )
            elif qpos.ndim == 3:
                qpos = self._subsample_actions(qpos, self.perception_horizon)
            else:
                raise ValueError(f"Invalid perception_qpos shape: {qpos.shape}")
            per_arm_dim = (
                jnp.ravel(jnp.asarray(observation.perception_arm_dim, dtype=jnp.int32))
                if observation.perception_arm_dim is not None
                else jnp.full((qpos.shape[0],), qpos.shape[-1], dtype=jnp.int32)
            )
            per_arm_dim = jnp.clip(per_arm_dim, 0, self.arm_spherical_dim)
            left_observe, right_observe = self._perception_supervision_roles(observation)
            if qpos.shape[-1] != self.arm_spherical_dim:
                raise ValueError(
                    f"Expected {self.arm_spherical_dim} spherical values per arm, got {qpos.shape[-1]}"
                )
            qpos_dims = jnp.arange(qpos.shape[-1])[None, :]
            qpos = jnp.where(qpos_dims[:, None, :] < per_arm_dim[:, None, None], qpos, 0.0)
            left = jnp.pad(qpos, ((0, 0), (0, 0), (0, self.action_dim - qpos.shape[-1])))
            right = jnp.roll(left, shift=self.arm_spherical_dim, axis=-1)
            spherical = left * left_observe[:, :, None] + right * right_observe[:, :, None]
        critic = self._role_trajectory_condition(
            observation,
            horizon=self.perception_horizon,
            critic_scores=None,
            use_soft=True,
            dtype=spherical.dtype,
        )
        return self._pack_joint_perception(spherical, critic)

    @override
    def _state_dim_masks(self, observation, *, action_loss_mask_mode=None):
        action_mask, _ = super()._state_dim_masks(observation, action_loss_mask_mode=action_loss_mask_mode)
        left_observe, right_observe = self._perception_supervision_roles(observation)
        valid = self._perception_valid(observation)
        batch_size = observation.state.shape[0]
        per_arm_dim = (
            jnp.ravel(jnp.asarray(observation.perception_arm_dim, dtype=jnp.int32))
            if observation.perception_arm_dim is not None
            else jnp.full((batch_size,), 5, dtype=jnp.int32)
        )
        per_arm_dim = jnp.clip(per_arm_dim, 0, self.arm_spherical_dim)
        dims = jnp.arange(self.action_dim)[None, :]
        left_dims = dims < per_arm_dim[:, None]
        right_dims = (dims >= self.arm_spherical_dim) & (dims < self.arm_spherical_dim + per_arm_dim[:, None])
        perception_mask = (
            (left_observe[:, :, None] & left_dims[:, None, :])
            | (right_observe[:, :, None] & right_dims[:, None, :])
        ) & valid[:, :, None]
        critic_mask = jnp.broadcast_to(valid[:, :, None], (*valid.shape, 2))
        return action_mask, self._pack_joint_perception(perception_mask, critic_mask).astype(jnp.float32)

    @staticmethod
    def _masked_mse(pred, target, dim_mask, *, zero_if_empty):
        mask = dim_mask[:, None, :] if dim_mask.ndim == 2 else dim_mask
        numerator = jnp.sum(jnp.square(pred - target) * mask, axis=-1)
        denominator = jnp.sum(mask, axis=-1)
        loss = numerator / jnp.maximum(denominator, 1.0)
        return loss * (denominator > 0) if zero_if_empty else loss

    def _joint_perception_loss(self, prediction, target, mask, *, step=None):
        critic_slice = slice(self.critic_offset, self.critic_offset + 2)
        observation_slice = slice(
            self.observation_offset, self.observation_offset + 2 * self.arm_spherical_dim
        )
        critic_loss = self._masked_mse(
            prediction[..., critic_slice],
            target[..., critic_slice],
            mask[..., critic_slice],
            zero_if_empty=True,
        )
        observation_loss = self._masked_mse(
            prediction[..., observation_slice],
            target[..., observation_slice],
            mask[..., observation_slice],
            zero_if_empty=True,
        )
        critic_weight = self.critic_flow_loss_weight
        if step is not None:
            critic_weight = jnp.where(
                jnp.asarray(step) >= self.critic_loss_start_step,
                critic_weight,
                0.0,
            )
        return observation_loss + critic_weight * critic_loss

    @override
    def loss_components(self, rng, observation, actions, *, train=False, step=None):
        if step is None:
            step = jnp.asarray(0, dtype=jnp.int32)
        preprocess_rng, noise_rng, time_rng, p_noise_rng, p_time_rng = jax.random.split(rng, 5)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)
        batch_shape = actions.shape[:-2]

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        _, kv_cache = self._prefix_forward(prefix_tokens, prefix_mask, prefix_ar_mask)
        gt_critic_condition = self._role_trajectory_condition(
            observation,
            horizon=self.action_horizon,
            critic_scores=None,
            use_soft=True,
            dtype=actions.dtype,
        )

        # First infer the joint [critic, perception] flow target. The minimal
        # perception suffix does not consume critic/role tokens.
        perception_targets = self._perception_targets(actions, observation)
        p_time = self._sample_diffusion_time(p_time_rng, batch_shape)
        p_x_t, p_u_t = self._make_noisy_actions(p_noise_rng, p_time, perception_targets)
        perception_suffix = self.embed_perception_suffix(
            observation,
            None,
            p_x_t,
            p_time,
            critic_scores=gt_critic_condition,
        )
        p_hidden = self._suffix_forward(
            *perception_suffix[:3],
            prefix_mask,
            kv_cache,
            expert="perception",
            adarms=perception_suffix[3],
        )
        p_hidden = p_hidden[:, -self.perception_horizon :]
        provisional_velocity = self.perception_out_proj(p_hidden)
        predicted_critic = self._critic_from_perception_output(
            p_x_t,
            p_time,
            provisional_velocity,
        )
        critic_condition = self._critic_condition_for_step(
            observation,
            predicted_critic,
            step,
            actions.dtype,
        )

        p_velocity = self.perception_out_proj(p_hidden)
        _, perception_dim_mask = self._state_dim_masks(observation, action_loss_mask_mode="all")
        perception_loss = self._joint_perception_loss(
            p_velocity,
            p_u_t,
            perception_dim_mask,
            step=step,
        )
        perception_x0_hat = p_x_t - p_time[..., None, None] * p_velocity

        # Before 15k both action conditions are GT. Afterwards both are model
        # predictions, detached so action-side losses cannot train perception.
        use_predicted = jnp.asarray(step) >= jnp.asarray(
            self.perception_train_start_step,
            dtype=jnp.asarray(step).dtype,
        )
        perception_condition = jnp.where(
            use_predicted,
            jax.lax.stop_gradient(perception_x0_hat),
            jax.lax.stop_gradient(perception_targets),
        )
        critic_condition = jax.lax.stop_gradient(critic_condition)

        time = self._sample_diffusion_time(time_rng, batch_shape)
        x_t, u_t = self._make_noisy_actions(noise_rng, time, actions)
        action_suffix = self.embed_action_suffix(
            observation,
            x_t,
            time,
            critic_scores=critic_condition,
        )
        action_hidden = self._suffix_forward(
            *action_suffix[:3],
            prefix_mask,
            kv_cache,
            expert="action",
            adarms=action_suffix[3],
        )
        action_hidden = self._local_condition_attention(
            action_hidden[:, -self.action_horizon :],
            perception_condition,
            observation,
            critic_condition,
        )
        action_velocity = self.action_out_proj(action_hidden)
        action_dim_mask, _ = self._state_dim_masks(observation, action_loss_mask_mode="all")
        action_loss = self._masked_mse(action_velocity, u_t, action_dim_mask, zero_if_empty=True)
        action_x0_hat = x_t - time[..., None, None] * action_velocity

        alignment_enabled = jnp.asarray(step) >= jnp.asarray(
            self.alignment_start_step,
            dtype=jnp.asarray(step).dtype,
        )
        alignment_loss = jax.lax.cond(
            alignment_enabled,
            lambda _: self._alignment_loss(
                action_x0_hat,
                jax.lax.stop_gradient(perception_x0_hat),
                observation,
            ),
            lambda _: jnp.zeros(action_x0_hat.shape[:2], dtype=action_x0_hat.dtype),
            operand=None,
        )
        return action_loss, perception_loss, alignment_loss

    def compute_loss(self, rng, observation, actions, *, train=False, step=None):
        action, perception, alignment = self.loss_components(
            rng, observation, actions, train=train, step=step
        )
        # The joint perception objective already includes the role loss.
        return (
            self.action_loss_weight * action
            + self.perception_loss_weight * perception
            + self.alignment_loss_weight * alignment
        )

    def sample_action_and_perception_and_critic(
        self,
        rng,
        observation,
        *,
        num_steps=10,
        noise=None,
        perception_noise=None,
        critic_condition_scores=None,
    ):
        observation = _model.preprocess_observation(None, observation, train=False)
        batch_size = observation.state.shape[0]
        action_rng, perception_rng = jax.random.split(rng)
        if noise is None:
            noise = jax.random.normal(action_rng, (batch_size, self.action_horizon, self.action_dim))
        if perception_noise is None:
            perception_noise = jax.random.normal(
                perception_rng, (batch_size, self.perception_horizon, self.action_dim)
            )

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        _, kv_cache = self._prefix_forward(prefix_tokens, prefix_mask, prefix_ar_mask)
        joint_output = self._sample_perception_expert(
            observation,
            prefix_tokens,
            prefix_mask,
            kv_cache,
            jnp.zeros((batch_size, 0, self.action_dim), dtype=perception_noise.dtype),
            num_steps=num_steps if self.perception_num_steps == 0 else self.perception_num_steps,
            noise=perception_noise,
            critic_scores=None,
        )
        critic_scores = jnp.clip(joint_output[..., self.critic_offset : self.critic_offset + 2], 0.0, 1.0)
        if critic_condition_scores is not None:
            critic_scores = critic_condition_scores
        spherical_output = self._spherical_from_joint(joint_output)
        action_output = self._sample_action_with_perception(
            observation,
            prefix_mask,
            kv_cache,
            joint_output,
            critic_scores,
            num_steps=num_steps,
            noise=noise,
        )
        perception_interp = self._interpolate_actions(spherical_output, self.action_horizon)
        if self.perception_soft_fusion:
            perception_interp = self._blend_perception_with_action(
                observation, action_output, perception_interp, critic_scores=critic_scores
            )
        return action_output, spherical_output, perception_interp, critic_scores

    @override
    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        action, _, _, _ = self.sample_action_and_perception_and_critic(
            rng, observation, num_steps=num_steps, noise=noise
        )
        return action
