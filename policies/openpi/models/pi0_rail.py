"""Capacity-matched RAIL adaptation; action gradients reach predicted roles."""

import dataclasses
import flax.nnx as nnx
import flax.nnx.bridge as bridge
import jax
import jax.numpy as jnp
from openpi.models import model as base, gemma_rail as gemma, siglip
from openpi.models.per_config import DualExpertConfig
from openpi.models.per import DualExpertBase, make_attn_mask, posemb_sincos


@dataclasses.dataclass(frozen=True)
class RailConfig(DualExpertConfig):
    role_switch_step: int = 15000
    role_loss_weight: float = 1.0

    def create(self, rng):
        return Rail(self, nnx.Rngs(rng))


def role_condition(gt, posterior, step, switch=15000):
    return jnp.where(jnp.asarray(step) < switch, gt, posterior)


class Rail(base.BaseModel):
    embed_prefix = DualExpertBase.embed_prefix

    def __init__(self, config, rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        assert config.pi05 and config.action_dim == 32
        self.role_switch_step = config.role_switch_step
        self.role_loss_weight = config.role_loss_weight
        cfgs = [
            gemma.get_config(x)
            for x in (
                config.paligemma_variant,
                config.action_expert_variant,
                config.perception_expert_variant,
            )
        ]
        assert cfgs[1] == cfgs[2]
        llm = bridge.ToNNX(gemma.Module(configs=cfgs, embed_dtype=config.dtype, adarms=True))
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True, True])
        img = bridge.ToNNX(
            siglip.Module(
                num_classes=cfgs[0].width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        w = cfgs[1].width
        self.action_in_proj = nnx.Linear(32, w, rngs=rngs)
        self.action_out_proj = nnx.Linear(w, 32, rngs=rngs)
        self.observation_out_proj = nnx.Linear(w, 32, rngs=rngs)
        self.time_mlp_in = nnx.Linear(w, w, rngs=rngs)
        self.time_mlp_out = nnx.Linear(w, w, rngs=rngs)
        self.role_classifier = nnx.Linear(w, 2, rngs=rngs)
        self.role_time_query = nnx.Param(jax.random.normal(rngs.params(), (self.action_horizon, w)) * 0.02)
        self.role_arm_query = nnx.Param(jax.random.normal(rngs.params(), (2, w)) * 0.02)
        self.action_arm_embedding = nnx.Param(jax.random.normal(rngs.params(), (2, w)) * 0.02)
        self.role_embeddings = nnx.Param(jax.random.normal(rngs.params(), (2, 16)) * 0.02)

    def prefix(self, obs):
        x, mask, ar = self.embed_prefix(obs)
        _, cache = self.PaliGemma.llm(
            [x, None, None], positions=jnp.cumsum(mask, axis=1) - 1, mask=make_attn_mask(mask, ar)
        )
        return mask, cache

    def suffix(self, tokens, mask, cache, expert, condition):
        """Attend to the prefix and all interleaved arm queries in a single pass."""
        batch, horizon, arms, width = tokens.shape
        assert arms == 2
        length = horizon * arms
        prefix_mask = jnp.broadcast_to(mask[:, None, :], (batch, length, mask.shape[1]))
        joint_mask = jnp.ones((batch, length, length), dtype=bool)
        attn = jnp.concatenate((prefix_mask, joint_mask), axis=-1)
        # Each pair shares its temporal position. Arm embeddings distinguish sides.
        steps = jnp.repeat(jnp.arange(horizon), arms)
        positions = jnp.sum(mask, axis=-1)[:, None] + steps[None, :]
        inputs = [None, None, None]
        inputs[expert] = tokens.reshape(batch, length, width)
        conditions = [None, None, None]
        conditions[expert] = condition
        result, _ = self.PaliGemma.llm(
            inputs, positions=positions, mask=attn, kv_cache=cache, adarms_cond=conditions
        )
        return result[expert].reshape(batch, horizon, arms, width)

    def role_logits(self, mask, cache):
        queries = self.role_time_query.value[:, None, :] + self.role_arm_query.value[None, :, :]
        batch = mask.shape[0]
        x = jnp.broadcast_to(queries, (batch, *queries.shape))
        hidden = self.suffix(x, mask, cache, 2, jnp.zeros((batch, queries.shape[-1])))
        return self.role_classifier(hidden).astype(jnp.float32)

    def velocity(self, x, time, probabilities, mask, cache):
        """Joint flow field with a per-arm mixture of manipulation and observation heads."""
        batch, horizon, dim = x.shape
        width = self.action_in_proj.out_features
        emb = posemb_sincos(time, width, min_period=4e-3, max_period=4.0)
        time_cond = nnx.swish(self.time_mlp_out(nnx.swish(self.time_mlp_in(emb))))

        # Preserve the pretrained coordinate slots of each arm in the padded action space.
        slots = jnp.arange(dim)[None, :] // 7 == jnp.arange(2)[:, None]
        arm_inputs = jnp.where(slots, x[:, :, None, :], 0)
        tokens = self.action_in_proj(arm_inputs) + self.action_arm_embedding.value
        codes = probabilities @ self.role_embeddings.value
        condition = (time_cond, codes.reshape(batch, 2 * horizon, codes.shape[-1]))
        hidden = self.suffix(tokens, mask, cache, 1, condition)

        # Both FiLM and the head mixture retain gradients through predicted roles.
        manip = self.action_out_proj(hidden)
        observe = self.observation_out_proj(hidden)
        mixed = probabilities[..., 0:1] * manip + probabilities[..., 1:2] * observe
        return jnp.where(slots, mixed, 0).sum(axis=2)

    def compute_rail_losses(self, rng, observation, actions, *, train=False, step=0):
        pre_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        obs = base.preprocess_observation(pre_rng, observation, train=train)
        if obs.role_trajectory_hard is None or obs.role_trajectory_valid is None:
            raise ValueError("RAIL requires frame-aligned hard roles and validity masks")
        gt = jax.nn.one_hot(obs.role_trajectory_hard.astype(jnp.int32), 2)
        valid = obs.role_trajectory_valid.astype(jnp.float32)
        mask, cache = self.prefix(obs)
        logits = self.role_logits(mask, cache)
        posterior = jax.nn.softmax(logits, axis=-1)
        p = role_condition(gt, posterior, step, self.role_switch_step)
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1.0, (actions.shape[0],)) * 0.999 + 0.001
        x = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        target = noise - actions
        v = self.velocity(x, time, p, mask, cache)
        action_error = jnp.mean(jnp.square(v[..., :14] - target[..., :14]), axis=-1)
        action_loss = jnp.sum(action_error * valid, axis=-1) / jnp.maximum(valid.sum(-1), 1)
        ce = -jnp.sum(gt * jax.nn.log_softmax(logits, axis=-1), axis=-1).mean(-1)
        role_loss = jnp.sum(ce * valid, axis=-1) / jnp.maximum(valid.sum(-1), 1)
        return action_loss, role_loss

    def compute_loss(self, rng, observation, actions, *, train=False, step=0):
        a, r = self.compute_rail_losses(rng, observation, actions, train=train, step=step)
        return a + self.role_loss_weight * r

    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        obs = base.preprocess_observation(None, observation, train=False)
        mask, cache = self.prefix(obs)
        p = jax.nn.softmax(self.role_logits(mask, cache), axis=-1)
        x = (
            jax.random.normal(rng, (obs.state.shape[0], self.action_horizon, self.action_dim))
            if noise is None
            else noise
        )
        dt = -1.0 / num_steps

        def body(k, x):
            t = jnp.full((x.shape[0],), 1.0 + k * dt)
            return x + dt * self.velocity(x, t, p, mask, cache)

        return jax.lax.fori_loop(0, num_steps, body, x).at[..., 14:].set(0)
