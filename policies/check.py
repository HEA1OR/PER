"""Small CPU interface test. No data files, tokenizer, checkpoint or simulator required."""

import dataclasses
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import flax.linen as linen
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import siglip
from recipes import recipe


class SmallImage(linen.Module):
    """Replace only the vision tower to keep this check inexpensive."""

    num_classes: int
    variant: str = ""
    pool_type: str = ""
    scan: bool = True
    dtype_mm: str = "float32"

    @linen.compact
    def __call__(self, x, train=False):
        return linen.Dense(self.num_classes)(x.mean((1, 2)))[:, None, :], None


def check(method):
    cfg = recipe(method, "hanging_mug").model
    kw = {}
    if method == "per":
        kw.update(
            action_q01=(-1.0,) * 14,
            action_q99=(1.0,) * 14,
            perception_q01=(0.1, -180.0, 0.0, -40.0, -40.0),
            perception_q99=(0.6, 180.0, 180.0, 40.0, 40.0),
        )
    cfg = dataclasses.replace(
        cfg,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        perception_expert_variant="dummy",
        dtype="float32",
        max_token_len=8,
        **kw,
    )
    key = jax.random.key(42)
    model = cfg.create(key)
    obs = cfg.fake_obs()
    actions = jax.random.normal(key, (1, 50, 32))
    if method != "pi05":
        roles = jnp.array([[[0.0, 1.0]] * 20 + [[0.0, 0.0]] * 10 + [[1.0, 0.0]] * 20])
        obs = dataclasses.replace(
            obs,
            role_trajectory=roles,
            role_trajectory_hard=roles,
            role_trajectory_valid=jnp.ones((1, 50), dtype=bool),
            perception_qpos=jnp.zeros((1, 50, 5)),
            left_arm_dim=jnp.array([6.0]),
            right_arm_dim=jnp.array([6.0]),
            perception_arm_dim=jnp.array([5.0]),
        )
    for step in (14999, 15000):
        loss = model.compute_loss(key, obs, actions, train=True, step=jnp.asarray(step))
        assert np.all(np.isfinite(loss)), (method, step)
    fields = (
        "role_trajectory",
        "role_trajectory_hard",
        "role_trajectory_valid",
        "perception_qpos",
        "left_arm_state",
        "right_arm_state",
        "left_arm_state_hard",
        "right_arm_state_hard",
        "left_arm_dim",
        "right_arm_dim",
        "perception_arm_dim",
    )
    obs = dataclasses.replace(obs, **dict.fromkeys(fields))
    result = model.sample_actions(key, obs, num_steps=10)
    assert result.shape == (1, 50, 32) and np.isfinite(result).all()
    print(method, "passed both training phases and unlabelled inference", flush=True)


if __name__ == "__main__":
    original = siglip.Module
    try:
        siglip.Module = SmallImage
        for name in ("per", "rail", "pi05"):
            check(name)
    finally:
        siglip.Module = original
