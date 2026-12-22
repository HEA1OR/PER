# Adapted for the bimanual policy experiments from the openpi project.
"""Differentiable Aloha FK and observer-in-operator spherical features."""

import jax.numpy as jnp


_LEFT_BASE_XYZ = (0.2305, 0.297, 0.782)
_LEFT_BASE_RPY = (0.0, 0.0, 0.02)
_RIGHT_BASE_XYZ = (0.2315, -0.3063, 0.781)
_RIGHT_BASE_RPY = (0.0, 0.0, 0.01)
_JOINT_XYZ = (
    [0.0, 0.0, 0.058],
    [0.025013, 0.00060169, 0.042],
    [-0.26396, 0.0044548, 0.0],
    [0.246, -0.00025, -0.06],
    [0.06775, 0.0015, -0.0855],
    [0.03095, 0.0, 0.0855],
)
_JOINT_RPY = (
    [0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0],
    [-3.1416, 0.0, -0.015928],
    [0.0, 0.0, 0.0],
    [0.0, 0.0, -0.015928],
    [-3.1416, 0.0, 0.0],
)
_JOINT_AXIS = (
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
)


def _rpy_matrix(rpy):
    roll, pitch, yaw = jnp.moveaxis(rpy, -1, 0)
    sr, cr = jnp.sin(roll), jnp.cos(roll)
    sp, cp = jnp.sin(pitch), jnp.cos(pitch)
    sy, cy = jnp.sin(yaw), jnp.cos(yaw)
    return jnp.stack(
        [
            cy * cp,
            cy * sp * sr - sy * cr,
            cy * sp * cr + sy * sr,
            sy * cp,
            sy * sp * sr + cy * cr,
            sy * sp * cr - cy * sr,
            -sp,
            cp * sr,
            cp * cr,
        ],
        axis=-1,
    ).reshape(rpy.shape[:-1] + (3, 3))


def _axis_angle_matrix(axis, angle):
    axis = axis / jnp.maximum(jnp.linalg.norm(axis), 1e-8)
    x, y, z = axis
    c, s = jnp.cos(angle), jnp.sin(angle)
    one_c = 1.0 - c
    return jnp.stack(
        [
            c + x * x * one_c,
            x * y * one_c - z * s,
            x * z * one_c + y * s,
            y * x * one_c + z * s,
            c + y * y * one_c,
            y * z * one_c - x * s,
            z * x * one_c - y * s,
            z * y * one_c + x * s,
            c + z * z * one_c,
        ],
        axis=-1,
    ).reshape(angle.shape + (3, 3))


def _compose(rotation, translation, next_rotation, next_translation):
    return (
        jnp.einsum("...ij,...jk->...ik", rotation, next_rotation),
        translation + jnp.einsum("...ij,...j->...i", rotation, next_translation),
    )


def arm_fk(joints, *, left: bool):
    """Return link-6 position/rotation and arm-base rotation in footprint coordinates."""
    joints = jnp.asarray(joints)
    base_xyz = jnp.asarray(_LEFT_BASE_XYZ if left else _RIGHT_BASE_XYZ, dtype=joints.dtype)
    base_rpy = jnp.asarray(_LEFT_BASE_RPY if left else _RIGHT_BASE_RPY, dtype=joints.dtype)
    joint_xyz = jnp.asarray(_JOINT_XYZ, dtype=joints.dtype)
    joint_rpy = jnp.asarray(_JOINT_RPY, dtype=joints.dtype)
    joint_axis = jnp.asarray(_JOINT_AXIS, dtype=joints.dtype)
    rotation = jnp.broadcast_to(_rpy_matrix(base_rpy), joints.shape[:-1] + (3, 3))
    translation = jnp.broadcast_to(base_xyz, joints.shape[:-1] + (3,))
    base_rotation = rotation
    for index in range(6):
        origin_rotation = jnp.broadcast_to(_rpy_matrix(joint_rpy[index]), rotation.shape)
        origin_translation = jnp.broadcast_to(joint_xyz[index], translation.shape)
        rotation, translation = _compose(rotation, translation, origin_rotation, origin_translation)
        joint_rotation = _axis_angle_matrix(joint_axis[index], joints[..., index])
        rotation, translation = _compose(rotation, translation, joint_rotation, jnp.zeros_like(translation))
    return translation, rotation, base_rotation


def _polar(vector, norm):
    cosine = vector[..., 2] / jnp.maximum(norm, 1e-8)
    return jnp.degrees(jnp.arccos(jnp.clip(cosine, -1.0 + 1e-6, 1.0 - 1e-6)))


def _safe_atan2(y, x):
    near_origin = x * x + y * y < 1e-12
    return jnp.arctan2(y, x + jnp.where(near_origin, 1e-6, 0.0))


def _wrap_degrees(angle):
    return jnp.degrees(jnp.arctan2(jnp.sin(jnp.radians(angle)), jnp.cos(jnp.radians(angle))))


def observer_spherical_from_actions(actions, observer_roles):
    """Convert [left6, grip, right6, grip] to the saved five-dimensional feature."""
    actions = jnp.asarray(actions)
    roles = jnp.asarray(observer_roles)
    left_pos, left_rot, left_base_rot = arm_fk(actions[..., :6], left=True)
    right_pos, right_rot, right_base_rot = arm_fk(actions[..., 7:13], left=False)
    left_observes = roles[..., 0] >= 0.5

    operator_pos = jnp.where(left_observes[..., None], right_pos, left_pos)
    observer_pos = jnp.where(left_observes[..., None], left_pos, right_pos)
    operator_base_rot = jnp.where(left_observes[..., None, None], right_base_rot, left_base_rot)
    observer_rot = jnp.where(left_observes[..., None, None], left_rot, right_rot)

    rel_world = observer_pos - operator_pos
    rel = jnp.einsum("...ji,...j->...i", operator_base_rot, rel_world)
    radius = jnp.linalg.norm(rel, axis=-1)
    azimuth = jnp.degrees(_safe_atan2(rel[..., 1], rel[..., 0]))
    polar = _polar(rel, radius)

    observer_forward_world = observer_rot[..., :, 0]
    observer_forward = jnp.einsum("...ji,...j->...i", operator_base_rot, observer_forward_world)
    observer_forward /= jnp.maximum(jnp.linalg.norm(observer_forward, axis=-1, keepdims=True), 1e-8)
    target_forward = -rel / jnp.maximum(radius[..., None], 1e-8)
    observer_azimuth = jnp.degrees(_safe_atan2(observer_forward[..., 1], observer_forward[..., 0]))
    observer_polar = _polar(observer_forward, jnp.ones_like(radius))
    target_azimuth = jnp.degrees(_safe_atan2(target_forward[..., 1], target_forward[..., 0]))
    target_polar = _polar(target_forward, jnp.ones_like(radius))
    offset_azimuth = _wrap_degrees(observer_azimuth - target_azimuth)
    offset_polar = jnp.clip(observer_polar - target_polar, -180.0, 180.0)
    return jnp.stack([radius, azimuth, polar, offset_azimuth, offset_polar], axis=-1)


def wrapped_spherical_residual(predicted, target):
    radial = (predicted[..., :1] - target[..., :1]) / 0.05
    angular = _wrap_degrees(predicted[..., 1:] - target[..., 1:]) / 10.0
    return jnp.concatenate([radial, angular], axis=-1)
