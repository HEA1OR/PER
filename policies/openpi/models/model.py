# Adapted for the bimanual policy experiments from the openpi project.
import abc
from collections.abc import Sequence
import dataclasses
import enum
import logging
import pathlib
from typing import Generic, TypeVar

import augmax
from flax import nnx
from flax import struct
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import torch

from openpi.shared import image_tools
import openpi.shared.array_typing as at

logger = logging.getLogger("openpi")

# Type variable for array types (JAX arrays, PyTorch tensors, or numpy arrays)
ArrayT = TypeVar("ArrayT", bound=jax.Array | torch.Tensor | np.ndarray)


class ModelType(enum.Enum):
    """Supported model types."""

    PI0 = "pi0"
    PI0_FAST = "pi0_fast"
    PI05 = "pi05"


# The model always expects these images
IMAGE_KEYS = (
    "base_0_rgb",
    "left_wrist_0_rgb",
    "right_wrist_0_rgb",
)


# This may need change if we release a small model.
IMAGE_RESOLUTION = (224, 224)


# Data format
#
# Data transforms produce the model input as a nested dictionary which is later converted
# into `Obesrvation` and `Actions` objects. See below.
#
# In the dictory form, this data should look like:
# {
#     # Observation data.
#     "image": {
#         "base_0_rgb": (float32|uint8)[*b, h, w, 3],  # RGB image in [-1, 1] or [0, 255]
#         ...  # Additional camera views
#     },
#     "image_mask": {
#         "base_0_rgb": bool[*b],  # True if image is valid
#         ...  # Masks for additional views
#     },
#     "state": float32[*b, s],  # Low-dimensional robot state
#     "tokenized_prompt": int32[*b, l],  # Optional, tokenized language prompt
#     "tokenized_prompt_mask": bool[*b, l],  # Optional, mask for tokenized prompt
#     "token_ar_mask": int32[*b, l],  # Optional, autoregressive mask for FAST model
#     "token_loss_mask": bool[*b, l],  # Optional, loss mask for FAST model
#
#      # Actions data.
#      "actions": float32[*b ah ad]
# }
# where:
#   *b = batch dimensions
#   h,w = image height/width
#   s = state dimension
#   l = sequence length
#
@at.typecheck
@struct.dataclass
class Observation(Generic[ArrayT]):
    """Holds observations, i.e., inputs to the model.

    See `Observation.from_dict` to see the expected dictionary form. This is the format
    that should be produced by the data transforms.
    """

    # Images, in [-1, 1] float32.
    images: dict[str, at.Float[ArrayT, "*b h w c"]]
    # Image masks, with same keys as images.
    image_masks: dict[str, at.Bool[ArrayT, "*b"]]
    # Low-dimensional robot state.
    state: at.Float[ArrayT, "*b s"]
    # Optional history images used by motion-conditioned perception experts.
    motion_images: dict[str, at.Float[ArrayT, "*b mh mw c"]] | None = None
    motion_image_masks: dict[str, at.Bool[ArrayT, "*b"]] | None = None

    # Tokenized prompt.
    tokenized_prompt: at.Int[ArrayT, "*b l"] | None = None
    # Tokenized prompt mask.
    tokenized_prompt_mask: at.Bool[ArrayT, "*b l"] | None = None

    # pi0-fast model specific fields.

    # Token auto-regressive mask (for FAST autoregressive model).
    token_ar_mask: at.Int[ArrayT, "*b l"] | None = None
    # Token loss mask (for FAST autoregressive model).
    token_loss_mask: at.Bool[ArrayT, "*b l"] | None = None

    # Optional arm-role labels / conditioning signals used by dual-expert and critic training.
    left_arm_state: at.Float[ArrayT, "*b"] | None = None
    right_arm_state: at.Float[ArrayT, "*b"] | None = None
    left_arm_state_hard: at.Float[ArrayT, "*b"] | None = None
    right_arm_state_hard: at.Float[ArrayT, "*b"] | None = None
    left_arm_dim: at.Float[ArrayT, "*b"] | None = None
    right_arm_dim: at.Float[ArrayT, "*b"] | None = None
    perception_arm_dim: at.Float[ArrayT, "*b"] | None = None
    perception_qpos: at.Float[ArrayT, "... pq"] | None = None
    role_trajectory: at.Float[ArrayT, "... rt rc"] | None = None
    role_trajectory_hard: at.Float[ArrayT, "... rt rc"] | None = None
    role_trajectory_valid: at.Bool[ArrayT, "... rt"] | None = None

    @classmethod
    def from_dict(cls, data: at.PyTree[ArrayT]) -> "Observation[ArrayT]":
        """This method defines the mapping between unstructured data (i.e., nested dict) to the structured Observation format."""
        # Ensure that tokenized_prompt and tokenized_prompt_mask are provided together.
        if ("tokenized_prompt" in data) != ("tokenized_prompt_mask" in data):
            raise ValueError("tokenized_prompt and tokenized_prompt_mask must be provided together.")
        # If images are uint8, convert them to [-1, 1] float32.
        for key in data["image"]:
            if data["image"][key].dtype == np.uint8:
                data["image"][key] = data["image"][key].astype(np.float32) / 255.0 * 2.0 - 1.0
            elif hasattr(data["image"][key], "dtype") and data["image"][key].dtype == torch.uint8:
                data["image"][key] = (
                    data["image"][key].to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0
                )
        if "motion_image" in data:
            for key in data["motion_image"]:
                if data["motion_image"][key].dtype == np.uint8:
                    data["motion_image"][key] = (
                        data["motion_image"][key].astype(np.float32) / 255.0 * 2.0 - 1.0
                    )
                elif (
                    hasattr(data["motion_image"][key], "dtype")
                    and data["motion_image"][key].dtype == torch.uint8
                ):
                    data["motion_image"][key] = (
                        data["motion_image"][key].to(torch.float32).permute(0, 3, 1, 2) / 255.0 * 2.0 - 1.0
                    )
        return cls(
            images=data["image"],
            image_masks=data["image_mask"],
            motion_images=data.get("motion_image"),
            motion_image_masks=data.get("motion_image_mask"),
            state=data["state"],
            tokenized_prompt=data.get("tokenized_prompt"),
            tokenized_prompt_mask=data.get("tokenized_prompt_mask"),
            token_ar_mask=data.get("token_ar_mask"),
            token_loss_mask=data.get("token_loss_mask"),
            left_arm_state=data.get("left_arm_state"),
            right_arm_state=data.get("right_arm_state"),
            left_arm_state_hard=data.get("left_arm_state_hard"),
            right_arm_state_hard=data.get("right_arm_state_hard"),
            left_arm_dim=data.get("left_arm_dim"),
            right_arm_dim=data.get("right_arm_dim"),
            perception_arm_dim=data.get("perception_arm_dim"),
            perception_qpos=data.get("perception_qpos"),
            role_trajectory=data.get("role_trajectory"),
            role_trajectory_hard=data.get("role_trajectory_hard"),
            role_trajectory_valid=data.get("role_trajectory_valid"),
        )

    def to_dict(self) -> at.PyTree[ArrayT]:
        """Convert the Observation to a nested dict."""
        result = dataclasses.asdict(self)
        result["image"] = result.pop("images")
        result["image_mask"] = result.pop("image_masks")
        result["motion_image"] = result.pop("motion_images")
        result["motion_image_mask"] = result.pop("motion_image_masks")
        return result


# Defines the format of the actions. This field is included as "actions" inside the dictionary
# produced by the data transforms.
Actions = at.Float[ArrayT, "*b ah ad"]


def preprocess_observation(
    rng: at.KeyArrayLike | None,
    observation: Observation,
    *,
    train: bool = False,
    image_keys: Sequence[str] = IMAGE_KEYS,
    image_resolution: tuple[int, int] = IMAGE_RESOLUTION,
) -> Observation:
    """Preprocess the observations by performing image augmentations (if train=True), resizing (if necessary), and
    filling in a default image mask (if necessary).
    """

    if not set(image_keys).issubset(observation.images):
        raise ValueError(f"images dict missing keys: expected {image_keys}, got {list(observation.images)}")

    batch_shape = observation.state.shape[:-1]

    out_images = {}
    out_motion_images = {}
    motion_images = observation.motion_images or {}
    motion_key_by_current = {
        "base_0_rgb": "prev_base_0_rgb",
        "left_wrist_0_rgb": "prev_left_wrist_0_rgb",
        "right_wrist_0_rgb": "prev_right_wrist_0_rgb",
    }
    for key in image_keys:
        image = observation.images[key]
        if image.shape[1:3] != image_resolution:
            logger.info(f"Resizing image {key} from {image.shape[1:3]} to {image_resolution}")
            image = image_tools.resize_with_pad(image, *image_resolution)
        motion_key = motion_key_by_current.get(key)
        motion_image = motion_images.get(motion_key) if motion_key is not None else None
        if motion_image is not None and motion_image.shape[1:3] != image_resolution:
            logger.info(
                f"Resizing motion image {motion_key} from {motion_image.shape[1:3]} to {image_resolution}"
            )
            motion_image = image_tools.resize_with_pad(motion_image, *image_resolution)

        if train:
            # Convert from [-1, 1] to [0, 1] for augmax.
            image = image / 2.0 + 0.5
            if motion_image is not None:
                motion_image = motion_image / 2.0 + 0.5

            transforms = []
            if "wrist" not in key:
                height, width = image.shape[1:3]
                transforms += [
                    augmax.RandomCrop(int(width * 0.95), int(height * 0.95)),
                    augmax.Resize(width, height),
                    augmax.Rotate((-5, 5)),
                ]
            transforms += [
                augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5),
            ]
            sub_rngs = jax.random.split(rng, image.shape[0])
            aug_chain = augmax.Chain(*transforms)
            image = jax.vmap(aug_chain)(sub_rngs, image)
            if motion_image is not None:
                motion_image = jax.vmap(aug_chain)(sub_rngs, motion_image)

            # Back to [-1, 1].
            image = image * 2.0 - 1.0
            if motion_image is not None:
                motion_image = motion_image * 2.0 - 1.0

        out_images[key] = image
        if motion_key is not None and motion_image is not None:
            out_motion_images[motion_key] = motion_image

    # obtain mask
    out_masks = {}
    for key in out_images:
        if key not in observation.image_masks:
            # do not mask by default
            out_masks[key] = jnp.ones(batch_shape, dtype=jnp.bool)
        else:
            out_masks[key] = jnp.asarray(observation.image_masks[key])

    out_motion_images = out_motion_images or None
    out_motion_masks = None
    if observation.motion_images is not None:
        out_motion_images = dict(out_motion_images or {})
        for key, image in observation.motion_images.items():
            if key in out_motion_images:
                continue
            if image.shape[1:3] != image_resolution:
                logger.info(f"Resizing motion image {key} from {image.shape[1:3]} to {image_resolution}")
                image = image_tools.resize_with_pad(image, *image_resolution)
            out_motion_images[key] = image
        out_motion_masks = {}
        motion_masks = observation.motion_image_masks or {}
        for key in out_motion_images:
            if key not in motion_masks:
                out_motion_masks[key] = jnp.ones(batch_shape, dtype=jnp.bool)
            else:
                out_motion_masks[key] = jnp.asarray(motion_masks[key])

    return Observation(
        images=out_images,
        image_masks=out_masks,
        motion_images=out_motion_images,
        motion_image_masks=out_motion_masks,
        state=observation.state,
        tokenized_prompt=observation.tokenized_prompt,
        tokenized_prompt_mask=observation.tokenized_prompt_mask,
        token_ar_mask=observation.token_ar_mask,
        token_loss_mask=observation.token_loss_mask,
        left_arm_state=observation.left_arm_state,
        right_arm_state=observation.right_arm_state,
        left_arm_state_hard=observation.left_arm_state_hard,
        right_arm_state_hard=observation.right_arm_state_hard,
        left_arm_dim=observation.left_arm_dim,
        right_arm_dim=observation.right_arm_dim,
        perception_arm_dim=observation.perception_arm_dim,
        perception_qpos=observation.perception_qpos,
        role_trajectory=observation.role_trajectory,
        role_trajectory_hard=observation.role_trajectory_hard,
        role_trajectory_valid=observation.role_trajectory_valid,
    )


def _copy_legacy_action_time_mlp_params(expected_params: at.Params, params: at.Params) -> at.Params:
    """Accept PER checkpoints saved before pi05 action time-MLP names were aligned."""
    flat_expected = traverse_util.flatten_dict(expected_params, sep="/")
    flat_params = traverse_util.flatten_dict(params, sep="/")

    copied = 0
    for new_key in list(flat_expected.keys()):
        old_key = None
        if new_key == "time_mlp_in" or new_key.startswith("time_mlp_in/"):
            old_key = new_key.replace("time_mlp_in", "action_time_mlp_in", 1)
        elif new_key == "time_mlp_out" or new_key.startswith("time_mlp_out/"):
            old_key = new_key.replace("time_mlp_out", "action_time_mlp_out", 1)
        elif "/time_mlp_in/" in new_key:
            old_key = new_key.replace("/time_mlp_in/", "/action_time_mlp_in/", 1)
        elif "/time_mlp_out/" in new_key:
            old_key = new_key.replace("/time_mlp_out/", "/action_time_mlp_out/", 1)

        if old_key is None or new_key in flat_params or old_key not in flat_params:
            continue
        old_value = flat_params[old_key]
        expected_value = flat_expected[new_key]
        if old_value.shape != expected_value.shape:
            continue
        if old_value.dtype != expected_value.dtype:
            old_value = old_value.astype(expected_value.dtype)
        flat_params[new_key] = old_value
        copied += 1

    if copied:
        logger.info("Remapped %d legacy action_time_mlp_* parameter leaves to pi05 time_mlp_* names.", copied)
    return traverse_util.unflatten_dict(flat_params, sep="/")


@dataclasses.dataclass(frozen=True)
class BaseModelConfig(abc.ABC):
    """Configuration shared by all models. Specific models should inherit from this class, and implement the `create`
    method to create the corresponding model.
    """

    # Action space dimension.
    action_dim: int
    # Action sequence length.
    action_horizon: int
    # Tokenized prompt maximum length.
    max_token_len: int

    @property
    @abc.abstractmethod
    def model_type(self) -> ModelType:
        """The model type."""

    @abc.abstractmethod
    def create(self, rng: at.KeyArrayLike) -> "BaseModel":
        """Create a new model, initializing parameters."""

    def load(self, params: at.Params, *, remove_extra_params: bool = True) -> "BaseModel":
        """Create a model with the given parameters."""
        model = nnx.eval_shape(self.create, jax.random.key(0))
        graphdef, state = nnx.split(model)
        expected_params = state.to_pure_dict()
        params = _copy_legacy_action_time_mlp_params(expected_params, params)
        if remove_extra_params:
            params = ocp.transform_utils.intersect_trees(expected_params, params)
        at.check_pytree_equality(expected=expected_params, got=params, check_shapes=True, check_dtypes=False)
        state.replace_by_pure_dict(params)
        return nnx.merge(graphdef, state)

    @abc.abstractmethod
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[Observation, Actions]:
        """Returns the input specification for the model. Values are jax.ShapeDtypeStruct."""

    def fake_obs(self, batch_size: int = 1) -> Observation:
        observation_spec, _ = self.inputs_spec(batch_size=batch_size)
        return jax.tree.map(lambda x: jnp.ones(x.shape, x.dtype), observation_spec)

    def fake_act(self, batch_size: int = 1) -> Actions:
        _, action_spec = self.inputs_spec(batch_size=batch_size)
        return jax.tree.map(lambda x: jnp.ones(x.shape, x.dtype), action_spec)


@dataclasses.dataclass
class BaseModel(nnx.Module, abc.ABC):
    """Base class for all model implementations. Specific models should inherit from this class. They should call
    super().__init__() to initialize the shared attributes (action_dim, action_horizon, and max_token_len).
    """

    action_dim: int
    action_horizon: int
    max_token_len: int

    @abc.abstractmethod
    def compute_loss(
        self,
        rng: at.KeyArrayLike,
        observation: Observation,
        actions: Actions,
        *,
        train: bool = False,
        step: at.Int[at.Array, ""] | None = None,
    ) -> at.Float[at.Array, "*b ah"]: ...

    @abc.abstractmethod
    def sample_actions(self, rng: at.KeyArrayLike, observation: Observation, **kwargs) -> Actions: ...


def restore_params(
    params_path: pathlib.Path | str,
    *,
    restore_type: type[np.ndarray] | type[jax.Array] = jax.Array,
    dtype: jnp.dtype | None = None,
    sharding: jax.sharding.Sharding | None = None,
) -> at.Params:
    """Restores unstructured params PyTree from a checkpoint.

    This works with checkpoints saved with `save_state` during openpi training (see `training/checkpoints.py`) as
    well as pre-trained checkpoints released for openpi.

    Args:
        params_path: The local path to the checkpoint directory.
        restore_type: The type to restore the params as. Can be set to `np.ndarray` to load the params as a numpy array.
        dtype: The dtype to restore all params as. If not provided, will use the original dtype from the checkpoint.
        sharding: The sharding to use for the params. If not provided, the params will be replicated across all devices.

    Returns:
        The restored params.
    """
    params_path = (
        pathlib.Path(params_path).resolve() if not str(params_path).startswith("gs://") else params_path
    )

    if restore_type is jax.Array and sharding is None:
        mesh = jax.sharding.Mesh(jax.devices(), ("x",))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    with ocp.PyTreeCheckpointer() as ckptr:
        metadata = ckptr.metadata(params_path)
        item = {"params": metadata["params"]}

        params = ckptr.restore(
            params_path,
            ocp.args.PyTreeRestore(
                item=item,
                restore_args=jax.tree.map(
                    lambda _: ocp.ArrayRestoreArgs(sharding=sharding, restore_type=restore_type, dtype=dtype),
                    item,
                ),
            ),
        )["params"]

    # If the params were saved with `save_state` during openpi training, every key path will end with "value", which is
    # added by `nnx.State`. We remove the "value" suffix here and always return what NNX calls a "pure dict".
    flat_params = traverse_util.flatten_dict(params)
    if all(kp[-1] == "value" for kp in flat_params):
        flat_params = {kp[:-1]: v for kp, v in flat_params.items()}
    return traverse_util.unflatten_dict(flat_params)
