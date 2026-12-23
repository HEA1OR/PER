# PER: Learning Active Perception for Bimanual Manipulation via Role and Viewpoint Prediction

**Wenjiang Xu**<sup>1,2</sup>, **Yanan Hao**<sup>1,2</sup>, **Pengfei Yi**<sup>1,2</sup>, **Yingjie Ma**<sup>1</sup>, **Wanting Li**<sup>1,∗</sup>

<sup>1</sup> Institute of Automation, Chinese Academy of Sciences<br>
<sup>2</sup> School of Artificial Intelligence, University of Chinese Academy of Sciences<br>
<sup>∗</sup> Corresponding author

**[Project page](https://hea1or.github.io/PER/)** · **[arXiv](https://arxiv.org/abs/2612.37531)** · **[Paper (PDF)](https://hea1or.github.io/PER/PER.pdf)**

[Method](#method) · [Results](#results) · [Quick start](#quick-start) · [Training](#training) · [Inference](#inference) · [Evaluation](#evaluation) · [Baselines](#baselines)

**PER** is a vision–language–action policy that learns when and where to look during bimanual manipulation. As one arm manipulates an object, the other can move its wrist camera to keep the interaction in view. The arms can exchange roles or manipulate together within a single action chunk.

## Method

![PER predicts each arm’s role and relative viewpoint, then conditions joint action generation on both predictions.](docs/method.png)

In Hang Mug, the left wrist camera follows the right gripper as it carries the mug toward the rack. The left arm retains its observing role while adjusting the viewing distance and direction to reveal the gap between the handle and the rack.

1. **Shared context.** A PaliGemma backbone encodes the head and wrist images, the robot state, and the language instruction.
2. **Perception Expert.** For each step of a 50-step chunk, this expert predicts an observation score and a five-dimensional viewpoint per arm. Three coordinates locate the camera relative to the manipulating gripper. Two angular offsets describe its viewing direction.
3. **Action Expert.** Conditioned on the shared context, predicted roles, and relative viewpoints, this expert jointly generates both trajectories. Each arm receives six joint positions and one gripper command per step.

[Model implementation](policies/openpi/models/per.py) · [Forward kinematics](policies/openpi/models/aloha_spherical_fk.py) · [Training recipes](policies/recipes.py)

## Results

PER achieved the highest mean success rate in all four settings. We weighted tasks equally and ran 100 trials per policy, task, and setting.

| Platform | Tasks | Clean | Randomized |
|:---|---:|---:|---:|
| RoboTwin 2.0 · ALOHA-AgileX | 8 | **57.38%** | **31.63%** |
| Real robot · Dual Piper arms | 4 | **45.25%** | **28.00%** |

## Quick start

This repository contains the research code for training, offline inference, and closed-loop RoboTwin evaluation. It includes the [trial manifests](common/seeds) for all eight simulated tasks. Training demonstrations, model weights, simulator assets, and physical robot drivers are separate from this release.

Run the Bash examples from the repository root on Linux. With Python 3.10 or newer, you can validate the Hang Mug trial list using only the standard library.

```bash
git clone https://github.com/HEA1OR/PER.git
cd PER
python common/evaluate.py --task hanging_mug --scene clean \
  --robotwin . --checkpoint . --policy policies/adapter.py \
  --method per --output results --dry-run
```

The expected output is `hanging_mug clean, 100 trials, qpos commands`. This check reads the seeds and instructions without loading a policy or starting the simulator.

### Model environment

Use Python 3.11 for PER, π₀.₅, and the RAIL adaptation. The scripts import the adapted openpi modules in [policies/](policies/). Use separate environments for OpenVLA-OFT and TwinVLA.

```bash
python3.11 -m venv "$HOME/.venvs/per"
source "$HOME/.venvs/per/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python policies/check.py
```

The [CPU model check](policies/check.py) uses synthetic inputs and small model components. It checks for finite losses on both sides of the training schedule change, then samples actions without role or viewpoint labels. It requires no external assets.

For GPU training, install the CUDA 12 build of JAX and verify that JAX detects your GPUs.

```bash
python -m pip install "jax[cuda12]==0.5.0"
python -c "import jax; print(jax.devices())"
```

## Training

The example below trains PER on **Hang Mug**. Obtain the π₀.₅ base parameters and PaliGemma tokenizer from the assets used by [openpi](https://github.com/Physical-Intelligence/openpi). Set the following paths to your local copies.

| Variable | Required contents |
|:---|:---|
| `BASE` | Orbax directory containing `_METADATA` from `gs://openpi-assets/checkpoints/pi05_base/params` |
| `PALIGEMMA_TOKENIZER` | Local copy of `gs://big_vision/paligemma_tokenizer.model` |
| `RAW` | Task directory with `data_with_observer/` and matching `instructions/` |
| `WORK` | Writable directory for datasets, runs, and results |

PER training requires annotations of the observing arm and its gripper-relative viewpoint. The converter reads these fields from `frame_tracking` in raw recordings. See the [input specification](policies/INPUT.md) for field names, units, and the alternative aligned HDF5 layout.

```bash
BASE=/path/to/pi05_base/params
export PALIGEMMA_TOKENIZER=/path/to/paligemma_tokenizer.model
RAW=/path/to/hanging_mug
WORK=/path/to/work
TASK=hanging_mug
METHOD=per
DATA="$WORK/$TASK/obs"
RUN="$WORK/$TASK/$METHOD-obs"

python policies/convert.py --variant obs \
  --data "$RAW/data_with_observer" --output "$DATA"

python policies/run.py stats --method "$METHOD" --task "$TASK" \
  --data "$DATA" --output "$RUN/stats"

python policies/run.py train --method "$METHOD" --task "$TASK" \
  --data "$DATA" --stats "$RUN/stats" --checkpoint "$BASE" \
  --output "$RUN/model" --steps 20000 --batch-size 32 --devices 4
```

Skip conversion if `DATA` already contains a compatible LeRobot dataset. Use fresh output paths for each run. The example uses a global batch of 32 and an FSDP group size of four. Set `CUDA_VISIBLE_DEVICES` to select the GPUs.

The Action Expert receives demonstrated roles and viewpoints for the first 15,000 updates and detached predictions from the Perception Expert for the final 5,000. During the second stage, an alignment loss compares the predicted viewpoint with the one recovered from both trajectories via forward kinematics.

## Inference

Keep the tokenizer environment variable set. The checkpoint directory contains both `params/` and `assets/`. For an offline prediction, prepare `frame.npz` with three RGB arrays named `head`, `left`, and `right` (H × W × 3, `uint8`) and a `state` vector of length 14. Order the state as left joints, left gripper, right joints, right gripper.

```bash
CHECKPOINT="$RUN/model/20000"
python policies/run.py predict --method "$METHOD" --task "$TASK" \
  --checkpoint "$CHECKPOINT" --input "$WORK/frame.npz" \
  --prompt "Hang the mug." --output "$RUN/actions.npy"
```

The output is a 50 × 14 array of absolute joint and gripper targets in the same channel order as the state.

## Evaluation

Install [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) and the ALOHA-AgileX assets following the [simulation guide](common/USAGE.md). Use the same simulator checkout and trial manifests for all policies. To test one episode first, add `--limit 1` and choose a separate output directory.

```bash
ROBOTWIN=/path/to/RoboTwin
CHECKPOINT="$RUN/model/20000"
for SCENE in clean random; do
  python policies/run.py eval --method "$METHOD" --task "$TASK" \
    --robotwin "$ROBOTWIN" --checkpoint "$CHECKPOINT" \
    --scene "$SCENE" --seeds "common/seeds/$TASK/$SCENE.json" \
    --output "$RUN/results/$SCENE"
done
```

Each run writes one row per trial to `_episode_results.csv` and a final `summary.json`. The `success_rate` field is a fraction. Multiply by 100 to compare with the table above.

## Baselines

| Policy | Entry point and training data |
|:---|:---|
| [π₀.₅](policies/openpi/models/pi0.py) | Use `--method pi05` with either variant. For manipulation-only data, convert `data_without_observer/` with `--variant plain`. |
| [RAIL](policies/openpi/models/pi0_rail.py) | Use `--method rail` with `obs`. This adaptation jointly processes both arms’ queries and combines manipulation and observation outputs using each arm’s role probabilities. |
| [OpenVLA-OFT](policies/oft/USAGE.md) | Use the OFT converter, training launcher, and joint-space adapter with the upstream RoboTwin implementation. |
| [TwinVLA](policies/twinvla/USAGE.md) | Use the TwinVLA converter, training driver, and end-effector adapter with the upstream model library. |

For the JAX baselines, update `METHOD`, `DATA`, and `RUN` before running the commands. Compute new normalization statistics for each method and demonstration variant.

## License and acknowledgments

The original code in this repository is licensed under the [Apache License 2.0](LICENSE). This work builds on [openpi](https://github.com/Physical-Intelligence/openpi), [LeRobot](https://github.com/huggingface/lerobot), [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin), [OpenVLA-OFT](https://github.com/moojink/openvla-oft), and [TwinVLA](https://github.com/jellyho/TwinVLA). See [THIRD_PARTY.md](THIRD_PARTY.md) for third-party attributions and licenses.
