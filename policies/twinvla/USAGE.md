# TwinVLA

The training driver, paired-demonstration converter and end-effector adapter
are included. Install [TwinVLA](https://github.com/jellyho/TwinVLA) at revision
`d632d9378f3dbd7a9a32854d21b1642c6939f1f6` with its dependencies. Use the
upstream checkout in editable mode. Its model and RLDS loader are unchanged.
The accompanying MIT license covers the upstream code.

The tested stack uses Python 3.10, PyTorch 2.7.1, TensorFlow 2.15.0, TFDS 4.9.2,
SciPy 1.15.3, NumPy 1.26.4 and h5py 3.12.1. Use the Transformers and dlimp
commits in the upstream requirements. The CUDA build of PyTorch must match
the host. Make the upstream `nvidia/Eagle2-1B` assets available in the model
cache. Set `BASE` to the local [initial checkpoint](https://huggingface.co/jellyho/TwinVLA)
directory with `config.json`, `model.safetensors` and `dataset_statistics.json`.

## Convert and train

Run these Bash commands from the repository root.
Set `RAW` to the raw data root, `WORK` to a writable directory,
`ROBOTWIN` to the simulator checkout and `SEEDS` to the trial manifest.
Each recording contains time-aligned JPEG bytes in
`observation/{head,left,right}_camera/rgb`, `joint_action/vector`,
`endpose/{left,right}_endpose` (xyz, wxyz) and `endpose/{left,right}_gripper`.
Each task directory under `$RAW` contains `demo_clean_aloha/` with
`instructions/episodeN.json` (a nonempty `seen` list) and 100 files
`episodeN.hdf5` in the selected demonstration folder.

| MODE | Demonstration folder |
|---|---|
| `observer` | `data_with_observer` |
| `wo_observer` | `data_without_observer` |

```bash
TASK=hanging_mug
MODE=observer
MODEL="$WORK/models/$TASK/$MODE"
python policies/twinvla/prepare.py --task "$TASK" --mode "$MODE" \
  --data-root "$RAW" --output-root "$WORK/rlds"
python policies/twinvla/run.py train --task "$TASK" --data "$WORK/rlds/$MODE" \
  --checkpoint "$BASE" --output "$MODEL" --gpus 4 --steps 20000 --exact-updates
```

The converter pairs three images and both end-effector states at time
*t* with the next pose at *t+1*. It stores 320 × 240 RGB images.
Each arm uses xyz, two rotation columns and the gripper value.
Both modes use all three cameras. Change `MODE` and rerun for the other
demonstrations. Use separate empty output directories.

The policy predicts 20-step chunks. The default global batch is 32 with
four workers across four GPUs. Use `--gpus 8` for the eight-GPU Place Bread
run to retain the same global batch. The vision backbone is frozen.
AdamW uses a peak learning rate of 0.0004 with 1% warmup and cosine decay.
The original training script performs the optimizer step before checking
the zero-based stopping index. The command above uses `--exact-updates`
for exactly 20,000 updates. Omitting that flag reproduces the original
indices 0 through 20000, corresponding to 20,001 updates.
For a one-update sanity check use `--steps 1 --exact-updates --gpus 1
--global-batch 1` with a separate output path.

## Evaluate

```bash
python policies/twinvla/run.py eval --task "$TASK" --robotwin "$ROBOTWIN" \
  --checkpoint "$MODEL" --scene clean --seeds "$SEEDS" \
  --output "$WORK/results/$TASK/$MODE/clean"
```

For Randomized trials change `--scene` to `random`, use the matching
seed file and a distinct output path. The adapter converts the 20-D
predicted pose to 16-D scalar-first quaternion commands, left arm first.
The shared evaluator runs end-effector control. Add `--dry-run` to either
`run.py` command to inspect its arguments without loading models.
