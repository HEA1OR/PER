# OpenVLA-OFT

Use the public [RoboTwin policy](https://github.com/RoboTwin-Platform/RoboTwin/tree/main/policy/openvla-oft) and its ALOHA dependencies. Keep the external checkout intact, including **prismatic**, **experiments/robot** and **vla-scripts**. The package supplies the demonstration converter, launch configuration and joint-space evaluation adapter. It uses the upstream fine-tuner, LoRA merger and policy utilities directly.

On Linux the training stack uses Python 3.10, PyTorch 2.2, torchvision 0.17, TensorFlow 2.15, tensorflow-datasets 4.9.3, PEFT 0.11.1, timm 0.9.10, draccus 0.8, diffusers 0.30.3 and the OFT forks of Transformers and dlimp. Use the [OFT setup instructions](https://github.com/moojink/openvla-oft/blob/main/SETUP.md). The converter needs h5py, NumPy and Pillow. Evaluation also needs the simulator and its assets. Use a trusted local OpenVLA-7B snapshot with its tokenizer, processor, model files and weights. The upstream loader executes model code. The launcher keeps checkpoint configuration edits in a temporary directory.

## Inputs

Run the commands from the repository root. Set ROBOTWIN to the RoboTwin checkout and BASE to the local model directory. Use a separate directory per task and demonstration variant. The commands are identical for manipulation-only and cooperative observation demonstrations.

If a prepared TFDS root is available, skip conversion. Otherwise set PAIRS to the directory containing one subdirectory per episode, each with an episode_*.hdf5 file and instructions.json. The JSON field **instructions** must hold a nonempty list of strings. The HDF5 fields **observations/qpos** and **action** have shape (T, 14) and contain matched current states and next absolute joint targets. Each arm contributes six joints and one gripper, left before right. Camera fields **cam_high**, **cam_left_wrist** and **cam_right_wrist** under **observations/images** contain T encoded RGB images each. The converter preserves the existing pairing and resizes to 256 × 256. The original converter reserves 5% of episodes for validation after shuffling with seed 42. Use **--val-fraction 0** for training on all input episodes.

~~~bash
python policies/oft/prepare.py --data "$PAIRS" --output "$TFDS"
python policies/oft/run.py train --task hanging_mug --robotwin "$ROBOTWIN" \
  --data "$TFDS" --checkpoint "$BASE" --output "$RUN"
~~~

TFDS is the parent of **aloha_move_can_pot/1.0.0**. This is the upstream schema key for every task. Training uses four GPUs with four samples per GPU and two gradient accumulation steps, rank-32 LoRA, FiLM, a continuous L1 head and 20,000 updates. The learning rate starts at 0.0005 and decays at step 5,000. The launcher merges the adapter after training. Keep the merged weights, statistics, processor and component files together.

## Simulation

Set CLEAN and RANDOM to the corresponding seed JSON files. Use separate output directories. Each prediction consumes the head and both wrist images and the joint state, then executes 25 joint targets.

~~~bash
python policies/oft/run.py eval --robotwin "$ROBOTWIN" --task hanging_mug \
  --checkpoint "$RUN/hanging_mug--20000_chkpt" \
  --scene clean --seeds "$CLEAN" --output "$RESULTS/clean"
python policies/oft/run.py eval --robotwin "$ROBOTWIN" --task hanging_mug \
  --checkpoint "$RUN/hanging_mug--20000_chkpt" \
  --scene random --seeds "$RANDOM" --output "$RESULTS/random"
~~~

Append **--dry-run** to either run.py command to inspect its invocation without loading a model or creating files.
