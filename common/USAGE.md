# Shared simulation evaluation

Use the same [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin)
checkout and assets for all policies. Install the simulator with SAPIEN,
its renderer and the model dependencies in the same Python environment.
The simulator root must contain `envs`, `assets/embodiments/aloha-agilex`
and either `task_config` or `env_cfg/task_config`. Run the simulator's
render test first. The end-effector adapter also needs the robotics library
Pinocchio (the `pin` distribution). The simulator smoke test used Python
3.10, SAPIEN 3.0.0b1, mplib 0.2.1, toppra 0.6.10, transforms3d 0.4.2,
PyYAML 6.0.3 and Pinocchio 4.1.0.

## Matched trials

The sixteen JSON manifests contain the 100 original seed and instruction
pairs per task and scene. Use the matching file with each method's evaluation
command, with the same trial order for both demonstration variants.
Run from the repository root and set `ROBOTWIN`, `CHECKPOINT`
and `WORK` to local directories.

```bash
TASK=click_bell
SCENE=clean
SEEDS="common/seeds/$TASK/$SCENE.json"
python common/evaluate.py --task "$TASK" --scene "$SCENE" --seeds "$SEEDS" \
  --robotwin "$ROBOTWIN" --checkpoint "$CHECKPOINT" --policy policies/twinvla/adapter.py \
  --action-type ee --output "$WORK/twinvla/$TASK/$SCENE" --limit 1
```

For a full run omit `--limit 1`. For Randomized use `SCENE=random`
and reassign `SEEDS`. Use each method's own `run.py eval` to supply any
model-specific setup. The common entry accepts `--method per|pi05|rail`
for the shared JAX adapter and defaults to `--action-type qpos`.
Add `--dry-run` to validate the manifest without importing the simulator.
External manifests can be a list of `{"seed": 100000, "instruction": "..."}`
objects or a JSON object containing such a list under `records`.

| Task ID | Action limit |
|---|---:|
| `beat_block_hammer` | 400 |
| `click_bell` | 400 |
| `handover_mic` | 600 |
| `hanging_mug` | 900 |
| `move_stapler_pad` | 400 |
| `place_bread_basket` | 700 |
| `stamp_seal` | 400 |
| `turn_switch` | 400 |

The simulator reads these limits from its `_eval_step_limit.yml`. The
included camera configuration sets the head to 640 × 360 with 45° vertical
field of view and both wrists to 320 × 240 with 57°. The Hang Mug scene
uses the experiment's mug and rack placement ranges. The controller sets
joint stiffness and damping to 1000 and 200. For joint targets, the time
scale of 20 yields 21 samples including both endpoints at 250 Hz. For
end-effector targets it uses positive-step damped Pinocchio IK. The
overrides apply only to the current process.

Each run writes `_episode_results.csv` after each episode and
`summary.json` at completion. Rates are fractions. An unstable initial
scene counts as a failed trial. An adapter error interrupts the run.
Choose a fresh output directory each time.
