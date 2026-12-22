# Preparing PER, RAIL and pi0.5 demonstrations

Run the commands from the repository root.
Use one task and one demonstration variant per output directory. The converter uses
`h5py`, NumPy, OpenCV and LeRobot v2.1 (tested with revision
`a445d9c9da6bea99a8972daa4fe1fdd053d711d2`). If your data already have the
LeRobot schema below, pass their directory directly to training.

```sh
python policies/convert.py --variant obs --data "$TASK/data_with_observer" --output "$DATA/obs"
python policies/convert.py --variant plain --data "$TASK/data_without_observer" --output "$DATA/plain"
```

Use `obs` for PER, RAIL and pi0.5 with observation demonstrations. Use `plain`
for pi0.5 trained on manipulation-only demonstrations. Select the corresponding
recordings in each case. The converter never removes a moving arm from an episode.
It creates a fresh local directory, sorts episodes numerically and samples one
instruction per episode (`--seed 0`). Use `--limit 1` for a small check.

## Raw RoboTwin recordings

Each `episodeN.hdf5` has a matching `$TASK/instructions/episodeN.json` with
a nonempty `seen` list of instructions. Required fields share the same frame count.

- `joint_action/{left_arm,left_gripper,right_arm,right_gripper}` contains
  six joints and one gripper value per side. State uses frame t, action uses
  absolute joint and gripper positions at t+1. The last raw frame has no target.
- `observation/{head_camera,left_camera,right_camera}/rgb` holds encoded camera
  frames. The converter follows the OpenCV decode, 640 x 480 resize and JPEG
  round trip of the original training pipeline, with no extra channel swap.
- For `obs`, `frame_tracking/observer_arm` contains `left`, `right` or `none`.
  A value of 1 denotes observation. The default hard labels use a 25-frame
  settling interval at the start of each observing stage, during which both
  labels are zero. Soft labels interpolate over up to ten frames on each side
  of a boundary. Adjust `--guard` and `--window` for the recording protocol.
- For `obs`, the recorded `frame_tracking/observer_in_operator_spherical`
  (radius, azimuth, polar angle) and `frame_tracking/observer_dir_offset_angles`
  (two direction offsets) form a single five-value viewpoint per frame.
  Preserve the recorded units of meters and degrees. These annotations are
  required in addition to standard RoboTwin camera and action data.

## Already aligned HDF5 episodes

For existing role annotations, prefer the original aligned episodes. Pass the
parent of `episode_N/{episode_N.hdf5,instructions.json}` as `--data`.
The JSON field is `instructions`. The file contains `observations/qpos`,
`action` (both T x 14), and `observations/images/{cam_high,cam_left_wrist,cam_right_wrist}`.
The `obs` variant also reads `observations/{left,right}_arm_{state,state_hard,dim}`,
`observations/perception_arm_dim` (one scalar per row each), and
`observations/perception_qpos` (T x 5). This path preserves existing labels
and image alignment without further role smoothing or temporal shifts.

## Output

The local dataset uses 50 Hz timestamps. LeRobot stores images under
`observation.images.*`, float32 vectors under `observation.state` and `action`,
and the auxiliary arrays under `observation.*` with the same field names as
the aligned input. The arm and viewpoint dimensions are 6, 6 and 5.
LeRobot supplies task text and builds temporal padding masks when sampling
action chunks. The policy loader derives the prompt from the task text.
