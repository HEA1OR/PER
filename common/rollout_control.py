"""In-process ALOHA motion control for RoboTwin. No edits to the simulator."""

import numpy as np


class Planner:
    """Use simulator joint order for state, URDF joint order for inverse kinematics."""

    def __init__(self, robot, side, scale, sign):
        self.scale = scale
        self.ik_step_sign = sign
        if sign <= 0:  # Joint command policies need no IK model.
            return
        import pinocchio as pin

        self.origin = getattr(robot, side + "_entity_origion_pose")
        self.model = m = pin.buildModelFromUrdf(getattr(robot, side + "_urdf_path"))
        self.data = m.createData()
        entity = getattr(robot, side + "_entity")
        names = [j.get_name() for j in entity.get_active_joints()]
        active = getattr(robot, side + "_arm_joints_name")
        self.source = [names.index(n) for n in active]
        joints = [m.joints[m.getJointId(n)] for n in active]
        self.qidx = [j.idx_q for j in joints]
        self.vidx = [j.idx_v for j in joints]
        frames = [getattr(robot, side + "_move_group")]
        frames.extend(l.get_name() for l in reversed(entity.get_links()))
        self.frame = next(m.getFrameId(f) for f in frames if m.existFrame(f))

    @staticmethod
    def plan_grippers(now_val, target_val):
        return dict(
            num_step=200, per_step=(target_val - now_val) / 200, result=np.linspace(now_val, target_val, 200)
        )

    def TOPP(self, path, time_step, verbose=False):
        # RoboTwin supplies the two endpoints of one joint command.
        path = np.asarray(path, dtype=np.float64)
        t = np.linspace(0.0, 1.0, self.scale + 1)
        q = np.stack([np.interp(t, [0.0, 1.0], col) for col in path.T], axis=1)
        v = np.gradient(q, axis=0) / time_step
        return t * self.scale * time_step, q, v, np.zeros_like(q), self.scale * time_step

    def plan_path(self, now_qpos, target_pose, **kwargs):
        import pinocchio as pin
        from transforms3d.quaternions import quat2mat

        def transform(pose):
            return pin.SE3(quat2mat(np.asarray(pose.q, dtype=float)), np.asarray(pose.p, dtype=float))

        m, d = self.model, self.data
        start = np.asarray(now_qpos)[self.source].astype(float)
        q = pin.neutral(m)
        q[self.qidx] = start
        target = transform(self.origin).inverse() * transform(target_pose)
        lo, hi = m.lowerPositionLimit, m.upperPositionLimit
        bounded = np.isfinite(lo) & np.isfinite(hi) & (hi > lo)
        for _ in range(180):
            pin.forwardKinematics(m, d, q)
            pin.updateFramePlacement(m, d, self.frame)
            error = pin.log(d.oMf[self.frame].inverse() * target).vector
            if np.linalg.norm(error) < 1e-3:
                break
            J = pin.computeFrameJacobian(m, d, q, self.frame, pin.ReferenceFrame.LOCAL)[:, self.vidx]
            dq = np.zeros(m.nv)
            dq[self.vidx] = self.ik_step_sign * J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), error)
            q = pin.integrate(m, q, 0.6 * dq)
            q[bounded] = np.clip(q[bounded], lo[bounded], hi[bounded])
        else:
            pin.forwardKinematics(m, d, q)
            pin.updateFramePlacement(m, d, self.frame)
            if np.linalg.norm(d.oMf[self.frame].translation - target.translation) >= 0.02:
                return {"status": "Fail"}
        goal = q[self.qidx]
        count = int(np.clip(np.ceil(np.max(np.abs(goal - start)) / 0.01), 20, 200))
        pos = np.linspace(start, goal, count)
        return dict(status="Success", position=pos, velocity=np.gradient(pos, axis=0) * 250.0)


def install(task, cfg):
    from envs.robot import Robot

    # Some simulator builds already resample joint paths inside take_action.
    scale = 1 if hasattr(task, "_scale_topp_result_time") else int(cfg["topp_time_scale"])

    def set_planner(robot, scene=None):
        robot.communication_flag = False
        for side in ("left", "right"):
            planner = Planner(robot, side, scale, cfg["pinocchio_ik_step_sign"])
            setattr(robot, side + "_planner", planner)
            setattr(robot, side + "_mplib_planner", planner)

    Robot.set_planner = set_planner


def check(task, cfg):
    for side in ("left", "right"):
        planner = getattr(task.robot, side + "_planner")
        if (
            planner.ik_step_sign != cfg["pinocchio_ik_step_sign"]
            or planner.scale * getattr(task, "topp_time_scale", 1) != cfg["topp_time_scale"]
            or getattr(task.robot, side + "_joint_stiffness") != cfg["joint_stiffness_override"]
            or getattr(task.robot, side + "_joint_damping") != cfg["joint_damping_override"]
        ):
            raise RuntimeError("Unexpected simulator control settings.")
