#!/usr/bin/env python3
"""arm_controller.py — myCobot 280 Pi arm + parallel gripper interface.

Drives the simulated (and real) LIMO Pro Cobot arm via ros_control's
position_controllers/JointTrajectoryController for the arm joints and
effort_controllers/JointPositionController for the gripper fingers.

Services exposed (called by mission_fsm.py):
  /limo_cup/arm/stow     (std_srvs/Trigger)  safe travel pose
  /limo_cup/arm/pick     (std_srvs/Trigger)  grasp cube in front of robot
  /limo_cup/arm/transfer (std_srvs/Trigger)  lift over wall + release

Pose library (joint angles in radians, same joint order as arm_controllers.yaml):
  joint1 (shoulder pan) | joint2 (shoulder pitch) | joint3 (elbow)
  joint4 (wrist pitch)  | joint5 (wrist yaw)      | joint6 (wrist roll)

Gripper convention:
  gripper_left_joint = 0.000 → fully closed (fingers touching / cube gripped)
  gripper_left_joint = 0.025 → fully open   (40 mm across both fingers combined)
"""

import math
import threading
import time

import rospy
import actionlib
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from std_msgs.msg import Float64
from std_srvs.srv import Trigger, TriggerResponse
from sensor_msgs.msg import JointState

# ──────────────────────────────────────────────────────────────────────────────
# Named poses  [j1, j2, j3, j4, j5, j6]  (radians)
#
# Reference frame: arm_joint1 at zero points the gripper straight forward (+x).
# Positive joint2/3 pitch the arm upward; positive joint4 pitches the wrist up.
# ──────────────────────────────────────────────────────────────────────────────
JOINT_NAMES = [
    "arm_joint1", "arm_joint2", "arm_joint3",
    "arm_joint4", "arm_joint5", "arm_joint6",
]

POSE_STOW = [0.0, -0.80, 1.40, -0.60, 0.0, 0.0]
# Tucked back against the chassis — stays inside the LIMO Pro body envelope.

POSE_PREGRASP = [0.0, 0.50, 0.30, -0.80, 0.0, 0.0]
# Arm extended forward and angled down, gripper 15 cm above ground level,
# 10 cm in front of the robot. The robot approaches the cube to this distance.

POSE_GRASP = [0.0, 0.70, 0.60, -1.30, 0.0, 0.0]
# Gripper lowered to cube height (~4 cm above ground).

POSE_LIFT = [0.0, 0.20, 0.50, -0.70, 0.0, 0.0]
# Cube held safely clear of the ground while navigating.

POSE_TRANSFER_APPROACH = [0.0, -0.30, 0.90, -0.60, 0.0, 0.0]
# Arm raised to clear the 10 cm central wall, reaching forward over it.

POSE_TRANSFER_RELEASE = [0.0, -0.10, 1.10, -1.00, 0.0, 0.0]
# Extend further to drop the cube on the far side of the wall.

# Gripper positions
GRIPPER_OPEN   = 0.025   # fully open (40 mm combined gap)
# Geometry: joint origin at y=±0.012 m, finger half-width = 0.004 m.
# Inner face position = 0.012 + p − 0.004 = 0.008 + p.
# 4 cm cube half-width = 0.020 m → inner face must reach 0.020 m → p = 0.012.
# Use 0.012 (exact contact) for a firm but not crushing grip.
GRIPPER_CLOSED = 0.012   # inner face at exactly 20 mm — contacts a 4 cm cube

# Duration constants (seconds)
DUR_FAST   = 1.5
DUR_MEDIUM = 2.0
DUR_SLOW   = 2.5


class ArmController:
    """Full arm+gripper controller for the LIMO Pro Cobot (myCobot 280 Pi)."""

    def __init__(self):
        self.simulate_only = rospy.get_param("~simulate_only", False)
        self._lock = threading.Lock()
        self._js  = {}   # latest joint states, name → position

        # ── joint state monitor ──────────────────────────────────────────
        rospy.Subscriber("/joint_states", JointState, self._js_cb, queue_size=5)

        # ── arm trajectory action client ─────────────────────────────────
        self._arm_client = actionlib.SimpleActionClient(
            "/arm_trajectory_controller/follow_joint_trajectory",
            FollowJointTrajectoryAction,
        )
        rospy.loginfo("[arm] Waiting for arm trajectory controller …")
        self._arm_client.wait_for_server(rospy.Duration(30.0))
        rospy.loginfo("[arm] Arm trajectory controller connected.")

        # ── gripper publishers ───────────────────────────────────────────
        # effort_controllers/JointPositionController → publishes position set-point
        # latch=True: last command is replayed to any late-subscribing controller.
        self._gripper_l_pub = rospy.Publisher(
            "/gripper_left_position_controller/command",
            Float64, queue_size=1, latch=True,
        )
        self._gripper_r_pub = rospy.Publisher(
            "/gripper_right_position_controller/command",
            Float64, queue_size=1, latch=True,
        )

        # ── services ─────────────────────────────────────────────────────
        rospy.Service("/limo_cup/arm/stow",     Trigger, self.svc_stow)
        rospy.Service("/limo_cup/arm/pick",     Trigger, self.svc_pick)
        rospy.Service("/limo_cup/arm/transfer", Trigger, self.svc_transfer)

        # Boot in stow position
        rospy.sleep(2.0)   # give Gazebo time to load controllers
        self._move_arm(POSE_STOW, DUR_SLOW)
        self._set_gripper(GRIPPER_OPEN)
        rospy.loginfo("[arm] Ready — stowed, gripper open.")

    # ── joint state callback ─────────────────────────────────────────────────
    def _js_cb(self, msg):
        with self._lock:
            for name, pos in zip(msg.name, msg.position):
                self._js[name] = pos

    def _joint_pos(self, name):
        with self._lock:
            return self._js.get(name, 0.0)

    # ── low-level motion primitives ──────────────────────────────────────────
    def _move_arm(self, positions, duration=DUR_MEDIUM):
        """Send a single-waypoint trajectory to the arm and wait for completion."""
        goal = FollowJointTrajectoryGoal()
        goal.trajectory = JointTrajectory()
        goal.trajectory.joint_names = JOINT_NAMES
        pt = JointTrajectoryPoint()
        pt.positions  = positions
        pt.velocities = [0.0] * len(JOINT_NAMES)
        pt.time_from_start = rospy.Duration(duration)
        goal.trajectory.points = [pt]
        goal.trajectory.header.stamp = rospy.Time.now()
        self._arm_client.send_goal(goal)
        ok = self._arm_client.wait_for_result(rospy.Duration(duration + 3.0))
        if not ok:
            rospy.logwarn("[arm] Trajectory timeout!")
        return ok

    def _set_gripper(self, position, settle_time=0.6):
        """Publish gripper position set-point and wait for it to settle.
        Guards against publish() to a closed topic (node shutdown race)."""
        if rospy.is_shutdown():
            return
        msg = Float64(data=position)
        try:
            self._gripper_l_pub.publish(msg)
            self._gripper_r_pub.publish(msg)
        except rospy.ROSException as exc:
            rospy.logwarn("[arm] gripper publish failed: %s", exc)
            return
        rospy.sleep(settle_time)

    def _gripper_has_contact(self):
        """Heuristic: left finger did not reach the CLOSED set-point
        → something is in the way → cube is gripped.
        A 4 cm cube stops the finger at ~0.008 m; we expect actual > 0.012 m
        if the gripper is blocked (contact), and ≤ 0.012 m if it closed freely."""
        actual = self._joint_pos("gripper_left_joint")
        # Contact if finger is more than 2 mm above the commanded closed position
        return actual > (GRIPPER_CLOSED + 0.002)

    # ── service handlers ─────────────────────────────────────────────────────
    def svc_stow(self, _req):
        rospy.loginfo("[arm] stow")
        self._set_gripper(GRIPPER_OPEN, settle_time=0.3)
        self._move_arm(POSE_STOW, DUR_SLOW)
        return TriggerResponse(success=True, message="stowed")

    def svc_pick(self, _req):
        """Full grasp sequence: pre-grasp → open → lower → close → lift."""
        rospy.loginfo("[arm] pick: pre-grasp")
        # 1. Move to pre-grasp height with open gripper
        self._set_gripper(GRIPPER_OPEN)
        self._move_arm(POSE_PREGRASP, DUR_MEDIUM)

        # 2. Lower gripper to cube level
        rospy.loginfo("[arm] pick: descend to cube")
        self._move_arm(POSE_GRASP, DUR_MEDIUM)

        # 3. Close gripper
        rospy.loginfo("[arm] pick: closing gripper")
        self._set_gripper(GRIPPER_CLOSED, settle_time=0.8)

        # 4. Verify grasp
        if not self._gripper_has_contact():
            rospy.logwarn("[arm] pick: grasp failed — no finger contact detected")
            self._move_arm(POSE_STOW, DUR_SLOW)
            self._set_gripper(GRIPPER_OPEN)
            return TriggerResponse(success=False, message="grasp_failed: no contact")

        # 5. Lift
        rospy.loginfo("[arm] pick: lifting cube")
        self._move_arm(POSE_LIFT, DUR_MEDIUM)
        rospy.loginfo("[arm] pick: complete")
        return TriggerResponse(success=True, message="grasped")

    def svc_transfer(self, _req):
        """Lift arm over the wall, extend, release, retract, stow."""
        rospy.loginfo("[arm] transfer: approach wall")
        # 1. Raise arm to clear the wall
        self._move_arm(POSE_TRANSFER_APPROACH, DUR_MEDIUM)
        # 2. Extend over the wall
        rospy.loginfo("[arm] transfer: extending over wall")
        self._move_arm(POSE_TRANSFER_RELEASE, DUR_SLOW)
        # 3. Open gripper — drop cube on the far side
        rospy.loginfo("[arm] transfer: releasing cube")
        self._set_gripper(GRIPPER_OPEN, settle_time=0.5)
        # 4. Retract and stow
        rospy.loginfo("[arm] transfer: stowing")
        self._move_arm(POSE_STOW, DUR_SLOW)
        return TriggerResponse(success=True, message="transferred")


if __name__ == "__main__":
    rospy.init_node("arm_controller")
    ArmController()
    rospy.spin()
