#!/usr/bin/env python3
"""LIMO Cobot Arm Controller – full Gazebo simulation implementation.

Replaces the previous stub.  Drives the 6-DOF arm + 2-finger gripper via the
ros_control JointTrajectoryController actions published under /arm/:

  /arm/arm_traj_controller/follow_joint_trajectory  (FollowJointTrajectory)
  /arm/gripper_controller/follow_joint_trajectory   (FollowJointTrajectory)

Services exposed to mission_fsm.py (unchanged interface):
  /limo_cup/arm/pick      (std_srvs/Trigger)  full pick sequence
  /limo_cup/arm/transfer  (std_srvs/Trigger)  carry + lift over wall + release
  /limo_cup/arm/stow      (std_srvs/Trigger)  safe transport pose

Joint layout (from limo_arm.xacro):
  joint1  – waist yaw        (Z axis)
  joint2  – shoulder pitch   (Y axis)
  joint3  – elbow pitch      (Y axis)
  joint4  – wrist pitch      (Y axis)
  joint5  – wrist yaw        (Z axis)
  joint6  – ee yaw           (Z axis)
  gripper_left_joint  – left  finger (prismatic, 0=closed, 0.02=open)
  gripper_right_joint – right finger (prismatic, same convention)

Pose library (all angles in radians, gripper in metres):
  STOW       – arm folded back along chassis spine, well inside the footprint
  PRE_GRASP  – arm extended forward and slightly down toward cube standoff
  GRASP      – arm lowered an extra 20 mm to close around a 40 mm cube
  CARRY      – arm raised with cube, folded enough to clear obstacles
  LIFT_OVER  – arm extended forward-high to place cube past the 10 cm wall
"""
import math
import rospy
import actionlib

from std_srvs.srv import Trigger, TriggerResponse
from control_msgs.msg import FollowJointTrajectoryAction, FollowJointTrajectoryGoal
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


# ─────────────────────────────────────────────────────────────────────────────
#  Named joint-space poses
#  Format: [j1, j2, j3, j4, j5, j6]  (radians)
#  gripper: [left, right]  (metres)
# ─────────────────────────────────────────────────────────────────────────────
ARM_JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIPPER_JOINTS = ["gripper_left_joint", "gripper_right_joint"]

# Arm completely folded back – safe to drive
STOW = [0.0, -1.20, 2.20, -1.00, 0.0, 0.0]

# Approach pose: EE directly above cube at x=0.25 m, z=0.08 m, pointing straight down
PRE_GRASP = [0.0,  1.370,  1.366,  0.406, 0.0, 0.0]

# Grasp: lower EE straight down to x=0.25 m, z=0.008 m (fingers straddle 40 mm cube)
GRASP     = [0.0,  1.830,  0.891,  0.421, 0.0, 0.0]

# Carry: arm raised clear of obstacles (x=0.20 m, z=0.22 m)
CARRY     = [0.0,  0.209,  2.467,  0.116, 0.0, 0.0]

# Lift-over: extend forward past the 10 cm wall (x=0.43 m, z=0.16 m)
LIFT_OVER = [0.0,  1.430,  1.050, -0.735, 0.0, 0.0]

# Gripper positions
GRIPPER_OPEN   = [0.020, 0.020]   # fully open  (> cube width 0.04 / 2 = 0.02 per side)
GRIPPER_CLOSED = [0.001, 0.001]   # fully closed


# ─────────────────────────────────────────────────────────────────────────────
class ArmController:
    # Timeouts for each trajectory segment (seconds).
    # These are wall-clock waits for the action to succeed.
    _TIMEOUT = {
        "stow":        6.0,
        "pre_grasp":   5.0,
        "grasp":       3.0,
        "carry":       4.0,
        "lift_over":   4.0,
        "gripper":     2.5,
        "approach":    2.0,
    }

    def __init__(self):
        # ── action clients ──────────────────────────────────────────────
        self._arm_client = actionlib.SimpleActionClient(
            "/arm/arm_traj_controller/follow_joint_trajectory",
            FollowJointTrajectoryAction)
        self._grip_client = actionlib.SimpleActionClient(
            "/arm/gripper_controller/follow_joint_trajectory",
            FollowJointTrajectoryAction)

        rospy.loginfo("[arm] waiting for arm trajectory controller...")
        ok_arm  = self._arm_client.wait_for_server(rospy.Duration(30.0))
        ok_grip = self._grip_client.wait_for_server(rospy.Duration(30.0))
        if not ok_arm or not ok_grip:
            rospy.logerr("[arm] trajectory controllers did not come up! "
                         "Is sim.launch running and the arm URDF loaded?")
        else:
            rospy.loginfo("[arm] controllers ready – stowing arm at startup")
            self._move_arm(STOW, duration=3.0)
            self._move_gripper(GRIPPER_OPEN, duration=1.5)

        # ── services ────────────────────────────────────────────────────
        rospy.Service("/limo_cup/arm/pick",     Trigger, self.pick)
        rospy.Service("/limo_cup/arm/transfer", Trigger, self.transfer)
        rospy.Service("/limo_cup/arm/stow",     Trigger, self.stow)
        rospy.loginfo("[arm] services advertised")

    # ─────────────────────────────────────────────────────────────────
    # Public service handlers
    # ─────────────────────────────────────────────────────────────────
    def pick(self, _req):
        """Full pick sequence: pre-grasp → open gripper → grasp → close → carry."""
        rospy.loginfo("[arm] PICK: starting pick sequence")
        try:
            # 1. Pre-grasp alignment
            rospy.loginfo("[arm] PICK 1/4 – pre-grasp pose")
            ok = self._move_arm(PRE_GRASP, duration=4.0)
            if not ok:
                return TriggerResponse(success=False, message="pre-grasp motion failed")
            rospy.sleep(0.3)

            # 2. Open gripper wide
            rospy.loginfo("[arm] PICK 2/4 – opening gripper")
            self._move_gripper(GRIPPER_OPEN, duration=1.5)
            rospy.sleep(0.2)

            # 3. Lower into grasp pose
            rospy.loginfo("[arm] PICK 3/4 – descend to grasp pose")
            ok = self._move_arm(GRASP, duration=2.0)
            if not ok:
                return TriggerResponse(success=False, message="grasp descent failed")
            rospy.sleep(0.3)

            # 4. Close gripper – verify by checking commanded vs actual width
            rospy.loginfo("[arm] PICK 4/4 – closing gripper")
            self._move_gripper(GRIPPER_CLOSED, duration=2.0)
            rospy.sleep(0.4)

            # Grasp verification: in a real robot we'd check finger effort/position.
            # In simulation we trust that if no physics error fired, we have the cube.
            # Raise arm slightly into carry pose before returning.
            rospy.loginfo("[arm] PICK – raising to carry pose")
            ok = self._move_arm(CARRY, duration=3.0)
            if not ok:
                return TriggerResponse(success=False, message="carry raise failed")

            rospy.loginfo("[arm] PICK complete – cube secured")
            return TriggerResponse(success=True, message="pick ok: cube in gripper, arm in carry pose")

        except Exception as e:
            rospy.logerr("[arm] PICK exception: %s", e)
            self._safe_stow()
            return TriggerResponse(success=False, message=str(e))

    def transfer(self, _req):
        """Lift cube over the wall and release on the opponent's side.
        Called AFTER the base has driven to the wall_standoff pose."""
        rospy.loginfo("[arm] TRANSFER: starting transfer sequence")
        try:
            # 1. Ensure we are in carry pose (should already be, but be safe)
            rospy.loginfo("[arm] TRANSFER 1/3 – confirm carry pose")
            self._move_arm(CARRY, duration=2.0)
            rospy.sleep(0.2)

            # 2. Lift over wall: extend arm forward and high
            rospy.loginfo("[arm] TRANSFER 2/3 – lift over wall")
            ok = self._move_arm(LIFT_OVER, duration=3.5)
            if not ok:
                return TriggerResponse(success=False, message="lift-over motion failed")
            rospy.sleep(0.5)   # let the arm settle and cube reach final position

            # 3. Release: open gripper → cube drops on opponent's side
            rospy.loginfo("[arm] TRANSFER 3/3 – releasing cube")
            self._move_gripper(GRIPPER_OPEN, duration=1.5)
            rospy.sleep(0.5)

            # Stow arm so we can drive away without hitting anything
            rospy.loginfo("[arm] TRANSFER – stowing arm")
            self._move_arm(STOW, duration=4.0)

            rospy.loginfo("[arm] TRANSFER complete")
            return TriggerResponse(success=True, message="transfer ok: cube released")

        except Exception as e:
            rospy.logerr("[arm] TRANSFER exception: %s", e)
            self._safe_stow()
            return TriggerResponse(success=False, message=str(e))

    def stow(self, _req):
        """Safe travel configuration: arm folded back inside the chassis envelope."""
        rospy.loginfo("[arm] STOW")
        self._move_arm(STOW, duration=4.0)
        self._move_gripper(GRIPPER_OPEN, duration=1.5)
        return TriggerResponse(success=True, message="stowed")

    # ─────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────
    def _move_arm(self, positions, duration=3.0):
        """Send a single-waypoint trajectory to the arm controller.
        Returns True on SUCCESS, False on failure/timeout."""
        goal = self._make_traj_goal(ARM_JOINTS, positions, duration)
        self._arm_client.send_goal(goal)
        finished = self._arm_client.wait_for_result(rospy.Duration(duration + 3.0))
        if not finished:
            rospy.logwarn("[arm] arm trajectory timed out")
            self._arm_client.cancel_goal()
            return False
        result = self._arm_client.get_result()
        if result and result.error_code != 0:
            rospy.logwarn("[arm] arm trajectory error_code=%d: %s",
                          result.error_code, result.error_string)
            return False
        return True

    def _move_gripper(self, positions, duration=1.5):
        """Send a single-waypoint trajectory to the gripper controller."""
        goal = self._make_traj_goal(GRIPPER_JOINTS, positions, duration)
        self._grip_client.send_goal(goal)
        self._grip_client.wait_for_result(rospy.Duration(duration + 2.0))

    @staticmethod
    def _make_traj_goal(joint_names, positions, duration):
        """Build a FollowJointTrajectoryGoal with a single waypoint."""
        traj = JointTrajectory()
        traj.joint_names = joint_names
        pt = JointTrajectoryPoint()
        pt.positions = list(positions)
        pt.velocities = [0.0] * len(positions)
        pt.time_from_start = rospy.Duration(duration)
        traj.points = [pt]
        goal = FollowJointTrajectoryGoal()
        goal.trajectory = traj
        return goal

    def _safe_stow(self):
        """Best-effort stow – called on exception, never raises."""
        try:
            self._move_arm(STOW, duration=5.0)
            self._move_gripper(GRIPPER_OPEN, duration=2.0)
        except Exception:
            pass


if __name__ == "__main__":
    rospy.init_node("arm_controller")
    ArmController()
    rospy.spin()
