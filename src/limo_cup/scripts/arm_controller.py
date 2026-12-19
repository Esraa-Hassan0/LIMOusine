#!/usr/bin/env python3
"""Arm + gripper controller for the LIMO Cobot (LIMO Pro + myCobot 280 + parallel gripper).

Services (std_srvs/Trigger, same names the mission FSM already calls):
  /limo_cup/arm/pick      fine-align to the target cube, grasp it, lift it to the carry pose
  /limo_cup/arm/transfer  dock square to the wall, carry the cube over it, release it, verify
  /limo_cup/arm/stow      travel pose (arm folded above the deck, inside the chassis outline)
  /limo_cup/arm/open, /limo_cup/arm/close   gripper only, for manual testing

The services carry no cube pose, so this node follows the mission itself: the target id comes
from /limo_cup/target_cube and positions from /limo_cup/cubes (map frame). The last known
position of every cube is cached because the camera cannot see a 4 cm cube once the robot is
close to it.

Backends (~backend):
  sim      Gazebo. Position controllers under /arm_ctrl, plus a GRASP ASSIST: once the fingers are
           closed on a cube, the cube is held rigidly to the gripper by teleporting it each tick
           (friction grasping of a 20 g cube is unreliable in ODE). Simulation only.
  mycobot  the real arm through pymycobot (UNTESTED: check sign/offset in config/arm.yaml `real`,
           and try slow moves with the arm clear of everything before running a mission).

All geometry and poses come from config/arm.yaml; the maths is in arm_kinematics.py.
"""
import json
import math
import os
import re
import sys
import threading

import numpy as np
import rospy
import tf2_ros
import yaml
from geometry_msgs.msg import Twist, Vector3
from std_msgs.msg import Float64, String
from std_srvs.srv import Trigger, TriggerResponse
from tf.transformations import (euler_from_quaternion, inverse_matrix, quaternion_from_matrix,
                                quaternion_matrix)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arm_kinematics import Arm  # noqa: E402
from nav_utils import motion_hits  # noqa: E402
import robot_cfg  # noqa: E402

JOINTS = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
FINGERS = ["finger_left_joint", "finger_right_joint"]


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def clip(v, lo, hi):
    return max(lo, min(hi, v))


# ======================================================================================
# backends
# ======================================================================================
class SimBackend:
    streams = True            # the controller interpolates and publishes at 50 Hz

    def __init__(self, cfg):
        from gazebo_msgs.msg import ModelState
        from gazebo_msgs.srv import GetLinkState, GetModelState, GetWorldProperties, SetModelState
        self.ModelState = ModelState
        self.cfg = cfg
        self.model = robot_cfg.model_name()      # Gazebo model: limo, or limo_r1 / limo_r2
        self.L6 = cfg["arm"]["L6"]
        self.pubs = {}
        for j in JOINTS + FINGERS:
            name = j.replace("_joint", "")
            topic = "arm_ctrl/%s_position_controller/command" % name
            self.pubs[j] = rospy.Publisher(topic, Float64, queue_size=1)
        t0 = rospy.Time.now()
        while not rospy.is_shutdown() and any(p.get_num_connections() == 0 for p in self.pubs.values()):
            if (rospy.Time.now() - t0).to_sec() > 90.0:
                rospy.logerr("arm controllers (/arm_ctrl/...) did not appear - is sim.launch running "
                             "and did the controller spawner succeed?")
                break
            rospy.sleep(0.5)
        self.get_link = rospy.ServiceProxy("/gazebo/get_link_state", GetLinkState)
        self.get_model = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
        self.world = rospy.ServiceProxy("/gazebo/get_world_properties", GetWorldProperties)
        self.set_model = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)
        self._hold_get_link = rospy.ServiceProxy("/gazebo/get_link_state", GetLinkState)   # timer thread
        self.hold_name = None
        self.hold_rel = None
        self.hold_timer = None
        self.assist = cfg["sim"]["grasp_assist"]

    # -- commands --
    def command_arm(self, q6):
        for j, v in zip(JOINTS, q6):
            self.pubs[j].publish(Float64(v))

    def command_gripper(self, fq):
        for j in FINGERS:
            self.pubs[j].publish(Float64(fq))

    # -- Gazebo truth helpers --
    @staticmethod
    def _mat(pose):
        m = quaternion_matrix([pose.orientation.x, pose.orientation.y, pose.orientation.z,
                               pose.orientation.w])
        m[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
        return m

    def _link6(self, getter):
        r = getter(self.model + "::arm_link6", "world")
        if not r.success:
            raise RuntimeError("get_link_state %s::arm_link6: %s" % (self.model, r.status_message))
        return self._mat(r.link_state.pose)

    def tcp_world(self):
        t = self._link6(self.get_link)
        return (t @ np.array([0.0, 0.0, self.L6, 1.0]))[:3]

    def cube_models(self):
        return [n for n in self.world().model_names if n.startswith("cube_")]

    def model_xy(self, name):
        r = self.get_model(name, "world")
        return (r.pose.position.x, r.pose.position.y) if r.success else None

    def attach_nearest(self):
        """Hold the cube nearest to the TCP (within sim.attach_dist). Returns its model name."""
        if not self.assist:
            return None
        tcp = self.tcp_world()
        best, best_d = None, self.cfg["sim"]["attach_dist"]
        for name in self.cube_models():
            r = self.get_model(name, "world")
            if not r.success:
                continue
            d = float(np.linalg.norm(np.array([r.pose.position.x, r.pose.position.y,
                                               r.pose.position.z]) - tcp))
            if d < best_d:
                best, best_d, pose = name, d, r.pose
        if best is None:
            return None
        self.hold_rel = inverse_matrix(self._link6(self.get_link)) @ self._mat(pose)
        self.hold_name = best
        period = 1.0 / self.cfg["sim"]["assist_hz"]
        self.hold_timer = rospy.Timer(rospy.Duration(period), self._hold_tick)
        return best

    def _hold_tick(self, _evt):
        name, rel = self.hold_name, self.hold_rel
        if name is None:
            return
        try:
            m = self._link6(self._hold_get_link) @ rel
            st = self.ModelState()
            st.model_name, st.reference_frame = name, "world"
            st.pose.position.x, st.pose.position.y, st.pose.position.z = m[:3, 3]
            q = quaternion_from_matrix(m)
            st.pose.orientation.x, st.pose.orientation.y, st.pose.orientation.z, st.pose.orientation.w = q
            self.set_model(st)       # twist stays zero: no residual velocity when released
        except Exception as e:       # service hiccup: skip this tick
            rospy.logwarn_throttle(5, "grasp assist tick failed: %s", e)

    def detach(self):
        self.hold_name = None
        if self.hold_timer is not None:
            self.hold_timer.shutdown()
            self.hold_timer = None


class MyCobotBackend:
    """Real myCobot 280 through pymycobot. UNTESTED - read config/arm.yaml `real` first."""
    streams = False           # blocking move-to-waypoint instead of 50 Hz streaming

    def __init__(self, cfg):
        from pymycobot.mycobot import MyCobot
        r = cfg["real"]
        self.r = r
        self.max_width = cfg["gripper"]["max_width"]
        self.mc = MyCobot(r["port"], r["baud"])
        rospy.sleep(1.0)

    def command_arm(self, q6):
        r = self.r
        deg = [math.degrees(q) * s + o for q, s, o in zip(q6, r["joint_sign"], r["joint_offset_deg"])]
        self.mc.send_angles(deg, r["speed"])
        rospy.sleep(0.3)
        t0 = rospy.Time.now()
        while not rospy.is_shutdown() and self.mc.is_moving() and (rospy.Time.now() - t0).to_sec() < 15.0:
            rospy.sleep(0.1)

    def command_gripper(self, fq):
        r = self.r
        frac = clip(2.0 * fq / self.max_width, 0.0, 1.0)
        value = r["gripper_closed_value"] + frac * (r["gripper_open_value"] - r["gripper_closed_value"])
        self.mc.set_gripper_value(int(value), r["gripper_speed"])
        rospy.sleep(0.8)

    def attach_nearest(self):
        rospy.logwarn("real arm: grasp NOT verified (add gripper-value / camera check)")
        return "real_cube"

    def detach(self):
        pass

    def model_xy(self, name):
        return None


# ======================================================================================
# controller
# ======================================================================================
class ArmController:
    def __init__(self):
        here = os.path.dirname(os.path.abspath(__file__))
        arm_path = rospy.get_param("~arm_config", os.path.join(here, "..", "config", "arm.yaml"))
        arena_path = rospy.get_param("~config", os.path.join(here, "..", "config", "arena.yaml"))
        with open(arm_path) as f:
            self.cfg = yaml.safe_load(f)
        with open(arena_path) as f:
            arena = yaml.safe_load(f)
        self.arena = arena
        self.cube_size = arena["cube_size"]
        self.own_side = robot_cfg.own_side(arena)
        self.map_frame, self.base_frame = robot_cfg.map_frame(), robot_cfg.frame("base_link")
        self.wall_y = arena["arena"]["wall_y"]
        self.wall_thickness = arena["arena"]["wall_thickness"]
        self.arm = Arm(self.cfg)
        self.dock = self.cfg["dock"]
        self.grip = self.cfg["gripper"]
        self.speed = self.cfg["arm"]["max_joint_speed"]

        self.q = [0.0] * 6          # commanded joint angles (the sim arm spawns at all zeros)
        self.fq = 0.0               # commanded finger position (half the opening width)
        self.holding = False
        self.held_model = None
        self.held_target = None
        self.cubes = []
        self.cache = {}             # cube id -> (x, y) last seen, map frame
        self.target_id = None
        self.lock = threading.Lock()

        self.tf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf)
        self.cmd_pub = rospy.Publisher("cmd_vel", Twist, queue_size=1)
        rospy.Subscriber("limo_cup/cubes", String, self._cubes_cb, queue_size=1)
        rospy.Subscriber("limo_cup/target_cube", String, self._target_cb, queue_size=1)

        backend = rospy.get_param("~backend", "sim")
        self.backend = SimBackend(self.cfg) if backend == "sim" else MyCobotBackend(self.cfg)
        rospy.loginfo("[arm] backend: %s", backend)

        if not self._go_stow():
            rospy.logwarn("[arm] could not reach the stow pose at start-up")
        rospy.Service("limo_cup/arm/pick", Trigger, self.srv_pick)
        rospy.Service("limo_cup/arm/transfer", Trigger, self.srv_transfer)
        rospy.Service("limo_cup/arm/stow", Trigger, self.srv_stow)
        rospy.Service("limo_cup/arm/is_holding", Trigger, self.srv_is_holding)
        rospy.Service("limo_cup/arm/open", Trigger, lambda _r: self._simple(self._open))
        rospy.Service("limo_cup/arm/close", Trigger, lambda _r: self._simple(self._close_on_cube))
        rospy.loginfo("[arm] ready (stowed)")

    # -- inputs ---------------------------------------------------------------------
    def _cubes_cb(self, msg):
        self.cubes = json.loads(msg.data)
        for c in self.cubes:
            self.cache[c["id"]] = (c["x"], c["y"])

    def _target_cb(self, msg):
        self.target_id = msg.data or None

    def target_xy(self):
        if self.target_id is None:
            return None
        for c in self.cubes:
            if c["id"] == self.target_id:
                return (c["x"], c["y"])
        return self.cache.get(self.target_id)

    def _other_floor_cubes(self, exclude_id, ref_xy=None):
        """(x, y) positions of floor cubes other than `exclude_id` (and close same-color dupes)."""
        ref_color = next((c.get("color") for c in self.cubes if c["id"] == exclude_id), None)
        out = []
        for c in self.cubes:
            if c["id"] == exclude_id:
                continue
            if (
                ref_xy is not None
                and ref_color is not None
                and c.get("color") == ref_color
                and math.hypot(c["x"] - ref_xy[0], c["y"] - ref_xy[1]) < 0.07
            ):
                continue
            out.append((c["x"], c["y"]))
        return out

    def robot_pose(self):
        try:
            t = self.tf.lookup_transform(self.map_frame, self.base_frame, rospy.Time(0), rospy.Duration(0.5))
        except Exception:
            return None
        q = t.transform.rotation
        return (t.transform.translation.x, t.transform.translation.y,
                euler_from_quaternion([q.x, q.y, q.z, q.w])[2])

    # -- low level motion -----------------------------------------------------------
    def _q6(self, q4):
        return list(q4) + [0.0, 0.0]

    def _move(self, q6, speed=None, smooth=True):
        """Joint-space move from the current command to q6 (blocking)."""
        speed = speed or self.speed
        q0, q1 = np.array(self.q), np.array(q6, dtype=float)
        if not self.backend.streams:
            self.backend.command_arm(list(q1))
            self.q = list(q1)
            return
        T = max(float(np.max(np.abs(q1 - q0))) / speed, 0.04)
        n = max(1, int(math.ceil(T * 50)))
        rate = rospy.Rate(50)
        for i in range(1, n + 1):
            s = i / n
            if smooth:
                s = s * s * (3 - 2 * s)
            self.q = list(q0 + s * (q1 - q0))
            self.backend.command_arm(self.q)
            rate.sleep()

    def _path(self, qs, speed=None):
        """Follow a list of (q1..q4) waypoints (a straight tip line), constant-speed blending."""
        if not self.backend.streams:                      # real arm: coarse waypoints
            for q in list(qs[::5]) + [qs[-1]]:
                self._move(self._q6(q))
            return
        for q in qs:
            self._move(self._q6(q), speed=speed, smooth=False)

    def _move_fingers(self, fq, speed=None):
        """Move both fingers to half-opening fq (m), slowly enough not to fling a cube."""
        if speed is None:
            speed = self.grip["move_speed"]
        fq = clip(fq, 0.0, self.grip["max_width"] / 2)
        if not self.backend.streams:
            self.backend.command_gripper(fq)
            self.fq = fq
            return
        n = max(1, int(math.ceil(abs(fq - self.fq) / speed * 50)))
        rate = rospy.Rate(50)
        f0 = self.fq
        for i in range(1, n + 1):
            self.fq = f0 + (fq - f0) * i / n
            self.backend.command_gripper(self.fq)
            rate.sleep()

    def _open(self):
        self._move_fingers(self.grip["open_width"] / 2)

    def _close_on_cube(self):
        self._move_fingers((self.cube_size - self.grip["close_margin"]) / 2)

    def _stow_q(self):
        sol = self.arm.ik_point(self.arm.stow_point(), math.pi)
        return None if sol is None else self._q6(sol[0])

    def _go_stow(self):
        q = self._stow_q()
        if q is None:
            return False
        self._move(q)
        if self.holding:
            self._close_on_cube()                         # keep the cube
        else:
            self._move_fingers(self.grip["stow_width"] / 2)
        return True

    def _drive(self, v, w):
        self.cmd_pub.publish(Twist(linear=Vector3(v, 0, 0), angular=Vector3(0, 0, w)))

    def _stop(self):
        self._drive(0.0, 0.0)

    # -- docking --------------------------------------------------------------------
    def _servo_cube(self, timeout=25.0):
        """Fine-align the base so the cube sits at cube_r_des from the arm shoulder, roughly ahead.
        Only rotates and creeps; the arm's joint 1 absorbs the remaining lateral error."""
        d, mx = self.dock, self.arm.mx
        t0, rate, reversed_d = rospy.Time.now(), rospy.Rate(20), 0.0
        while not rospy.is_shutdown() and (rospy.Time.now() - t0).to_sec() < timeout:
            pose, cxy = self.robot_pose(), self.target_xy()
            if pose is None or cxy is None:
                self._stop()
                rate.sleep()
                continue
            x, y, yaw = pose
            dx, dy = cxy[0] - x, cxy[1] - y
            bx, by = math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy
            r = math.hypot(bx - mx, by)
            bearing = math.atan2(by, bx - mx)
            err = r - d["cube_r_des"]
            if abs(err) <= d["cube_r_tol"] and abs(bearing) < 0.08 and bx > 0:
                self._stop()
                return True
            if abs(bearing) > 0.08 or bx <= 0:
                w = clip(2.0 * bearing, -d["turn_speed"], d["turn_speed"])
                cmd_v, cmd_w = 0.0, (w if abs(w) >= 0.40 else math.copysign(0.40, w))
            else:
                v = clip(1.5 * err, -d["creep_speed"], d["creep_speed"])
                if v < 0:
                    reversed_d += -v * 0.05
                    if reversed_d > d["max_reverse"]:
                        self._stop()
                        rospy.logwarn("[arm] cube too close and reverse budget used up")
                        return False
                cmd_v, cmd_w = v, clip(1.2 * bearing, -0.25, 0.25)
            other_pts = self._other_floor_cubes(self.target_id, ref_xy=cxy)
            if motion_hits(pose, cmd_v, cmd_w, other_pts, horizon=0.25, dt=0.05, margin=0.028) is not None:
                self._stop()
                rospy.logwarn("[arm] aborting base servo to avoid hitting a nearby floor cube")
                return False
            self._drive(cmd_v, cmd_w)
            rate.sleep()
        self._stop()
        return False

    def _wall_dist(self, pose):
        return (self.wall_y - pose[1]) * (-self.own_side)

    def _dock_wall(self, timeout=25.0):
        """Square up to the wall and stop anywhere inside the window where the arm can reach over it.

        The window is [wall_dist_min + 0.01, wall_dist + wall_dist_tol] (base_link to the wall line).
        Rules that keep this from dithering or touching the wall:
          * never spin in place closer than SAFE_SPIN (the chassis corners sweep 0.194 m, the wall
            face is 0.025 m from its line): back straight out first, then turn;
          * forward creep never drops below `creep_min` (the skid-steer deadband), and a creep
            that makes no progress is boosted instead of being mistaken for a docked state;
          * the yaw tolerance is wide (the map-frame yaw is only good to a few degrees) and is
            widened again at the very end, because a transfer from 8 degrees off still works."""
        d = self.dock
        yaw_goal = math.pi / 2 if self.own_side < 0 else -math.pi / 2
        dmin, dmax = d["wall_dist_min"], d["wall_dist_max"]
        lo, hi = dmin + 0.01, d["wall_dist"] + d["wall_dist_tol"]
        SAFE_SPIN = 0.30
        v_min, v_max = d.get("creep_min", 0.06), 0.12
        t0, rate, reversed_d = rospy.Time.now(), rospy.Rate(20), 0.0
        prog_t, prog_d, boost = None, None, 0.0
        dist, yerr = None, None
        while not rospy.is_shutdown() and (rospy.Time.now() - t0).to_sec() < timeout:
            pose = self.robot_pose()
            if pose is None:
                self._stop()
                rate.sleep()
                continue
            dist = self._wall_dist(pose)
            yerr = wrap(yaw_goal - pose[2])
            if dist > dmax + 0.70:
                self._stop()
                rospy.logerr("[arm] %.2f m from the wall: too far to dock blindly", dist)
                return False
            yaw_ok = abs(yerr) <= d["yaw_tol"]
            if lo <= dist <= hi and yaw_ok:
                self._stop()
                rospy.loginfo("[arm] docked at %.3f m, yaw error %.1f deg", dist, math.degrees(yerr))
                return True
            if dist < lo:
                # too close: reverse straight (heading hold only), never rotate here
                reversed_d += 0.08 * 0.05
                if reversed_d > d["max_reverse"]:
                    self._stop()
                    rospy.logwarn("[arm] reverse budget used up at %.3f m from the wall", dist)
                    break
                cmd_v, cmd_w = -0.06, clip(1.5 * yerr, -0.20, 0.20)
                prog_t = None
            elif not yaw_ok and dist < SAFE_SPIN:
                # need to turn but too close to the wall to swing the corners: back out first
                reversed_d += 0.08 * 0.05
                if reversed_d > d["max_reverse"]:
                    self._stop()
                    rospy.logwarn("[arm] cannot back out far enough to turn (%.3f m)", dist)
                    break
                cmd_v, cmd_w = -0.06, clip(1.2 * yerr, -0.20, 0.20)
                prog_t = None
            elif not yaw_ok:
                w = clip(1.8 * yerr, -d["turn_speed"], d["turn_speed"])
                cmd_v, cmd_w = 0.0, (w if abs(w) >= 0.40 else math.copysign(0.40, yerr))
                prog_t = None
            else:
                # yaw is fine and dist > hi: creep forward with heading hold
                now = rospy.Time.now()
                if prog_t is None or abs(dist - prog_d) >= 0.01:
                    prog_t, prog_d = now, dist
                elif (now - prog_t).to_sec() >= 1.2:
                    boost = min(boost + 0.03, 0.10)      # not moving: deadband or light contact
                    prog_t, prog_d = now, dist
                v = clip(1.2 * (dist - d["wall_dist"]), v_min, v_max) + boost
                cmd_v, cmd_w = min(v, 0.12), clip(1.5 * yerr, -0.25, 0.25)
            other_pts = self._other_floor_cubes(self.held_target)
            if motion_hits(pose, cmd_v, cmd_w, other_pts, horizon=0.25, dt=0.05, margin=0.028) is not None:
                self._stop()
                rospy.logwarn("[arm] aborting base servo to avoid hitting a nearby floor cube")
                return False
            self._drive(cmd_v, cmd_w)
            rate.sleep()
        self._stop()
        if dist is not None and lo - 0.01 <= dist <= dmax and yerr is not None \
                and abs(yerr) <= d.get("yaw_tol_final", d["yaw_tol"]):
            rospy.logwarn("[arm] dock timeout, but %.3f m / %.1f deg is inside the reach window: going on",
                          dist, math.degrees(yerr))
            return True
        rospy.logwarn("[arm] dock failed: dist=%s yaw_err=%s deg",
                      "n/a" if dist is None else "%.3f" % dist,
                      "n/a" if yerr is None else "%.1f" % math.degrees(yerr))
        return False

    # -- services -------------------------------------------------------------------
    def _simple(self, fn):
        with self.lock:
            fn()
        return TriggerResponse(success=True, message="ok")

    def _fail(self, msg, stow=True):
        rospy.logwarn("[arm] %s", msg)
        try:
            if not self.holding:
                self._open()
            if stow:
                self._go_stow()
        except Exception as e:
            rospy.logwarn("[arm] recovery move failed: %s", e)
        return TriggerResponse(success=False, message=msg)

    def srv_stow(self, _req):
        with self.lock:
            ok = self._go_stow()
        return TriggerResponse(success=ok, message="stowed" if ok else "no stow solution")

    def srv_is_holding(self, _req):
        with self.lock:
            holding = self.holding
            target = self.held_target
        return TriggerResponse(success=holding,
                               message="holding %s" % target if holding else "not holding")

    def srv_pick(self, _req):
        with self.lock:
            tid = self.target_id
            if self.holding:
                if self.held_target == tid:
                    return TriggerResponse(success=True, message="already holding it")
                rospy.logwarn("[arm] holding %s but asked for %s: putting it down here",
                              self.held_target, tid)
                self.backend.detach()
                self._open()
                self.holding, self.held_model, self.held_target = False, None, None
                self._go_stow()
            cxy = self.target_xy()
            if cxy is None:
                return self._fail("no target cube known", stow=False)
            if not self._servo_cube():
                return self._fail("could not align to cube %s" % tid)
            pose, cxy = self.robot_pose(), self.target_xy()
            if pose is None:
                return self._fail("no robot pose")
            x, y, yaw = pose
            dx, dy = cxy[0] - x, cxy[1] - y
            bxy = (math.cos(yaw) * dx + math.sin(yaw) * dy, -math.sin(yaw) * dx + math.cos(yaw) * dy)
            plan = self.arm.pick_plan(bxy, self.cube_size)
            if plan is None:
                return self._fail("cube at (%.2f, %.2f) in base_link is out of the arm's reach" % bxy)
            rospy.loginfo("[arm] pick %s: cube at (%.3f, %.3f) in base_link, tool pitch %.0f deg",
                          tid, bxy[0], bxy[1], math.degrees(plan["pitch"]))
            try:
                self._open()
                self._move(self._q6(plan["q_hover"]))
                self._path(plan["up"])
                self._path(plan["down"], speed=0.5)
                self._close_on_cube()
                rospy.sleep(0.1)
                model = self.backend.attach_nearest()
                if model is None:
                    self.backend.detach()
                    self._path(plan["down"][::-1])
                    return self._fail("nothing between the fingers after closing (missed %s)" % tid)
                self._path(plan["down"][::-1], speed=0.6)
                self._path(plan["up"][::-1])
                self.holding, self.held_model, self.held_target = True, model, tid
                self._go_stow()
            except Exception as e:
                self.backend.detach()
                return self._fail("pick failed: %s" % e)
            return TriggerResponse(success=True, message="grasped %s (%s)" % (tid, model))

    def srv_transfer(self, _req):
        with self.lock:
            if not self.holding:
                return self._fail("transfer requested but no cube is held", stow=False)
            if not self._dock_wall():
                return self._fail("could not dock to the wall")
            pose = self.robot_pose()
            dist = self._wall_dist(pose) if pose else self.dock["wall_dist"]
            plan = self.arm.transfer_plan(dist)
            if plan is None:
                return self._fail("no arm solution to clear the wall from %.2f m" % dist)
            rospy.loginfo("[arm] transfer from %.3f m, tool pitch %.0f deg", dist, math.degrees(plan["pitch"]))
            model = self.held_model
            released = False
            try:
                self._move(self._q6(plan["cross"][0]))
                self._path(plan["cross"], speed=0.8)
                # self._path(plan["lower"], speed=0.5)
                rospy.sleep(0.3)
                self.backend.detach()                     # release: the cube drops and settles
                released = True
                # The cube is no longer held even if the retract/stow below fails.
                self.holding, self.held_model, self.held_target = False, None, None
                self._open()
                rospy.sleep(1.0)
                # self._path(plan["lower"][::-1], speed=0.6)
                self._path(plan["cross"][::-1], speed=0.8)
                self._go_stow()
            except Exception as e:
                if released:
                    return self._fail("transfer failed after release: %s" % e)
                return self._fail("transfer failed: %s" % e)
            ok, note = self._verify_transferred(model)
            if not ok:
                rospy.logwarn("[arm] transfer NOT counted: %s (dock distance was %.3f m)", note, dist)
            return TriggerResponse(success=ok, message=note)

    def _verify_transferred(self, model):
        """A cube only counts once it rests fully inside the opposing area. In simulation we can
        check; on the real robot there is no sensor for it yet (returns True, with a warning)."""
        xy = self.backend.model_xy(model) if model else None
        if xy is None:
            rospy.logwarn("[arm] drop not verified (no ground truth) - assuming success")
            return True, "released (unverified)"
        past = (xy[1] - self.wall_y) * (-self.own_side)       # >0: on the opposing side
        need = self.cube_size / 2 + self.wall_thickness / 2 + 0.005
        if past >= need:
            rospy.loginfo("[arm] %s rests %.3f m past the wall: transferred", model, past)
            return True, "transferred"
        return False, "%s ended %.3f m from the wall line (need > %.3f)" % (model, past, need)


if __name__ == "__main__":
    rospy.init_node("arm_controller")
    ArmController()
    rospy.spin()
