#!/usr/bin/env python3
"""Offline test of scripts/arm_controller.py WITHOUT ROS or Gazebo.

rospy / tf / gazebo are replaced by a tiny fake world (kinematic robot driven by /cmd_vel, one
cube). The real ArmController code runs against it, so frame conventions, docking loops and the
pick / transfer sequences are exercised end to end. Run:  python3 test/test_arm_logic.py
"""
import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))


# ---------------- fake rospy ----------------
class World:
    t = 0.0
    robot = [0.0, -0.40, 0.0]            # x, y, yaw in map
    cmd = (0.0, 0.0)
    cube = {"id": "cube_red_1", "x": 0.25, "y": -0.40, "z": 0.02, "held": False}
    ctrl = None
    min_cross_z = 9.0
    wall_hits = 0

    @classmethod
    def step(cls, dt):
        cls.t += dt
        v, w = cls.cmd
        x, y, yaw = cls.robot
        cls.robot = [x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt, yaw + w * dt]
        # nose must never pass the wall centre line (y = 0)
        nose = cls.robot[1] + 0.161 * math.sin(cls.robot[2])
        if nose > -0.0:
            cls.wall_hits += 1


class Dur:
    def __init__(self, s=0.0): self.s = s
    def to_sec(self): return self.s
    def __sub__(self, o): return Dur(self.s - o.s)
    def __gt__(self, o): return self.s > (o.s if isinstance(o, Dur) else o)


class FakeTime(Dur):
    @staticmethod
    def now(): return FakeTime(World.t)
    def __sub__(self, o): return Dur(self.s - o.s)


rospy = types.ModuleType("rospy")
rospy.Time = FakeTime
rospy.Duration = Dur
rospy.is_shutdown = lambda: False
rospy.sleep = lambda d: World.step(d if isinstance(d, float) else d.s)
rospy.loginfo = rospy.logwarn = rospy.logerr = lambda *a, **k: None
rospy.logwarn_throttle = lambda *a, **k: None
rospy.get_param = lambda name, default=None: {"~backend": "sim"}.get(name, default if default is not None else None)


class Rate:
    def __init__(self, hz): self.dt = 1.0 / hz
    def sleep(self): World.step(self.dt)


rospy.Rate = Rate
rospy.Publisher = lambda topic, *a, **k: types.SimpleNamespace(
    publish=lambda m: setattr(World, "cmd", (m.linear.x, m.angular.z)) if topic in ("/cmd_vel", "cmd_vel") else None,
    get_num_connections=lambda: 1)
rospy.Subscriber = lambda *a, **k: None
rospy.Service = lambda *a, **k: None
sys.modules["rospy"] = rospy

tf2 = types.ModuleType("tf2_ros")
tf2.Buffer = lambda: None
tf2.TransformListener = lambda b: None
sys.modules["tf2_ros"] = tf2
tft = types.ModuleType("tf.transformations")
for n in ("euler_from_quaternion", "inverse_matrix", "quaternion_from_matrix", "quaternion_matrix"):
    setattr(tft, n, lambda *a, **k: None)
tfm = types.ModuleType("tf"); tfm.transformations = tft
sys.modules["tf"], sys.modules["tf.transformations"] = tfm, tft
gm = types.ModuleType("geometry_msgs.msg")
gm.Twist = lambda linear=None, angular=None: types.SimpleNamespace(linear=linear, angular=angular)
gm.Vector3 = lambda x=0, y=0, z=0: types.SimpleNamespace(x=x, y=y, z=z)
gmp = types.ModuleType("geometry_msgs"); gmp.msg = gm
sys.modules["geometry_msgs"], sys.modules["geometry_msgs.msg"] = gmp, gm
sm = types.ModuleType("std_msgs.msg")
sm.Float64 = lambda v=0.0: types.SimpleNamespace(data=v)
sm.String = lambda data="": types.SimpleNamespace(data=data)
smp = types.ModuleType("std_msgs"); smp.msg = sm
sys.modules["std_msgs"], sys.modules["std_msgs.msg"] = smp, sm
ss = types.ModuleType("std_srvs.srv")
ss.Trigger = object
ss.TriggerResponse = lambda success=False, message="": types.SimpleNamespace(success=success, message=message)
ssp = types.ModuleType("std_srvs"); ssp.srv = ss
sys.modules["std_srvs"], sys.modules["std_srvs.srv"] = ssp, ss

import arm_controller as ac  # noqa: E402
from arm_kinematics import Arm  # noqa: E402


# ---------------- fake backend: forward kinematics decide where the TCP really is ----------------
class FakeBackend:
    streams = True

    def __init__(self, cfg):
        self.cfg, self.arm = cfg, Arm(cfg)
        self.q = [0.0] * 6
        self.fq = 0.0
        self.held = False
        self.misses = 0                     # next N attach_nearest() calls find nothing (failed catch)

    def command_arm(self, q6):
        self.q = list(q6)
        if self.held:                       # cube rides on the gripper
            x, y, z = self.tcp_map()
            World.cube.update(x=x, y=y, z=z)
            if abs(y) < 0.06:               # cube is over the wall (half thickness 15 mm + cube half 20 mm + margin)
                World.min_cross_z = min(World.min_cross_z, z - 0.02)   # cube bottom

    def command_gripper(self, fq):
        self.fq = fq

    def tcp_map(self):
        ax, ay, az, _ = self.arm.fk(self.q[:4])
        bx, by, bz = ax + self.arm.mx, ay, az + self.arm.mz + self.arm.ground     # bz above floor
        x, y, yaw = World.robot
        return (x + math.cos(yaw) * bx - math.sin(yaw) * by,
                y + math.sin(yaw) * bx + math.cos(yaw) * by, bz)

    def still_held(self):
        return self.held

    def attach_nearest(self):
        if self.misses > 0:
            self.misses -= 1
            return None
        t = self.tcp_map()
        c = World.cube
        d = math.dist(t, (c["x"], c["y"], c["z"]))
        World.attach_dist = d
        if d < self.cfg["sim"]["attach_dist"]:
            self.held = True
            return c["id"]
        return None

    def detach(self):
        if self.held:
            self.held = False
            World.cube["z"] = 0.02          # drops to the floor where it was released

    def model_xy(self, name):
        return World.cube["x"], World.cube["y"]


ac.SimBackend = FakeBackend


def build():
    cfg_dir = os.path.join(HERE, "..", "config")
    params = {"~arm_config": os.path.join(cfg_dir, "arm.yaml"), "~config": os.path.join(cfg_dir, "arena.yaml"),
              "~backend": "sim"}
    rospy.get_param = lambda name, default=None: params.get(name, default)
    c = ac.ArmController()
    c.robot_pose = lambda: tuple(World.robot)
    c.cubes = [dict(id=World.cube["id"], color="red", x=World.cube["x"], y=World.cube["y"])]
    c.target_xy = lambda: (World.cube["x"], World.cube["y"]) if not World.cube["held"] and not c.backend.held else None
    c.target_id = World.cube["id"]
    return c


def run(offset, label):
    World.robot = [0.0, -0.40, 0.0]
    World.cube.update(x=0.25 + offset[0], y=-0.40 + offset[1], z=0.02)
    World.min_cross_z = 9.0
    c = build()
    r = c.srv_pick(None)
    assert r.success, (label, "pick", r.message)
    assert c.holding and c.backend.held
    # the fingertip really was at the cube when it closed
    assert World.attach_dist < 0.012, (label, "TCP missed the cube by", World.attach_dist)
    r = c.srv_transfer(None)
    assert r.success, (label, "transfer", r.message)
    past = World.cube["y"]                                  # wall at y = 0, own side is y < 0
    assert past > 0.04, (label, "cube not clear of the wall", past)
    assert World.min_cross_z > 0.115, (label, "cube bottom came within 15 mm of the wall top", World.min_cross_z)
    assert World.wall_hits == 0, (label, "chassis nose crossed the wall line")
    print("  %-34s ok: attach err %.1f mm, cube ended %.3f m past the wall, robot at %s, min cube-bottom height near wall %.3f m"
          % (label, World.attach_dist * 1e3, past, tuple(round(v, 3) for v in World.robot), World.min_cross_z))


def run_regrip():
    """A failed catch is retried inside the pick; a cube dropped while carrying is noticed."""
    World.robot = [0.0, -0.40, 0.0]
    World.cube.update(x=0.25, y=-0.40, z=0.02)
    c = build()
    c.backend.misses = 2                              # two failed catches, the third works
    r = c.srv_pick(None)
    assert r.success and c.holding, ("regrip", r.message)
    c.backend.held = False                            # slips out of the gripper while driving
    assert not c.srv_is_holding(None).success and not c.holding
    assert not c.srv_transfer(None).success           # nothing to transfer, fails cleanly
    World.cube.update(x=0.25, y=-0.40, z=0.02)
    c = build()
    c.backend.misses = 3                              # more misses than regrip_attempts (2)
    assert not c.srv_pick(None).success and not c.holding
    print("  %-34s ok" % "regrip after miss / drop detection")


if __name__ == "__main__":
    print("arm_controller logic test (fake ROS):")
    for off, label in (((0, 0), "cube exactly at standoff"),
                       ((0.04, 0.0), "cube 4 cm too far"),
                       ((-0.03, 0.0), "cube 3 cm too close"),
                       ((0.0, 0.05), "cube 5 cm to the left"),
                       ((0.03, -0.05), "far and to the right")):
        World.wall_hits = 0
        run(off, label)
    run_regrip()
    print("ALL OK")
