#!/usr/bin/env python3
"""Forward / inverse kinematics of the LIMO Cobot arm. Pure Python, no ROS (self-test: run it).

Conventions (match urdf/limo_cobot.xacro):
  * arm frame: origin on the deck at the arm mount, x forward, z up.
  * joint1 yaws about z. joints 2, 3, 4 pitch about y; joint angles are measured so that all
    zeros = the arm pointing straight up. A pitch angle a means "link direction tilted forward by
    a from vertical":  direction = (sin a, cos a) in the (r, z) plane.
  * joints 5 and 6 are kept at 0 (they would only yaw / roll the tool); the tool is a straight
    extension of link 4 of length L3 = L4 + L6, ending at the TCP (finger-pad centre).
"""
import math


class Arm:
    def __init__(self, cfg):
        a = cfg["arm"]
        self.d1, self.L1, self.L2 = a["d1"], a["L1"], a["L2"]
        self.L3 = a["L4"] + a["L6"]
        self.lim = a["limits"]
        self.mx, self.mz = a["mount_x"], a["mount_z"]       # arm mount in base_link
        self.ground = cfg["chassis"]["wheel_radius"]         # base_link height above the floor
        self.poses = cfg["poses"]
        self.pitches = [math.radians(p) for p in cfg["poses"]["tool_pitch_candidates_deg"]]

    # -- forward kinematics --------------------------------------------------------------
    def fk(self, q):
        """q = (q1, q2, q3, q4) -> TCP (x, y, z) in the arm frame and tool pitch a3."""
        a1 = q[1]
        a2 = q[1] + q[2]
        a3 = q[1] + q[2] + q[3]
        r = self.L1 * math.sin(a1) + self.L2 * math.sin(a2) + self.L3 * math.sin(a3)
        z = self.d1 + self.L1 * math.cos(a1) + self.L2 * math.cos(a2) + self.L3 * math.cos(a3)
        return r * math.cos(q[0]), r * math.sin(q[0]), z, a3

    # -- inverse kinematics --------------------------------------------------------------
    def _in_limits(self, q):
        names = ("joint1", "joint2", "joint3", "joint4")
        return all(self.lim[n][0] <= v <= self.lim[n][1] for n, v in zip(names, q))

    def ik_planar(self, r, z, a3):
        """Solve joints 2..4 for a TCP at (r, z) (z measured from the arm base plane) with tool
        pitch a3. Returns the elbow-up solution within limits, or None."""
        wr = r - self.L3 * math.sin(a3)
        wz = z - self.L3 * math.cos(a3) - self.d1
        d2 = wr * wr + wz * wz
        c = (d2 - self.L1 ** 2 - self.L2 ** 2) / (2 * self.L1 * self.L2)
        if abs(c) > 1.0:
            return None
        best = None
        for sgn in (+1.0, -1.0):
            q3 = sgn * math.acos(c)
            delta = math.atan2(self.L2 * math.sin(q3), self.L1 + self.L2 * math.cos(q3))
            a1 = math.atan2(wr, wz) - delta
            q = (0.0, a1, q3, a3 - (a1 + q3))
            elbow_z = self.d1 + self.L1 * math.cos(a1)
            if self._in_limits(q) and (best is None or elbow_z > best[0]):
                best = (elbow_z, q)
        return None if best is None else best[1]

    def ik(self, x, y, z, a3=None):
        """TCP target (x, y, z) in the arm frame -> (q1..q4, a3) or None.
        If a3 is None the steepest feasible tool pitch from the candidate list is used."""
        r = math.hypot(x, y)
        q1 = math.atan2(y, x) if r > 1e-6 else 0.0
        if not self._in_limits((q1, 0, 0, 0)) and not (self.lim["joint1"][0] <= q1 <= self.lim["joint1"][1]):
            return None
        for pitch in ([a3] if a3 is not None else self.pitches):
            sol = self.ik_planar(r, z, pitch)
            if sol is not None:
                return (q1, sol[1], sol[2], sol[3]), pitch
        return None

    # -- task level helpers. Points P = (bx, by, zg): x, y in base_link, zg = height above the FLOOR
    def to_arm(self, p):
        return p[0] - self.mx, p[1], p[2] - self.ground - self.mz

    def ik_point(self, p, pitch=None):
        x, y, z = self.to_arm(p)
        return self.ik(x, y, z, pitch)

    def line(self, p0, p1, pitch, step=0.01):
        """Joint solutions (q1..q4) along the straight tip line p0 -> p1 at a fixed tool pitch, or
        None if any point is unreachable."""
        d = math.dist(p0, p1)
        n = max(1, int(math.ceil(d / step)))
        out = []
        for i in range(n + 1):
            t = i / n
            p = tuple(a + t * (b - a) for a, b in zip(p0, p1))
            sol = self.ik_point(p, pitch)
            if sol is None:
                return None
            out.append(sol[0])
        return out

    def stow_point(self):
        return (self.mx + self.poses["stow_r"], 0.0, self.poses["stow_z_above_ground"])

    def pick_plan(self, cube_b, cube_size):
        """cube_b = (bx, by) of the cube centre in base_link. Returns a dict with the tool pitch and
        the waypoints stow -> hover -> pregrasp -> grasp, or None if this cube is out of reach."""
        p = self.poses
        zg = cube_size / 2.0
        hover = (cube_b[0], cube_b[1], p["carry_z_above_ground"] - 0.02)
        pre = (cube_b[0], cube_b[1], zg + p["pregrasp_above"])
        grasp = (cube_b[0], cube_b[1], zg)
        for pitch in self.pitches:
            down = self.line(pre, grasp, pitch)
            up = self.line(hover, pre, pitch)
            stow = self.ik_point(self.stow_point(), math.pi)
            if down and up and stow:
                return {"pitch": pitch, "hover": hover, "pre": pre, "grasp": grasp,
                        "q_hover": up[0], "down": down, "up": up}
        return None

    def transfer_plan(self, wall_dist):
        """Lift on the near side, then cross above the wall and lower to release.
        wall_dist = base_link -> wall centre line. Tool pitch is constant along the motion."""
        p = self.poses
        beyond = wall_dist + p["drop_beyond_wall"]
        a = self.stow_point()
        lift = (a[0], a[1], p["wall_clear_z"])
        over = (beyond, 0.0, p["wall_clear_z"])
        drop = (beyond, 0.0, p["drop_z"])
        for pitch in self.pitches:
            raise_path = self.line(a, lift, pitch)
            cross_path = self.line(lift, over, pitch)
            lower = self.line(over, drop, pitch)
            if raise_path and cross_path and lower:
                cross = raise_path + cross_path[1:]
                return {"pitch": pitch, "stow": a, "lift": lift, "over": over, "drop": drop,
                        "cross": cross, "lower": lower}
        return None

    def reach_range(self, z, step=0.005):
        """(r_min, r_max) of tip distances reachable at height z (arm frame) with any candidate
        pitch. Diagnostic and used to choose the docking distances."""
        ok = [i * step for i in range(0, 200) if self.ik(i * step, 0.0, z) is not None]
        return (min(ok), max(ok)) if ok else None


def _self_test():
    import os
    import yaml
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = yaml.safe_load(open(os.path.join(here, "..", "config", "arm.yaml")))
    arm = Arm(cfg)
    g = cfg["chassis"]["wheel_radius"]
    base_above_ground = g + cfg["arm"]["mount_z"]          # arm frame origin above the floor
    # 1) IK -> FK round trip over a grid
    n = 0
    for r in (0.05, 0.10, 0.15, 0.20, 0.25):
        for zg in (0.02, 0.06, 0.10, 0.15, 0.20):
            for yy in (-0.05, 0.0, 0.05):
                z = zg - base_above_ground
                sol = arm.ik(r, yy, z)
                if sol is None:
                    continue
                (q1, q2, q3, q4), a3 = sol
                x2, y2, z2, a3b = arm.fk((q1, q2, q3, q4))
                assert abs(x2 - r) < 1e-6 and abs(y2 - yy) < 1e-6 and abs(z2 - z) < 1e-6, (r, yy, z, x2, y2, z2)
                n += 1
    assert n > 20, n
    # 2) the geometry the task needs
    p, dk = cfg["poses"], cfg["dock"]
    cube_z = p["ground_clear"] - base_above_ground
    rr = dk["cube_r_des"]
    for dz in (0.0, p["pregrasp_above"]):
        assert arm.ik(rr, 0.0, cube_z + dz) is not None, ("cube pick unreachable", rr, dz)
    for off in (-dk["cube_r_tol"], dk["cube_r_tol"]):
        assert arm.ik(rr + off, 0.0, cube_z) is not None, ("cube pick tolerance", off)
    s = dk["wall_dist"] - cfg["arm"]["mount_x"]
    for zg in (p["wall_clear_z"], p["drop_z"]):
        assert arm.ik(s + p["drop_beyond_wall"], 0.0, zg - base_above_ground) is not None, ("drop unreachable", zg)
    assert arm.ik(p["stow_r"], 0.0, p["stow_z_above_ground"] - base_above_ground) is not None, "stow"
    # 3) pick plans over the whole window the docking step allows, lateral offsets included
    cs = 0.04
    npl = 0
    for rr_ in (dk["cube_r_des"] - dk["cube_r_tol"], dk["cube_r_des"], dk["cube_r_des"] + dk["cube_r_tol"]):
        for lat in (-0.08, -0.04, 0.0, 0.04, 0.08):
            bx, by = cfg["arm"]["mount_x"] + math.sqrt(rr_ ** 2 - lat ** 2), lat
            pl = arm.pick_plan((bx, by), cs)
            assert pl is not None, ("no pick plan", rr_, lat)
            npl += 1
    # 4) transfer plan at the nominal wall distance and +-wall_dist_tol, never below the wall height
    arena = yaml.safe_load(open(os.path.join(here, "..", "config", "arena.yaml")))
    wall_h = arena["arena"]["wall_height"]
    for dd in (dk["wall_dist"] - dk["wall_dist_tol"], dk["wall_dist"], dk["wall_dist"] + dk["wall_dist_tol"]):
        tp = arm.transfer_plan(dd)
        assert tp is not None, ("no transfer plan", dd)
        wall_near_face = dd - arena["arena"]["wall_thickness"] / 2
        crossing_bottoms = []
        for q in tp["cross"]:
            x, _, z, _ = arm.fk(q)
            if arm.mx + x >= wall_near_face:
                crossing_bottoms.append(z + base_above_ground - cs / 2)
        assert crossing_bottoms, "transfer path never reaches the wall"
        assert min(crossing_bottoms) > wall_h + 0.02, (
            "gripper/cube would touch the wall", min(crossing_bottoms)
        )
    print("arm_kinematics ok: %d round trips; floor reach r in %s m, over-wall reach at %.2f m: %s"
          % (n, arm.reach_range(cube_z), p["wall_clear_z"], arm.reach_range(p["wall_clear_z"] - base_above_ground)))


if __name__ == "__main__":
    _self_test()
