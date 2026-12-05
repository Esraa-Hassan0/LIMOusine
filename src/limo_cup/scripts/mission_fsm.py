#!/usr/bin/env python3
"""Mission state machine: ties perception, selection, navigation and the arm together.

EXPLORE -> SELECT -> GOTO_CUBE -> PICK -> GOTO_WALL -> TRANSFER -> SELECT ...
Any failure -> RECOVER (blacklist/penalize cube, stow arm) -> SELECT.
Re-plans automatically: SELECT is re-run after every cycle, and GOTO_* abort
if the target cube disappears from the detector output.
"""
import json
import math
import os
import sys

import actionlib
import rospy
import tf2_ros
import yaml
from geometry_msgs.msg import PoseStamped, Quaternion, Twist, Vector3
from nav_msgs.srv import GetPlan
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from std_msgs.msg import String
from std_srvs.srv import Empty, Trigger
from tf.transformations import euler_from_quaternion, quaternion_from_euler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_cfg  # noqa: E402
from cube_selector import DIST_WEIGHT, select_cube, wall_transfer_pose  # noqa: E402
from frontier import pick_frontier, snap_to_clear_cell  # noqa: E402
from map_obstacles import obstacle_circles  # noqa: E402
from nav_utils import (stall_action, nearest_in_robot_frame, clear_circle,  # noqa: E402
                       nearest_blocked, wrap_angle, patrol_waypoints)
from costmap_probe import render, describe, parse_footprint, DEFAULT_FOOTPRINT  # noqa: E402
try:  # simulator ground truth, only available when running under Gazebo
    from gazebo_msgs.srv import GetModelState
except ImportError:  # pragma: no cover
    GetModelState = None
import numpy as np  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402


class Mission:
    def __init__(self):
        cfg_path = rospy.get_param("~config")
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)
        self.own_side = robot_cfg.own_side(self.cfg)
        self.map_frame, self.base_frame = robot_cfg.map_frame(), robot_cfg.frame("base_link")
        self.model = robot_cfg.model_name()
        self.wall_y = self.cfg["arena"]["wall_y"]
        # Obstacle circles for the risk term (from config until the map-based
        # obstacle extraction is implemented).
        self.obstacles = [(o["x"], o["y"], o["size"][0] if o["shape"] == "cylinder"
                           else max(o["size"]) / 2) for o in self.cfg["obstacles"]]
        self.map_obs_stamp = None      # map stamp the cached obstacle list was built from
        self.map_obs = None
        self.target_pub = rospy.Publisher("limo_cup/target_cube", String, queue_size=1, latch=True)
        self.cubes = []
        self.failures = {}
        self.score_log = []
        self.tf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf)
        rospy.Subscriber("limo_cup/cubes", String, self._cubes_cb, queue_size=1)
        self.map = None
        self.frontier_blacklist = []   # world (x, y) of frontier goals that failed
        rospy.Subscriber("map", OccupancyGrid, self._map_cb, queue_size=1)
        self.lcost = None   # local costmap, for the stall report
        rospy.Subscriber("move_base/local_costmap/costmap", OccupancyGrid,
                         lambda m: setattr(self, "lcost", m), queue_size=1)
        self.gcost = None   # global costmap, used to keep goals out of obstacle margins
        rospy.Subscriber("move_base/global_costmap/costmap", OccupancyGrid,
                         lambda m: setattr(self, "gcost", m), queue_size=1)
        self.mb = actionlib.SimpleActionClient("move_base", MoveBaseAction)
        self.plan_srv = rospy.ServiceProxy("move_base/make_plan", GetPlan)
        self.clear_srv = rospy.ServiceProxy("move_base/clear_costmaps", Empty)
        # What the planner commanded during the current goal (for failure diagnostics).
        self.cmd_stats = {"n": 0, "max_lin": 0.0, "max_ang": 0.0, "min_lin": 0.0}
        self.last_cmd = (0.0, 0.0)
        rospy.Subscriber("cmd_vel", Twist, self._cmd_cb, queue_size=10)
        # Used ONLY by face(), while no move_base goal is active.
        self.cmd_pub = rospy.Publisher("cmd_vel", Twist, queue_size=1)
        self.explore_reached = 0    # exploration goals actually reached
        self.explore_retries = 0
        self.explored_at = None     # sim time when exploration last ran out of frontiers
        a = self.cfg["arena"]
        self.patrol_pts = patrol_waypoints(a["half_width_x"], a["depth_per_side"],
                                           self.own_side, self.wall_y)
        self.patrol_idx = 0
        self.pick_srv = rospy.ServiceProxy("limo_cup/arm/pick", Trigger)
        self.transfer_srv = rospy.ServiceProxy("limo_cup/arm/transfer", Trigger)
        self.stow_srv = rospy.ServiceProxy("limo_cup/arm/stow", Trigger)
        self.holding_srv = rospy.ServiceProxy("limo_cup/arm/is_holding", Trigger)
        self._held_check_t = 0.0

    # -- helpers ---------------------------------------------------------
    def _cubes_cb(self, msg):
        cubes = json.loads(msg.data)
        self.cubes = [c for c in cubes
                      if (c["y"] - self.wall_y) * self.own_side > 0]

    def _map_cb(self, msg):
        self.map = msg

    def _cmd_cb(self, msg):
        self.last_cmd = (msg.linear.x, msg.angular.z)
        s = self.cmd_stats
        s["n"] += 1
        s["max_lin"] = max(s["max_lin"], msg.linear.x)
        s["min_lin"] = min(s["min_lin"], msg.linear.x)
        s["max_ang"] = max(s["max_ang"], abs(msg.angular.z))

    def current_obstacles(self):
        """Obstacle circles for the cube-risk term, from the LIVE SLAM map (rebuilt whenever
        gmapping publishes a new map). Falls back to config/arena.yaml until a map exists."""
        m = self.map
        if m is None:
            return self.obstacles
        if m.header.stamp != self.map_obs_stamp:
            a = self.cfg["arena"]
            grid = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
            old = None if self.map_obs is None else len(self.map_obs)
            self.map_obs = obstacle_circles(
                grid, m.info.resolution, (m.info.origin.position.x, m.info.origin.position.y),
                (-a["half_width_x"], a["half_width_x"],
                 a["wall_y"] - a["depth_per_side"], a["wall_y"] + a["depth_per_side"]))
            self.map_obs_stamp = m.header.stamp
            if old != len(self.map_obs):
                rospy.loginfo("obstacles from SLAM map: %d occupied cells away from the boundary",
                              len(self.map_obs))
        return self.map_obs

    def robot_yaw(self):
        t = self.tf.lookup_transform(self.map_frame, self.base_frame, rospy.Time(0), rospy.Duration(1.0))
        q = t.transform.rotation
        return euler_from_quaternion([q.x, q.y, q.z, q.w])[2]

    def explore_once(self):
        """Drive to the best frontier on our side. Returns False when nothing is left."""
        if self.map is None:
            rospy.sleep(1.0)
            return True   # no map yet; try again
        m = self.map
        grid = np.array(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
        rx, ry = self.robot_xy()
        goal, no_frontier_left = None, False
        for _ in range(8):   # skip frontiers the global planner cannot reach
            cand = pick_frontier(grid, m.info.resolution,
                                 (m.info.origin.position.x, m.info.origin.position.y),
                                 (rx, ry), self.own_side, self.wall_y,
                                 blacklist=self.frontier_blacklist)
            if cand is None:
                no_frontier_left = True
                break
            spot = self.clear_spot(cand)
            if spot is None:
                rospy.logwarn("frontier (%.2f, %.2f): no obstacle-free spot nearby - skipping", *cand)
                self.frontier_blacklist.append(cand)
                continue
            if self.reachable(rx, ry, spot[0], spot[1]):
                goal, frontier = spot, cand
                break
            rospy.logwarn("frontier (%.2f, %.2f) unreachable - skipping", *cand)
            self.frontier_blacklist.append(cand)
        if goal is None:
            # False => exploration finished. True => we only skipped a batch of
            # unreachable candidates; the next call tries the remaining ones.
            return not no_frontier_left
        rospy.loginfo("exploring toward frontier (%.2f, %.2f) via clear spot (%.2f, %.2f)",
                      frontier[0], frontier[1], goal[0], goal[1])
        yaw = math.atan2(goal[1] - ry, goal[0] - rx)
        # Abort early if a cube shows up so SELECT can take over.
        self.interrupted = False
        ok = self.goto(goal[0], goal[1], yaw, timeout=40.0, stop_when=lambda: bool(self.cubes),
                       reach_dist=0.3)
        if ok or self.interrupted:     # stopped on purpose because a cube appeared: that is progress
            self.explore_reached += 1
        if ok or not self.cubes:
            # Visited or failed: never pick this frontier again, otherwise one that
            # survives being reached (e.g. a lidar blind spot) is re-selected forever.
            # (Blacklist the FRONTIER, not the snapped goal: pick_frontier compares
            # against frontier coordinates.)
            self.frontier_blacklist.append(frontier)
        return True

    def patrol_once(self):
        """Drive to the next reachable patrol waypoint on our side to search for new cubes."""
        rx, ry = self.robot_xy()
        n = len(self.patrol_pts)
        for _ in range(n):
            pt = self.patrol_pts[self.patrol_idx]
            self.patrol_idx = (self.patrol_idx + 1) % n
            spot = self.clear_spot(pt)
            if spot is None:
                continue
            if math.hypot(spot[0] - rx, spot[1] - ry) < 0.4:
                continue
            if not self.reachable(rx, ry, spot[0], spot[1]):
                continue
            rospy.loginfo("patrolling to (%.2f, %.2f) for new cubes", spot[0], spot[1])
            yaw = math.atan2(spot[1] - ry, spot[0] - rx)
            self.interrupted = False
            self.goto(spot[0], spot[1], yaw, timeout=40.0,
                      stop_when=lambda: bool(self.cubes), reach_dist=0.35)
            return True
        rospy.sleep(1.0)
        return False

    def clear_spot(self, frontier):
        """Nearest spot to `frontier` that is clear of obstacle margins, or None.

        Falls back to the frontier itself if the global costmap is not available yet."""
        gc = self.gcost
        if gc is None:
            return frontier
        cost = np.array(gc.data, dtype=np.int16).reshape(gc.info.height, gc.info.width)
        return snap_to_clear_cell(cost, gc.info.resolution,
                                  (gc.info.origin.position.x, gc.info.origin.position.y),
                                  frontier[0], frontier[1], max_cost=self.cfg.get("goal_max_cost", 35))

    def reachable(self, rx, ry, gx, gy):
        """Ask move_base's global planner whether a path to (gx, gy) exists."""
        def pose(x, y):
            p = PoseStamped()
            p.header.frame_id = self.map_frame
            p.pose.position.x, p.pose.position.y = x, y
            p.pose.orientation.w = 1.0
            return p
        try:
            resp = self.plan_srv(pose(rx, ry), pose(gx, gy), 0.0)
            return len(resp.plan.poses) > 0
        except rospy.ServiceException:
            return True   # planner service unavailable: don't block on the check

    def robot_xy(self):
        t = self.tf.lookup_transform(self.map_frame, self.base_frame, rospy.Time(0), rospy.Duration(1.0))
        return (t.transform.translation.x, t.transform.translation.y)

    def lost_cube(self):
        """True once the arm says the cube fell out of the gripper (asked at most once a second)."""
        now = rospy.Time.now().to_sec()
        if now - self._held_check_t < 1.0:
            return False
        self._held_check_t = now
        try:
            return not self.holding_srv().success
        except rospy.ServiceException:
            return False

    def cube_visible(self, cube_id):
        return any(c["id"] == cube_id for c in self.cubes)

    def goto(self, x, y, yaw, watch_cube=None, timeout=60.0, stop_when=None, reach_dist=None,
             face_first=True):
        """Send a move_base goal. Returns True on success. Aborts if the watched cube vanishes."""
        if face_first:
            self.face(x, y)
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = self.map_frame
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x, goal.target_pose.pose.position.y = x, y
        goal.target_pose.pose.orientation = Quaternion(*quaternion_from_euler(0, 0, yaw))
        self.mb.send_goal(goal)
        t0, rate = rospy.Time.now(), rospy.Rate(5)
        start_xy = self._safe_xy()
        try:
            self.start_yaw = self.robot_yaw()
        except Exception:
            self.start_yaw = None
        self.cmd_stats = {"n": 0, "max_lin": 0.0, "max_ang": 0.0, "min_lin": 0.0}
        reason = "shutdown"
        last_pose, last_check_t = self._pose3(), rospy.Time.now()
        cleared = recovered = False
        while not rospy.is_shutdown():
            # NB: Duration(0) would mean "wait forever" here, so poll with a short timeout.
            if self.mb.wait_for_result(rospy.Duration(0.2)):
                ok = self.mb.get_state() == actionlib.GoalStatus.SUCCEEDED
                if not ok:
                    self._log_goto_failure(x, y, start_xy, "move_base ended the goal")
                return ok
            if reach_dist is not None:
                # "Close enough" counts as arrived: DWA often dithers near a goal
                # with tight tolerances, and exploration points need no precision.
                cur = self._safe_xy()
                if cur and math.hypot(x - cur[0], y - cur[1]) < reach_dist:
                    self.mb.cancel_goal()
                    return True
            if (rospy.Time.now() - t0).to_sec() > timeout:
                reason = "timeout after %.0f s" % timeout
                break
            # Stall watchdog: every 8 s, did the robot move or turn?
            now = rospy.Time.now()
            if (now - last_check_t).to_sec() >= 8.0:
                cur = self._pose3()
                if cur and last_pose:
                    verdict = stall_action(last_pose, cur, cleared)
                    if verdict == "clear":
                        rospy.logwarn("no progress for 8 s (robot at (%.2f, %.2f)) - clearing "
                                      "costmaps; cmd_vel so far: linear.x in [%.2f, %.2f], max "
                                      "|angular.z| %.2f", cur[0], cur[1], self.cmd_stats["min_lin"],
                                      self.cmd_stats["max_lin"], self.cmd_stats["max_ang"])
                        self.stall_report()
                        try:
                            self.clear_srv()
                        except rospy.ServiceException:
                            pass
                        cleared = True
                    elif verdict == "abort":
                        reason = "stalled: no progress even after clearing the costmaps"
                        break
                    elif cleared and not recovered:
                        rospy.loginfo("progress resumed after clearing the costmaps "
                                      "(suggests stale obstacle cells were blocking DWA)")
                        recovered = True
                last_pose, last_check_t = cur or last_pose, now
            if stop_when and stop_when():
                self.mb.cancel_goal()
                self.interrupted = True
                return False   # deliberate stop (a cube appeared), not a failure
            if watch_cube and not self.cube_visible(watch_cube):
                rospy.logwarn("target cube vanished -> re-plan")
                self.mb.cancel_goal()
                return False
            rate.sleep()
        self._log_goto_failure(x, y, start_xy, reason)
        self.mb.cancel_goal()
        return False

    def stall_report(self):
        """Log everything needed to diagnose a stall, so nobody has to run probes by hand:
        the local costmap around the robot and, in Gazebo, the robot's TRUE speed and
        where the cubes and obstacles really are relative to it."""
        lines = []
        try:
            m = self.lcost
            t = self.tf.lookup_transform(m.header.frame_id, self.base_frame, rospy.Time(0),
                                         rospy.Duration(1.0))
            q = t.transform.rotation
            pose = (t.transform.translation.x, t.transform.translation.y,
                    euler_from_quaternion([q.x, q.y, q.z, q.w])[2])
            fp = parse_footprint(rospy.get_param("move_base/local_costmap/footprint",
                                                 DEFAULT_FOOTPRINT))
            pic, st = render(m.data, m.info.width, m.info.height, m.info.resolution,
                             (m.info.origin.position.x, m.info.origin.position.y), pose, fp)
            lines.append("local costmap, robot frame (front = top, 5 cm per char; "
                         "@ = lethal inside footprint, # = lethal/inscribed):")
            lines += ["|" + ln + "|" for ln in pic]
            lines.append(describe(st))
        except Exception as e:
            lines.append("costmap picture unavailable: %s" % e)
        try:
            if GetModelState is None:
                raise RuntimeError("gazebo_msgs not available")
            get = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
            r = get(self.model, "world")
            if not r.success:
                raise RuntimeError("no model named '%s'" % self.model)
            p, tw, o = r.pose.position, r.twist, r.pose.orientation
            yaw = euler_from_quaternion([o.x, o.y, o.z, o.w])[2]
            true_pose = (p.x, p.y, yaw)
            lines.append("planner's latest cmd_vel: linear.x %.3f m/s, angular.z %.3f rad/s"
                         % self.last_cmd)
            lines.append("gazebo truth: robot at (%.2f, %.2f) yaw %.0f deg, ACTUAL speed %.3f m/s, "
                         "yaw rate %.2f rad/s, z=%.3f" % (p.x, p.y, math.degrees(yaw),
                                                         math.hypot(tw.linear.x, tw.linear.y),
                                                         tw.angular.z, p.z))
            cubes = []
            for c in self.cfg.get("cubes", []):
                rc = get(c["name"], "world")
                if rc.success:
                    cubes.append((c["name"], (rc.pose.position.x, rc.pose.position.y)))
            for d, name, a, l in nearest_in_robot_frame(true_pose, cubes, k=3):
                lines.append("  cube %-8s %.2f m away: %.2f m ahead, %.2f m to the left"
                             % (name, d, a, l))
            obs = [(o2["name"], (o2["x"], o2["y"])) for o2 in self.cfg.get("obstacles", [])]
            for d, name, a, l in nearest_in_robot_frame(true_pose, obs, k=2):
                lines.append("  obstacle %-8s centre %.2f m away: %.2f m ahead, %.2f m to the left"
                             % (name, d, a, l))
        except Exception as e:
            lines.append("gazebo ground truth unavailable: %s" % e)
        rospy.logwarn("STALL REPORT\n" + "\n".join(lines))

    def _pose_in(self, frame):
        t = self.tf.lookup_transform(frame, self.base_frame, rospy.Time(0), rospy.Duration(1.0))
        q = t.transform.rotation
        return (t.transform.translation.x, t.transform.translation.y,
                euler_from_quaternion([q.x, q.y, q.z, q.w])[2])

    def rotation_clear(self, radius=0.21):
        """(ok, nearest) - ok is True if nothing lethal/inscribed is within `radius` of the robot
        centre, so it can spin in place; `nearest` is the distance to the closest blocked cell
        (None if none within 0.8 m, or if the costmap/pose is unavailable). The corners sweep a
        circle of about 0.19 m (half of the 0.32 x 0.22 m footprint's diagonal); 0.21 adds one
        costmap cell of margin."""
        m = self.lcost
        if m is None:
            return False, None
        try:
            px, py, _ = self._pose_in(m.header.frame_id)
        except Exception:
            return False, None
        cost = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        origin = (m.info.origin.position.x, m.info.origin.position.y)
        nearest = nearest_blocked(cost, m.info.resolution, origin, px, py)
        ok = clear_circle(cost, m.info.resolution, origin, px, py, radius)
        return ok, nearest

    def face(self, gx, gy, trigger=1.05, tol=0.35, max_s=12.0):
        """Turn in place toward (gx, gy) before handing the goal to DWA.

        With reversing disabled, a goal almost straight BEHIND the robot makes DWA dither
        (equal cost to turn either way; seen: angular.z flipping +0.02/-0.02, robot never
        turning). So when the goal is more than `trigger` rad (60 deg) off our heading and
        the costmap shows room to spin, commit to one direction and rotate until within `tol`.
        Only runs while no move_base goal is active."""
        pose = self._pose3()
        if pose is None:
            return
        err = wrap_angle(math.atan2(gy - pose[1], gx - pose[0]) - pose[2])
        if abs(err) < trigger:
            return
        ok, nearest = self.rotation_clear()
        if not ok:
            rospy.logwarn("goal is %.0f deg off our heading but there is no room to spin in "
                          "place (nearest blocked cell %s, needs > 0.21 m) - leaving it to DWA",
                          math.degrees(err),
                          "unknown" if nearest is None else "%.3f m" % nearest)
            return
        rospy.loginfo("turning in place toward the goal first (%.0f deg off)", math.degrees(err))
        direction = 1.0 if err > 0 else -1.0     # decide once: no left/right dithering
        t0, rate = rospy.Time.now(), rospy.Rate(20)
        while not rospy.is_shutdown() and (rospy.Time.now() - t0).to_sec() < max_s:
            pose = self._pose3()
            if pose is None:
                break
            err = wrap_angle(math.atan2(gy - pose[1], gx - pose[0]) - pose[2])
            if abs(err) < tol:
                break
            w = direction * min(1.5, max(0.5, 1.8 * abs(err)))
            self.cmd_pub.publish(Twist(angular=Vector3(0.0, 0.0, w)))
            rate.sleep()
        self.cmd_pub.publish(Twist())            # stop before move_base takes over

    def back_away_from_wall(self, timeout=10.0):
        """Reverse out of the wall inflation band before navigation resumes."""
        clear_dist = self.cfg["wall_standoff"] + 0.10
        yaw_goal = math.pi / 2 if self.own_side < 0 else -math.pi / 2
        rate, t0 = rospy.Rate(20), rospy.Time.now()
        while not rospy.is_shutdown() and (rospy.Time.now() - t0).to_sec() < timeout:
            pose = self._pose3()
            if pose is not None:
                dist = (self.wall_y - pose[1]) * (-self.own_side)
                if dist >= clear_dist:
                    self.cmd_pub.publish(Twist())
                    rospy.loginfo("backed away from wall to %.2f m", dist)
                    return True
                yaw_err = wrap_angle(yaw_goal - pose[2])
                # Keep backing away while correcting heading; spinning here could sweep the
                # chassis into the wall, which is why the earlier in-place turn was blocked.
                cmd = Twist(linear=Vector3(-0.10, 0.0, 0.0),
                            angular=Vector3(0.0, 0.0,
                                            max(-0.25, min(0.25, 1.5 * yaw_err))))
                self.cmd_pub.publish(cmd)
            rate.sleep()
        self.cmd_pub.publish(Twist())
        rospy.logwarn("could not back away from wall to %.2f m after transfer", clear_dist)
        return False

    def _pose3(self):
        """(x, y, yaw) in the map frame, or None if tf is unavailable."""
        try:
            x, y = self.robot_xy()
            return (x, y, self.robot_yaw())
        except Exception:
            return None

    def _safe_xy(self):
        try:
            return self.robot_xy()
        except Exception:
            return None

    def _log_goto_failure(self, gx, gy, start_xy, reason):
        """Say WHY a goal failed: how far the robot travelled and what move_base reported."""
        cur = self._safe_xy()
        state = actionlib.GoalStatus.to_string(self.mb.get_state())
        text = self.mb.get_goal_status_text()
        if cur and start_xy:
            moved = math.hypot(cur[0] - start_xy[0], cur[1] - start_xy[1])
            left = math.hypot(gx - cur[0], gy - cur[1])
            turned = "?"
            try:
                d = self.robot_yaw() - self.start_yaw
                turned = "%.0f deg" % math.degrees(math.atan2(math.sin(d), math.cos(d)))
            except Exception:
                pass
            s = self.cmd_stats
            rospy.logwarn("goal (%.2f, %.2f) FAILED: %s | move_base: %s '%s' | robot moved %.2f m, "
                          "turned %s net, %.2f m still to go, now at (%.2f, %.2f) | cmd_vel: "
                          "%d msgs, linear.x in [%.2f, %.2f], max |angular.z| %.2f",
                          gx, gy, reason, state, text, moved, turned, left, cur[0], cur[1],
                          s["n"], s["min_lin"], s["max_lin"], s["max_ang"])
        else:
            rospy.logwarn("goal (%.2f, %.2f) FAILED: %s | move_base: %s '%s' | robot pose unknown",
                          gx, gy, reason, state, text)

    # -- main loop -------------------------------------------------------
    def run(self):
        rospy.loginfo("waiting for move_base ...")
        self.mb.wait_for_server()
        state = "SELECT"
        cube = None
        cube_is_held = False
        while not rospy.is_shutdown():
            if self.explored_at is None:   # stay quiet while idling
                rospy.loginfo("state: %s", state)
            if state == "SELECT":
                cube = select_cube(self.cubes, self.robot_xy(), self.own_side,
                                   self.current_obstacles(), self.failures, self.wall_y,
                                   self.cfg["max_grasp_retries"] + 1,
                                   dist_weight=self.cfg.get("cube_dist_weight", DIST_WEIGHT))
                self.target_pub.publish(String(data=cube["id"] if cube else ""))
                if cube is None:
                    state = "EXPLORE"
                else:
                    self.explored_at = None
                    rospy.loginfo("target %s (%s) at (%.2f, %.2f)", cube["id"], cube["color"],
                                  cube["x"], cube["y"])
                    state = "GOTO_CUBE"

            elif state == "EXPLORE":
                if not self.explore_once():
                    if self.explore_reached == 0 and self.explore_retries < 2:
                        # Every goal failed: that is a navigation problem, not a finished
                        # exploration. Clear stale costmap data and the blacklist, retry.
                        self.explore_retries += 1
                        rospy.logerr("no frontier goal was reached (%d failed) - clearing costmaps "
                                     "and retrying (%d/2)", len(self.frontier_blacklist),
                                     self.explore_retries)
                        try:
                            self.clear_srv()
                        except rospy.ServiceException:
                            pass
                        self.frontier_blacklist = []
                        state = "SELECT"
                        continue
                    if self.explore_reached == 0:
                        # Never quit: keep trying from a clean state every 10 s.
                        rospy.logerr("NAVIGATION FAILURE: 0 goals reached, so exploration did NOT "
                                     "finish. See the 'FAILED' lines above. Retrying in 10 s.")
                        self.explore_retries = 0
                        self.frontier_blacklist = []
                        rospy.sleep(10.0)
                        state = "SELECT"
                        continue
                    else:
                        # Do NOT quit or idle: cubes can appear mid-run, so keep patrolling
                        # our side of the arena and re-check frontiers once per minute.
                        now = rospy.Time.now().to_sec()
                        if self.explored_at is None:
                            rospy.loginfo("exploration finished: %d goals reached, no frontiers "
                                          "left (%d skipped) - switching to patrol for new cubes",
                                          self.explore_reached, len(self.frontier_blacklist))
                            self.explored_at = now
                        elif now - self.explored_at > 60.0:
                            self.frontier_blacklist = []
                            self.explored_at = None
                        self.patrol_once()
                        state = "SELECT"
                        continue
                    break
                state = "SELECT"

            elif state == "GOTO_CUBE":
                # Approach from the robot's current bearing, stopping cube_standoff short.
                rx, ry = self.robot_xy()
                yaw = math.atan2(cube["y"] - ry, cube["x"] - rx)
                off = self.cfg["cube_standoff"]
                ok = self.goto(cube["x"] - off * math.cos(yaw), cube["y"] - off * math.sin(yaw),
                               yaw, watch_cube=cube["id"])
                state = "PICK" if ok else "RECOVER"

            elif state == "PICK":
                try:
                    ok = self.pick_srv().success
                except rospy.ServiceException:
                    ok = False
                cube_is_held = ok
                state = "GOTO_WALL" if ok else "RECOVER"

            elif state == "GOTO_WALL":
                x, y, yaw = wall_transfer_pose((cube["x"], cube["y"]), self.own_side,
                                               self.wall_y, self.cfg["wall_standoff"])
                # Close enough is enough (DWA dithers inside the wall's inflation band); then
                # square up to the wall, which the transfer needs.
                # stop_when: if the cube drops on the way, abandon the trip -> RECOVER -> SELECT
                # (the cube lies on the floor in view again and is picked up like any other).
                ok = self.goto(x, y, yaw, reach_dist=0.15, stop_when=self.lost_cube)
                if ok:
                    self.face(x, self.wall_y, trigger=0.15, tol=0.15)
                state = "TRANSFER" if ok else "RECOVER"

            elif state == "TRANSFER":
                try:
                    ok = self.transfer_srv().success
                except rospy.ServiceException:
                    ok = False
                if ok:
                    cube_is_held = False
                    self.score_log.append(cube["id"])
                    # Never pick the same cube again (with the stub arm it stays where it is).
                    self.failures[cube["id"]] = 99
                    rospy.loginfo("transferred %s (%d total)", cube["id"], len(self.score_log))
                    self.back_away_from_wall()
                    try:
                        self.clear_srv()
                        rospy.loginfo("cleared navigation costmaps after transfer")
                    except rospy.ServiceException as e:
                        rospy.logwarn("could not refresh costmaps after transfer: %s", e)
                state = "SELECT" if ok else "RECOVER"

            elif state == "RECOVER":
                try:
                    holding = self.holding_srv().success
                except rospy.ServiceException:
                    holding = cube_is_held
                if cube and not holding:
                    self.failures[cube["id"]] = self.failures.get(cube["id"], 0) + 1
                try:
                    self.stow_srv()
                except rospy.ServiceException:
                    pass
                self.mb.cancel_all_goals()
                cube_is_held = holding
                state = "GOTO_WALL" if holding and cube else "SELECT"


if __name__ == "__main__":
    rospy.init_node("mission_fsm")
    Mission().run()
