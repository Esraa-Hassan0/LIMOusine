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
from geometry_msgs.msg import PoseStamped, Quaternion
from nav_msgs.srv import GetPlan
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf.transformations import quaternion_from_euler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cube_selector import select_cube, wall_transfer_pose  # noqa: E402
from frontier import pick_frontier  # noqa: E402
import numpy as np  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402


class Mission:
    def __init__(self):
        cfg_path = rospy.get_param("~config")
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)
        self.own_side = self.cfg["own_side"]
        self.wall_y = self.cfg["arena"]["wall_y"]
        # Obstacle circles for the risk term (from config until the map-based
        # obstacle extraction is implemented).
        self.obstacles = [(o["x"], o["y"], o["size"][0] if o["shape"] == "cylinder"
                           else max(o["size"]) / 2) for o in self.cfg["obstacles"]]
        self.cubes = []
        self.failures = {}
        self.score_log = []
        self.tf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf)
        rospy.Subscriber("/limo_cup/cubes", String, self._cubes_cb, queue_size=1)
        self.map = None
        self.frontier_blacklist = []   # world (x, y) of frontier goals that failed
        rospy.Subscriber("/map", OccupancyGrid, self._map_cb, queue_size=1)
        self.mb = actionlib.SimpleActionClient("move_base", MoveBaseAction)
        self.plan_srv = rospy.ServiceProxy("/move_base/make_plan", GetPlan)
        self.pick_srv = rospy.ServiceProxy("/limo_cup/arm/pick", Trigger)
        self.transfer_srv = rospy.ServiceProxy("/limo_cup/arm/transfer", Trigger)
        self.stow_srv = rospy.ServiceProxy("/limo_cup/arm/stow", Trigger)

    # -- helpers ---------------------------------------------------------
    def _cubes_cb(self, msg):
        self.cubes = json.loads(msg.data)

    def _map_cb(self, msg):
        self.map = msg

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
            if self.reachable(rx, ry, cand[0], cand[1]):
                goal = cand
                break
            rospy.logwarn("frontier (%.2f, %.2f) unreachable - skipping", *cand)
            self.frontier_blacklist.append(cand)
        if goal is None:
            # False => exploration finished. True => we only skipped a batch of
            # unreachable candidates; the next call tries the remaining ones.
            return not no_frontier_left
        rospy.loginfo("exploring toward frontier (%.2f, %.2f)", *goal)
        yaw = math.atan2(goal[1] - ry, goal[0] - rx)
        # Abort early if a cube shows up so SELECT can take over.
        ok = self.goto(goal[0], goal[1], yaw, timeout=40.0, stop_when=lambda: bool(self.cubes),
                       reach_dist=0.3)
        if not ok and not self.cubes:
            self.frontier_blacklist.append(goal)
        return True

    def reachable(self, rx, ry, gx, gy):
        """Ask move_base's global planner whether a path to (gx, gy) exists."""
        def pose(x, y):
            p = PoseStamped()
            p.header.frame_id = "map"
            p.pose.position.x, p.pose.position.y = x, y
            p.pose.orientation.w = 1.0
            return p
        try:
            resp = self.plan_srv(pose(rx, ry), pose(gx, gy), 0.0)
            return len(resp.plan.poses) > 0
        except rospy.ServiceException:
            return True   # planner service unavailable: don't block on the check

    def robot_xy(self):
        t = self.tf.lookup_transform("map", "base_link", rospy.Time(0), rospy.Duration(1.0))
        return (t.transform.translation.x, t.transform.translation.y)

    def cube_visible(self, cube_id):
        return any(c["id"] == cube_id for c in self.cubes)

    def goto(self, x, y, yaw, watch_cube=None, timeout=60.0, stop_when=None, reach_dist=None):
        """Send a move_base goal. Returns True on success. Aborts if the watched cube vanishes."""
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = "map"
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x, goal.target_pose.pose.position.y = x, y
        goal.target_pose.pose.orientation = Quaternion(*quaternion_from_euler(0, 0, yaw))
        self.mb.send_goal(goal)
        t0, rate = rospy.Time.now(), rospy.Rate(5)
        while not rospy.is_shutdown():
            # NB: Duration(0) would mean "wait forever" here, so poll with a short timeout.
            if self.mb.wait_for_result(rospy.Duration(0.2)):
                return self.mb.get_state() == actionlib.GoalStatus.SUCCEEDED
            if reach_dist is not None:
                # "Close enough" counts as arrived: DWA often dithers near a goal
                # with tight tolerances, and exploration points need no precision.
                try:
                    rx, ry = self.robot_xy()
                    if math.hypot(x - rx, y - ry) < reach_dist:
                        self.mb.cancel_goal()
                        return True
                except Exception:
                    pass
            if (rospy.Time.now() - t0).to_sec() > timeout:
                break
            if stop_when and stop_when():
                break
            if watch_cube and not self.cube_visible(watch_cube):
                rospy.logwarn("target cube vanished -> re-plan")
                break
            rate.sleep()
        self.mb.cancel_goal()
        return False

    # -- main loop -------------------------------------------------------
    def run(self):
        rospy.loginfo("waiting for move_base ...")
        self.mb.wait_for_server()
        state = "SELECT"
        cube = None
        while not rospy.is_shutdown():
            rospy.loginfo("state: %s", state)
            if state == "SELECT":
                cube = select_cube(self.cubes, self.robot_xy(), self.own_side,
                                   self.obstacles, self.failures, self.wall_y,
                                   self.cfg["max_grasp_retries"] + 1)
                if cube is None:
                    state = "EXPLORE"
                else:
                    rospy.loginfo("target %s (%s) at (%.2f, %.2f)", cube["id"], cube["color"],
                                  cube["x"], cube["y"])
                    state = "GOTO_CUBE"

            elif state == "EXPLORE":
                if not self.explore_once():
                    rospy.loginfo("exploration finished: no frontiers left (%d skipped or failed "
                                  "along the way) and no cubes on our side - done",
                                  len(self.frontier_blacklist))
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
                state = "GOTO_WALL" if ok else "RECOVER"

            elif state == "GOTO_WALL":
                x, y, yaw = wall_transfer_pose((cube["x"], cube["y"]), self.own_side,
                                               self.wall_y, self.cfg["wall_standoff"])
                state = "TRANSFER" if self.goto(x, y, yaw) else "RECOVER"

            elif state == "TRANSFER":
                try:
                    ok = self.transfer_srv().success
                except rospy.ServiceException:
                    ok = False
                if ok:
                    self.score_log.append(cube["id"])
                    rospy.loginfo("transferred %s (%d total)", cube["id"], len(self.score_log))
                state = "SELECT" if ok else "RECOVER"

            elif state == "RECOVER":
                if cube:
                    self.failures[cube["id"]] = self.failures.get(cube["id"], 0) + 1
                try:
                    self.stow_srv()
                except rospy.ServiceException:
                    pass
                self.mb.cancel_all_goals()
                state = "SELECT"


if __name__ == "__main__":
    rospy.init_node("mission_fsm")
    Mission().run()
