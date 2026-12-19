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
import threading

import actionlib
import rospy
import tf2_ros
import yaml
from geometry_msgs.msg import PoseStamped, Quaternion, Twist, Vector3
from nav_msgs.srv import GetPlan
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from rosgraph_msgs.msg import Log
from std_msgs.msg import String
from std_srvs.srv import Empty, Trigger
from tf.transformations import euler_from_quaternion, quaternion_from_euler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_cfg  # noqa: E402
from cube_selector import (
    DISTANCE_WEIGHT,
    POINTS,
    POINTS_WEIGHT,
    cube_approach_candidates,
    cube_clear_of_walls,
    select_cube,
    update_transferred,
    wall_transfer_pose,
    on_own_side,
)  # noqa: E402
from frontier import pick_frontier, snap_to_clear_cell  # noqa: E402
from map_obstacles import obstacle_circles  # noqa: E402
from nav_utils import (
    stall_action,
    nearest_in_robot_frame,
    clear_circle,  # noqa: E402
    nearest_blocked,
    wrap_angle,
    patrol_waypoints,
    best_escape_twist,
    Trail,
    reverse_cmd,
    motion_hits,
    predict_poses,
    wall_gap,
    grid_motion_ok,
    dedupe_cubes,
    seg_point_dist,
    rect_gap,
    to_robot_frame,
)
from costmap_probe import (
    render,
    describe,
    parse_footprint,
    DEFAULT_FOOTPRINT,
)  # noqa: E402

try:  # simulator ground truth, only available when running under Gazebo
    from gazebo_msgs.srv import GetModelState
except ImportError:  # pragma: no cover
    GetModelState = None
import numpy as np  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402
try:
    from map_msgs.msg import OccupancyGridUpdate  # noqa: E402
except ImportError:
    OccupancyGridUpdate = None


class Mission:
    STALL_WINDOW = 5.0   # below move_base controller_patience (7.0 s) without prematurely clearing during turns
    DWA_FAILURE_RECOVERY_DELAY = 2.0
    DWA_FAILURE_GAP = 1.5
    MAX_DWA_RECOVERIES = 2
    MAX_UNSTICK = 2      # in-place replan attempts around a predicted cube conflict
    STUCK_CUBE_DIST = 0.42  # cube within this range of the robot can be picked to clear a stall
    STUCK_CUBE_GAP = 0.09   # cube this close to the chassis is physically blocking it

    def __init__(self):
        cfg_path = rospy.get_param("~config")
        with open(cfg_path) as f:
            self.cfg = yaml.safe_load(f)
        self.own_side = robot_cfg.own_side(self.cfg)
        self.map_frame, self.base_frame = robot_cfg.map_frame(), robot_cfg.frame(
            "base_link"
        )
        self.model = robot_cfg.model_name()
        self.wall_y = self.cfg["arena"]["wall_y"]
        # Obstacle circles for the risk term (from config until the map-based
        # obstacle extraction is implemented).
        self.obstacles = [
            (
                o["x"],
                o["y"],
                o["size"][0] if o["shape"] == "cylinder" else max(o["size"]) / 2,
            )
            for o in self.cfg["obstacles"]
            if (o["y"] - self.wall_y) * self.own_side > 0
        ]
        self.map_obs_stamp = None  # map stamp the cached obstacle list was built from
        self.map_obs = None
        self.target_pub = rospy.Publisher(
            "limo_cup/target_cube", String, queue_size=1, latch=True
        )
        self.cubes = []
        self.cubes_seq = 0
        self._goto_active = False
        self.target_id = None
        self.held_id = None
        # Stuck recovery: breadcrumb trail to reverse along, and no-go zones dropped where we got stuck
        self.trail = Trail()
        self.zones = []  # {"x", "y", "r", "until"}; also published for cube_layer -> global costmap
        self.clean_pub = rospy.Publisher("limo_cup/cubes_clean", String, queue_size=1, latch=True)
        self.zone_pub = rospy.Publisher("limo_cup/avoid_zones", String, queue_size=1, latch=True)
        self.picked_pub = rospy.Publisher("limo_cup/cube_picked", String, queue_size=1)
        self.transferred_pub = rospy.Publisher("limo_cup/cube_transferred", String, queue_size=1)
        self.failures = {}
        self.transferred = set()
        self.transferred_absent_since = {}
        self.transferred_lock = threading.Lock()
        self.score_log = []
        self.stuck_pos = None
        self.nav_fails_here = 0
        self._pending_pick = None  # cube id queued for PICK because it is blocking us
        self._stuck_pick_id = None  # cube id when PICK was entered to clear a blockage
        self._better_cube_cache = None  # negative preemption-check cache during GOTO_CUBE
        self.tf = tf2_ros.Buffer()
        tf2_ros.TransformListener(self.tf)
        rospy.Subscriber("limo_cup/cubes", String, self._cubes_cb, queue_size=1)
        self.map = None
        self.frontier_blacklist = []  # world (x, y) of frontier goals that failed
        rospy.Subscriber("map", OccupancyGrid, self._map_cb, queue_size=1)
        self.lcost = None  # local costmap, for the stall report
        rospy.Subscriber(
            "move_base/local_costmap/costmap",
            OccupancyGrid,
            lambda m: setattr(self, "lcost", m),
            queue_size=1,
        )
        self.gcost = None  # global costmap, used to keep goals out of obstacle margins
        # move_base publishes the FULL global costmap only once (at start-up, when it still
        # holds no obstacles); later changes arrive on costmap_updates.
        rospy.Subscriber("move_base/global_costmap/costmap", OccupancyGrid, self._gcost_cb, queue_size=1)
        if OccupancyGridUpdate is not None:
            rospy.Subscriber("move_base/global_costmap/costmap_updates", OccupancyGridUpdate,
                             self._gcost_update_cb, queue_size=5)
        self.cooldown = {}
        self.nav_fail_count = {}
        self.bad_wall_xs = []  # [(x, until_s)] wall slots where docking/transfer just failed
        self.mb = actionlib.SimpleActionClient("move_base", MoveBaseAction)
        self._move_base_log_name = rospy.resolve_name("move_base")
        self._dwa_log_lock = threading.Lock()
        self._dwa_failure_since = None
        self._dwa_failure_last = None
        rospy.Subscriber("/rosout", Log, self._rosout_cb, queue_size=100)
        self.plan_srv = rospy.ServiceProxy("move_base/make_plan", GetPlan)
        self.clear_srv = rospy.ServiceProxy("move_base/clear_costmaps", Empty)
        # What the planner commanded during the current goal (for failure diagnostics).
        self.cmd_stats = {"n": 0, "max_lin": 0.0, "max_ang": 0.0, "min_lin": 0.0}
        self.win_stats = {"max_lin": 0.0, "max_ang": 0.0}
        self.last_cmd = (0.0, 0.0)
        rospy.Subscriber("cmd_vel", Twist, self._cmd_cb, queue_size=10)
        # Used ONLY by face(), while no move_base goal is active.
        self.cmd_pub = rospy.Publisher("cmd_vel", Twist, queue_size=1)
        self.explore_reached = 0  # exploration goals actually reached
        self.explore_retries = 0
        self.explored_at = None  # sim time when exploration last ran out of frontiers
        self._last_uncollected_reset = -1e9
        a = self.cfg["arena"]
        self.patrol_pts = patrol_waypoints(
            a["half_width_x"], a["depth_per_side"], self.own_side, self.wall_y
        )
        self.patrol_idx = 0
        self.pick_srv = rospy.ServiceProxy("limo_cup/arm/pick", Trigger)
        self.transfer_srv = rospy.ServiceProxy("limo_cup/arm/transfer", Trigger)
        self.stow_srv = rospy.ServiceProxy("limo_cup/arm/stow", Trigger)
        self.holding_srv = rospy.ServiceProxy("limo_cup/arm/is_holding", Trigger)
        rospy.Timer(rospy.Duration(0.1), self._trail_cb)

    # -- helpers ---------------------------------------------------------
    def _transferred_snapshot(self):
        with self.transferred_lock:
            return set(self.transferred)

    def _cubes_cb(self, msg):
        self.cubes_seq += 1
        cubes = json.loads(msg.data)
        own = [c for c in cubes if (c["y"] - self.wall_y) * self.own_side > 0]
        now = rospy.Time.now().to_sec()
        own_ids = {c["id"] for c in own}
        with self.transferred_lock:
            update_transferred(self.transferred, self.transferred_absent_since, own_ids, now)
        # Merge split contours/close duplicate tracks (< 0.10 m) without dropping nearby distinct cubes.
        self.cubes = dedupe_cubes(own, radius=0.10, prefer=self.target_id)
        self._publish_clean()

    def _publish_clean(self):
        """Cubes for the costmap layer: deduplicated, own side, minus held/transferred ones."""
        transferred = self._transferred_snapshot()
        held = getattr(self, "held_id", None)
        clean = [c for c in self.cubes if c["id"] not in transferred and c["id"] != held]
        self.clean_pub.publish(String(data=json.dumps(clean)))

    def _best_approach_path_cost(self, cube, robot_xy):
        """Minimum navigable approach cost to `cube` across up to 6 clear approach spots."""
        fail_n = self.failures.get(cube["id"], 0) + self.nav_fail_count.get(cube["id"], 0)
        cands, wall_face_yaw = cube_approach_candidates(
            cube,
            robot_xy,
            self.cfg["arena"],
            self.own_side,
            standoff=self.cfg["cube_standoff"],
            fail_n=fail_n,
        )
        seen = set()
        best = None
        evaluated = 0
        for cx, cy in cands:
            spot = self.clear_spot((cx, cy), max_cost=65)
            if spot is None:
                continue
            key = (round(spot[0], 2), round(spot[1], 2))
            if key in seen:
                continue
            seen.add(key)
            if self._cube_clearance(spot[0], spot[1], (cube["id"],)) < 0.24:
                continue
            if self._obstacle_clearance(spot[0], spot[1]) < 0.21:
                continue
            if (
                wall_face_yaw is not None
                and abs(wrap_angle(math.atan2(cube["y"] - spot[1], cube["x"] - spot[0]) - wall_face_yaw))
                > math.radians(60)
            ):
                continue
            ok_plan, path_len, pinch_cells = self._plan_metrics(
                robot_xy[0], robot_xy[1], spot[0], spot[1]
            )
            evaluated += 1
            if ok_plan:
                score = path_len + 0.35 * pinch_cells + 0.03 * self._spot_cost(spot[0], spot[1])
                if best is None or score < best:
                    best = score
            if evaluated >= 6:
                break
        return 12.0 if best is None else best

    def _select_candidate(self, robot_xy, log_cooldown=False, compute_paths=False):
        transferred = self._transferred_snapshot()
        avail = [c for c in self.cubes if c["id"] not in transferred]
        now = rospy.Time.now().to_sec()
        ready = [c for c in avail if now >= self.cooldown.get(c["id"], 0.0)]
        if log_cooldown and len(ready) < len(avail):
            rospy.loginfo(
                "skipping for now (cooling down after failed approach): %s",
                ", ".join(c["id"] for c in avail if c not in ready),
            )
        max_failures = self.cfg["max_grasp_retries"] + 1
        path_costs = None
        if compute_paths and self.gcost is not None:
            elig = [
                c for c in ready
                if on_own_side(c, self.own_side, self.wall_y)
                and cube_clear_of_walls(
                    c,
                    self.cfg["arena"],
                    self.cfg["cube_size"],
                    self.cfg["cube_wall_clearance"],
                )
                and self.failures.get(c["id"], 0) < max_failures
            ]
            if len(elig) >= 2:
                # Every tier can now win on proximity, so evaluate planned travel
                # cost for all eligible cubes (not only the highest-point tier).
                path_costs = {
                    c["id"]: self._best_approach_path_cost(c, robot_xy)
                    for c in elig
                }
        return select_cube(
            ready,
            robot_xy,
            self.own_side,
            self.current_obstacles(),
            self.failures,
            self.wall_y,
            max_failures,
            arena=self.cfg["arena"],
            cube_size=self.cfg["cube_size"],
            min_wall_clearance=self.cfg["cube_wall_clearance"],
            prefer_id=self.target_id,
            risk_dist=self.cfg.get("inflation_penalty_dist", 0.35),
            points=self.cfg.get("cube_points"),
            path_costs=path_costs,
            nav_failures=self.nav_fail_count,
            points_weight=self.cfg.get("cube_points_weight", POINTS_WEIGHT),
            distance_weight=self.cfg.get("cube_distance_weight", DISTANCE_WEIGHT),
        )

    def _has_selectable_cube(self):
        xy = self._safe_xy()
        if xy is None:
            return False
        return self._select_candidate(xy, log_cooldown=False) is not None

    def _nearby_same_color_ids(self, cube, radius=0.15):
        """IDs of `cube` and any close same-color duplicate tracks around it."""
        ids = {cube["id"]}
        for c in self.cubes:
            if c["color"] == cube["color"] and math.hypot(c["x"] - cube["x"], c["y"] - cube["y"]) <= radius:
                ids.add(c["id"])
        return sorted(ids)

    def _cube_points(self, cube):
        pts_map = self.cfg.get("cube_points") or POINTS
        return pts_map.get(cube["color"], 0)

    def _has_better_cube(self, current_cube):
        """Whether another cube now outscores the current target under the cost function."""
        if current_cube is None:
            return False
        xy = self._safe_xy()
        if xy is None:
            return False
        now = rospy.Time.now().to_sec()
        sig = tuple(sorted(
            (c["id"], round(c["x"], 2), round(c["y"], 2)) for c in self.cubes
        ))
        cache = self._better_cube_cache
        if cache is not None:
            cid, csig, cxy, ct = cache
            if (
                cid == current_cube["id"]
                and csig == sig
                and now - ct < 0.5
                and math.hypot(xy[0] - cxy[0], xy[1] - cxy[1]) < 0.08
            ):
                return False
        # Fast check first: if even straight-line scoring keeps the current target,
        # skip the expensive planned-path evaluation.
        eu_best = self._select_candidate(xy, log_cooldown=False)
        if eu_best is None or eu_best["id"] == current_cube["id"]:
            better = False
        else:
            # Planned path costs can make a seemingly closer cube unreachable;
            # confirm with the same path-aware scoring used by SELECT so GOTO_CUBE
            # does not keep preempting itself on straight-line distance alone.
            best = self._select_candidate(xy, log_cooldown=False, compute_paths=True)
            better = best is not None and best["id"] != current_cube["id"]
        if better:
            self._better_cube_cache = None
        else:
            self._better_cube_cache = (current_cube["id"], sig, xy, now)
        return better

    def _has_higher_penalty_cube(self, current_cube):
        """Deprecated alias for _has_better_cube."""
        return self._has_better_cube(current_cube)

    def _pose_quick(self):
        try:
            t = self.tf.lookup_transform(self.map_frame, self.base_frame, rospy.Time(0),
                                         rospy.Duration(0.05))
        except Exception:
            return None
        q = t.transform.rotation
        return (t.transform.translation.x, t.transform.translation.y,
                euler_from_quaternion([q.x, q.y, q.z, q.w])[2])

    def _trail_cb(self, _evt):
        p = self._pose_quick()
        if p is not None:
            self.trail.add(p)

    def _map_cb(self, msg):
        self.map = msg

    def _cmd_cb(self, msg):
        self.last_cmd = (msg.linear.x, msg.angular.z)
        s = self.cmd_stats
        s["n"] += 1
        s["max_lin"] = max(s["max_lin"], msg.linear.x)
        s["min_lin"] = min(s["min_lin"], msg.linear.x)
        s["max_ang"] = max(s["max_ang"], abs(msg.angular.z))
        w = self.win_stats
        w["max_lin"] = max(w["max_lin"], abs(msg.linear.x))
        w["max_ang"] = max(w["max_ang"], abs(msg.angular.z))

    def _rosout_cb(self, msg):
        if not self._goto_active:
            return
        log_name = msg.name.replace(".", "/").strip("/")
        target_name = self._move_base_log_name.strip("/")
        if log_name != target_name:
            return
        text = msg.msg or ""
        if (
            "DWA planner failed to produce path" not in text
            and "Rotation cmd in collision" not in text
            and "Aborting because a valid control" not in text
        ):
            return
        now = rospy.Time.now()
        with self._dwa_log_lock:
            if (self._dwa_failure_last is None
                    or (now - self._dwa_failure_last).to_sec() > self.DWA_FAILURE_GAP):
                self._dwa_failure_since = now
            self._dwa_failure_last = now

    def _dwa_failure_duration(self, now):
        with self._dwa_log_lock:
            since, last = self._dwa_failure_since, self._dwa_failure_last
            if last is not None and (now - last).to_sec() > self.DWA_FAILURE_GAP:
                self._dwa_failure_since = None
                self._dwa_failure_last = None
                return 0.0
        if since is None or last is None:
            return 0.0
        return max(0.0, (now - since).to_sec())

    def _reset_dwa_failure_window(self):
        with self._dwa_log_lock:
            self._dwa_failure_since = None
            self._dwa_failure_last = None

    def current_obstacles(self):
        """Obstacle circles for the cube-risk term, from the LIVE SLAM map (rebuilt whenever
        gmapping publishes a new map). Falls back to config/arena.yaml until a map exists.
        """
        m = self.map
        if m is None:
            return self.obstacles
        if m.header.stamp != self.map_obs_stamp:
            a = self.cfg["arena"]
            grid = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
            old = None if self.map_obs is None else len(self.map_obs)
            ymin, ymax = (
                (a["wall_y"] - a["depth_per_side"], a["wall_y"])
                if self.own_side < 0
                else (a["wall_y"], a["wall_y"] + a["depth_per_side"])
            )
            self.map_obs = obstacle_circles(
                grid,
                m.info.resolution,
                (m.info.origin.position.x, m.info.origin.position.y),
                (-a["half_width_x"], a["half_width_x"], ymin, ymax),
            )
            self.map_obs_stamp = m.header.stamp
            if old != len(self.map_obs):
                rospy.loginfo(
                    "obstacles from SLAM map: %d occupied cells away from the boundary",
                    len(self.map_obs),
                )
        return self.map_obs

    def robot_yaw(self):
        t = self.tf.lookup_transform(
            self.map_frame, self.base_frame, rospy.Time(0), rospy.Duration(1.0)
        )
        q = t.transform.rotation
        return euler_from_quaternion([q.x, q.y, q.z, q.w])[2]

    def explore_once(self):
        """Drive to the best frontier on our side. Returns False when nothing is left."""
        if self.map is None:
            rospy.sleep(1.0)
            return True  # no map yet; try again
        m = self.map
        grid = np.array(m.data, dtype=np.int8).reshape(m.info.height, m.info.width)
        rx, ry = self.robot_xy()
        goal, no_frontier_left = None, False
        for _ in range(8):  # skip frontiers the global planner cannot reach
            cand = pick_frontier(
                grid,
                m.info.resolution,
                (m.info.origin.position.x, m.info.origin.position.y),
                (rx, ry),
                self.own_side,
                self.wall_y,
                blacklist=self.frontier_blacklist,
            )
            if cand is None:
                no_frontier_left = True
                break
            spot = self.clear_spot(cand)
            if spot is None:
                rospy.logwarn(
                    "frontier (%.2f, %.2f): no obstacle-free spot nearby - skipping",
                    *cand
                )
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
        rospy.loginfo(
            "exploring toward frontier (%.2f, %.2f) via clear spot (%.2f, %.2f)",
            frontier[0],
            frontier[1],
            goal[0],
            goal[1],
        )
        yaw = math.atan2(goal[1] - ry, goal[0] - rx)
        # Abort early if a cube shows up so SELECT can take over.
        self.interrupted = False
        ok = self.goto(
            goal[0],
            goal[1],
            yaw,
            timeout=40.0,
            stop_when=self._has_selectable_cube,
            reach_dist=0.3,
        )
        if (
            ok or self.interrupted
        ):  # stopped on purpose because a cube appeared: that is progress
            self.explore_reached += 1
        if ok or not self.interrupted:
            # Visited or genuinely failed (not interrupted by a newly visible cube):
            # blacklist so unreachable frontiers are never retried in a tight loop.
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
            self.goto(
                spot[0],
                spot[1],
                yaw,
                timeout=40.0,
                stop_when=self._has_selectable_cube,
                reach_dist=0.35,
            )
            return True
        rospy.sleep(1.0)
        return False

    def clear_spot(self, frontier, max_cost=None):
        """Nearest spot to `frontier` that is clear of obstacle margins, or None.

        Falls back to the frontier itself if the global costmap is not available yet."""
        gc = self.gcost
        if gc is None:
            return frontier
        cost = np.array(gc.data, dtype=np.int16).reshape(gc.info.height, gc.info.width)
        return snap_to_clear_cell(
            cost,
            gc.info.resolution,
            (gc.info.origin.position.x, gc.info.origin.position.y),
            frontier[0],
            frontier[1],
            max_cost=self.cfg.get("goal_max_cost", 35) if max_cost is None else max_cost,
        )

    def _cancel_move_base(self, wait=0.5):
        """Cancel active move_base goal and wait for server to leave ACTIVE/PREEMPTING."""
        self._goto_active = False
        if self.mb.get_state() in (
            actionlib.GoalStatus.PENDING,
            actionlib.GoalStatus.ACTIVE,
            actionlib.GoalStatus.PREEMPTING,
            actionlib.GoalStatus.RECALLING,
        ):
            self.mb.cancel_goal()
            self.mb.wait_for_result(rospy.Duration(wait))

    def _plan_lookahead_xy(self, gx, gy, lookahead=0.28):
        """Return a point ~`lookahead` m along move_base's global plan to (gx, gy), or (gx, gy)."""
        cur = self._safe_xy()
        if cur is None or math.hypot(gx - cur[0], gy - cur[1]) <= lookahead:
            return (gx, gy)

        def _pose(px, py):
            p = PoseStamped()
            p.header.frame_id = self.map_frame
            p.pose.position.x, p.pose.position.y = px, py
            p.pose.orientation.w = 1.0
            return p

        try:
            resp = self.plan_srv(_pose(cur[0], cur[1]), _pose(gx, gy), 0.0)
            poses = resp.plan.poses
            if poses:
                for ps in poses:
                    px, py = ps.pose.position.x, ps.pose.position.y
                    if math.hypot(px - cur[0], py - cur[1]) >= lookahead:
                        return (px, py)
                last = poses[-1].pose.position
                return (last.x, last.y)
        except rospy.ServiceException:
            pass
        return (gx, gy)

    def _plan_metrics(self, rx, ry, gx, gy):
        """Return (reachable, path_len_m, pinch_cells) from move_base's global planner."""

        def pose(x, y):
            p = PoseStamped()
            p.header.frame_id = self.map_frame
            p.pose.position.x, p.pose.position.y = x, y
            p.pose.orientation.w = 1.0
            return p

        try:
            resp = self.plan_srv(pose(rx, ry), pose(gx, gy), 0.0)
        except rospy.ServiceException:
            return (True, math.hypot(gx - rx, gy - ry), 0)
        poses = resp.plan.poses
        if not poses:
            return (False, float("inf"), 0)
        path_len = 0.0
        px_prev, py_prev = rx, ry
        pinch_cells = 0
        seen_cells = set()
        gc = self.gcost
        res = gc.info.resolution if gc is not None else None
        ox = gc.info.origin.position.x if gc is not None else 0.0
        oy = gc.info.origin.position.y if gc is not None else 0.0
        gw = gc.info.width if gc is not None else 0
        gh = gc.info.height if gc is not None else 0
        for ps in poses:
            px, py = ps.pose.position.x, ps.pose.position.y
            path_len += math.hypot(px - px_prev, py - py_prev)
            px_prev, py_prev = px, py
            if gc is not None:
                ci = int((px - ox) / res)
                ri = int((py - oy) / res)
                if (ci, ri) not in seen_cells and 0 <= ri < gh and 0 <= ci < gw:
                    seen_cells.add((ci, ri))
                    if int(gc.data[ri * gw + ci]) >= 80:
                        pinch_cells += 1
        return (True, max(path_len, math.hypot(gx - rx, gy - ry)), pinch_cells)

    def reachable(self, rx, ry, gx, gy):
        """Ask move_base's global planner whether a path to (gx, gy) exists."""
        return self._plan_metrics(rx, ry, gx, gy)[0]

    def robot_xy(self):
        t = self.tf.lookup_transform(
            self.map_frame, self.base_frame, rospy.Time(0), rospy.Duration(1.0)
        )
        return (t.transform.translation.x, t.transform.translation.y)

    def _gcost_cb(self, m):
        m.data = np.array(m.data, dtype=np.int16)
        self.gcost = m

    def _gcost_update_cb(self, u):
        g = self.gcost
        if g is None:
            return
        try:
            arr = np.array(u.data, dtype=np.int16).reshape(u.height, u.width)
            full = np.asarray(g.data).reshape(g.info.height, g.info.width)
            full[u.y : u.y + u.height, u.x : u.x + u.width] = arr
        except Exception:
            pass

    def _cube_in_pick_range(self, cube_id, dmin=0.22, dmax=0.35, max_bearing=0.28,
                            target_yaw=None, max_yaw_err=0.60):
        c = next((q for q in self.cubes if q["id"] == cube_id), None)
        cur = self._pose3()
        if not c or not cur:
            return False
        dx, dy = c["x"] - cur[0], c["y"] - cur[1]
        d = math.hypot(dx, dy)
        bearing = abs(wrap_angle(math.atan2(dy, dx) - cur[2]))
        if not (dmin <= d <= dmax and bearing <= max_bearing):
            return False
        if bearing > 0.12 and self._cube_clearance(cur[0], cur[1], (cube_id,)) < 0.23:
            return False
        if target_yaw is not None and abs(wrap_angle(cur[2] - target_yaw)) > max_yaw_err:
            return False
        return True

    def cube_visible(self, cube_id):
        return any(c["id"] == cube_id for c in self.cubes)

    def _clear_costmaps(self, wait=0.45):
        """Clear move_base costmaps and wait for cube_layer/virtual_wall to repopulate them."""
        try:
            self.clear_srv()
        except rospy.ServiceException:
            return False
        if wait > 0.0:
            rospy.sleep(wait)
        return True

    def _recover_from_dwa_failure(self, x, y, face_target=True):
        """Move toward clearance using the live costmap, refresh costmaps, then re-face target."""
        self._escape_nudge()
        self._clear_costmaps()
        if face_target:
            fx, fy = self._plan_lookahead_xy(x, y)
            self.face(fx, fy, clearance_nudge=False)
        self._reset_dwa_failure_window()

    def goto(
        self,
        x,
        y,
        yaw,
        watch_cube=None,
        timeout=60.0,
        stop_when=None,
        reach_dist=None,
        face_first=True,
        reach_yaw_tol=None,
        ready_when=None,
    ):
        """Send a move_base goal. Returns True on success. Aborts if the watched cube vanishes."""
        self.interrupted = False
        # Last line of defence: never hand move_base a goal that sits on a lethal cell.
        # A goal inside an obstacle band is exactly what makes DWA reject every trajectory.
        if self.gcost is not None and self._spot_cost(x, y) >= 99:
            snapped = self.clear_spot((x, y))
            if snapped is not None:
                rospy.logwarn(
                    "goal (%.2f, %.2f) is on a lethal cell - moving it to (%.2f, %.2f)",
                    x,
                    y,
                    snapped[0],
                    snapped[1],
                )
                x, y = snapped
        dwa_recoveries = 0
        self._reset_dwa_failure_window()
        if face_first:
            fx, fy = self._plan_lookahead_xy(x, y)
            self.face(fx, fy, clearance_nudge=True)
        cur_pre = self._pose3()
        if cur_pre is not None:
            fx_pre, fy_pre = self._plan_lookahead_xy(x, y)
            err_pre = abs(wrap_angle(math.atan2(fy_pre - cur_pre[1], fx_pre - cur_pre[0]) - cur_pre[2]))
            if err_pre > 0.45 and self._cube_clearance(cur_pre[0], cur_pre[1], (watch_cube,)) < 0.24:
                if self._escape_nudge():
                    self._clear_costmaps()
                    if face_first:
                        fx_pre, fy_pre = self._plan_lookahead_xy(x, y)
                        self.face(fx_pre, fy_pre, clearance_nudge=False)
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = self.map_frame
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x, goal.target_pose.pose.position.y = x, y
        goal.target_pose.pose.orientation = Quaternion(
            *quaternion_from_euler(0, 0, yaw)
        )
        t0 = rospy.Time.now()
        start_xy = self._safe_xy()
        try:
            self.start_yaw = self.robot_yaw()
        except Exception:
            self.start_yaw = None
        self.cmd_stats = {"n": 0, "max_lin": 0.0, "max_ang": 0.0, "min_lin": 0.0}
        self.win_stats = {"max_lin": 0.0, "max_ang": 0.0}
        reason = "shutdown"
        cube_replans = 0
        stall_cleared = False
        no_translate_windows = 0
        cube_hit_candidate, cube_hit_count = None, 0
        watch_missing_since = None
        last_pose, last_check_t = self._pose3(), rospy.Time.now()
        self._reset_dwa_failure_window()
        self._goto_active = True
        try:
            self.mb.send_goal(goal)
            while not rospy.is_shutdown():
                # NB: Duration(0) would mean "wait forever" here, so poll with a short timeout.
                if self.mb.wait_for_result(rospy.Duration(0.08)):
                    state = self.mb.get_state()
                    ok = state == actionlib.GoalStatus.SUCCEEDED
                    if not ok:
                        self._log_goto_failure(x, y, start_xy, "move_base ended the goal")
                    return ok
                if reach_dist is not None:
                    # "Close enough" counts as arrived: DWA often dithers near a goal
                    # with tight tolerances, and exploration points need no precision.
                    cur3 = self._pose3()
                    if cur3 and math.hypot(x - cur3[0], y - cur3[1]) < reach_dist:
                        if reach_yaw_tol is None or abs(wrap_angle(yaw - cur3[2])) < reach_yaw_tol:
                            self._cancel_move_base()
                            return True
                if ready_when is not None and ready_when():
                    self._cancel_move_base()
                    return True
                if watch_cube:
                    target_c = next((c for c in self.cubes if c["id"] == watch_cube), None)
                    cur3 = self._pose3()
                    if target_c and cur3:
                        td = math.hypot(target_c["x"] - cur3[0], target_c["y"] - cur3[1])
                        if td < 0.25:
                            tb = abs(wrap_angle(
                                math.atan2(target_c["y"] - cur3[1], target_c["x"] - cur3[0]) - cur3[2]
                            ))
                            self._cancel_move_base()
                            if tb <= 0.32:
                                return True
                            if td < 0.22 and self._motion_ok(-0.10, 0.0, horizon=0.5, dt=0.05):
                                rev_rate = rospy.Rate(20)
                                tw_rev = Twist(linear=Vector3(-0.10, 0.0, 0.0))
                                for _ in range(10):
                                    if rospy.is_shutdown() or not self._motion_ok(-0.10, 0.0, horizon=0.25, dt=0.05):
                                        break
                                    self.cmd_pub.publish(tw_rev)
                                    rev_rate.sleep()
                                self.cmd_pub.publish(Twist())
                                cur3 = self._pose3()
                                if cur3 is not None:
                                    td = math.hypot(target_c["x"] - cur3[0], target_c["y"] - cur3[1])
                            if (
                                cur3 is not None
                                and td >= 0.22
                                and self.rotation_clear(radius=0.20)[0]
                                and self._cube_clearance(cur3[0], cur3[1], (watch_cube,)) >= 0.24
                            ):
                                self.face(
                                    target_c["x"],
                                    target_c["y"],
                                    trigger=0.20,
                                    tol=0.22,
                                    clearance_nudge=False,
                                )
                                cur3 = self._pose3()
                                if cur3 is not None:
                                    tb = abs(wrap_angle(
                                        math.atan2(target_c["y"] - cur3[1], target_c["x"] - cur3[0]) - cur3[2]
                                    ))
                                    if tb <= 0.32:
                                        return True
                            reason = "too close to target cube (%.2f m) while misaligned" % td
                            break
                if (rospy.Time.now() - t0).to_sec() > timeout:
                    reason = "timeout after %.0f s" % timeout
                    break
                if (self._dwa_failure_duration(rospy.Time.now())
                        >= self.DWA_FAILURE_RECOVERY_DELAY):
                    if dwa_recoveries >= self.MAX_DWA_RECOVERIES:
                        if self._request_stuck_pick(self._cube_hit_ahead()):
                            self.cmd_pub.publish(Twist())
                            reason = (
                                "DWA failed after %d recoveries; picking blocking cube"
                                % dwa_recoveries
                            )
                            break
                        reason = "DWA failed to produce path after %d recoveries" % dwa_recoveries
                        break
                    dwa_recoveries += 1
                    rospy.logwarn(
                        "DWA has failed to produce a path for %.1f s (%d/%d); "
                        "clearing costmaps and moving toward more clearance",
                        self.DWA_FAILURE_RECOVERY_DELAY,
                        dwa_recoveries,
                        self.MAX_DWA_RECOVERIES,
                    )
                    self._cancel_move_base()
                    self._recover_from_dwa_failure(x, y, face_target=True)
                    goal.target_pose.header.stamp = rospy.Time.now()
                    self._reset_dwa_failure_window()
                    self._goto_active = True
                    self.mb.send_goal(goal)
                    no_translate_windows = 0
                    last_pose, last_check_t = self._pose3(), rospy.Time.now()
                    self.win_stats = {"max_lin": 0.0, "max_ang": 0.0}
                    continue
                # Cube guard: verify the planner's live command will not graze any floor cube.
                hit = self._cube_hit_ahead()
                if hit is not None:
                    same_hit = (cube_hit_candidate is not None and
                                math.hypot(hit[0] - cube_hit_candidate[0],
                                           hit[1] - cube_hit_candidate[1]) < 0.08)
                    cube_hit_count = cube_hit_count + 1 if same_hit else 1
                    cube_hit_candidate = hit
                    cur_pose = self._pose3()
                    tgt_cube = (
                        next((c for c in self.cubes if c["id"] == self.target_id), None)
                        if self.target_id and self.target_id != getattr(self, "held_id", None)
                        else None
                    )
                    target_hit = (
                        tgt_cube is not None
                        and math.hypot(hit[0] - tgt_cube["x"], hit[1] - tgt_cube["y"]) < 0.03
                    )
                    imminent = cur_pose is not None and (
                        rect_gap(cur_pose, hit[0], hit[1]) < 0.065 or target_hit
                    )
                    # cmd_vel is a short-lived DWA sample; require two polls unless already very close.
                    if cube_hit_count < 2 and not imminent:
                        continue
                    if imminent:
                        self.cmd_pub.publish(Twist())
                    stuck_contact = (
                        cur_pose is not None
                        and rect_gap(cur_pose, hit[0], hit[1]) <= self.STUCK_CUBE_GAP
                    )
                    if (cube_replans >= self.MAX_UNSTICK or stuck_contact) and \
                            self._request_stuck_pick(hit):
                        self.cmd_pub.publish(Twist())
                        reason = "stuck against cube at (%.2f, %.2f); picking it" % hit
                        break
                    if cube_replans < self.MAX_UNSTICK:
                        cube_replans += 1
                        self._replan_around_cube(hit, goal, imminent=imminent)
                        cube_hit_candidate, cube_hit_count = None, 0
                        no_translate_windows = 0
                        last_pose, last_check_t = self._pose3(), rospy.Time.now()
                        continue
                    reason = "every attempt ran into a cube"
                    break
                cube_hit_candidate, cube_hit_count = None, 0
                # Allow normal DWA turning/replanning time. On the first long stall (or repeated
                # spinning in place without translation), refresh costmaps and move toward clearance.
                now = rospy.Time.now()
                if (now - last_check_t).to_sec() >= self.STALL_WINDOW:
                    cur = self._pose3()
                    if cur and last_pose:
                        moved_win = math.hypot(cur[0] - last_pose[0], cur[1] - last_pose[1])
                        if moved_win < 0.05:
                            no_translate_windows += 1
                        else:
                            no_translate_windows = 0
                    if cur and last_pose and stall_action(
                            last_pose, cur, stall_cleared, min_move=0.05,
                            min_turn=0.30, allow_turn_only=(no_translate_windows < 2)) != "ok":
                        rospy.logwarn(
                            "no progress for %.1f s (robot at (%.2f, %.2f)); window max |v|=%.2f |w|=%.2f",
                            self.STALL_WINDOW, cur[0], cur[1],
                            self.win_stats["max_lin"], self.win_stats["max_ang"])
                        self.stall_report()
                        if self._request_stuck_pick():
                            self.cmd_pub.publish(Twist())
                            reason = "stalled on a cube; picking it to get unstuck"
                            break
                        if not stall_cleared:
                            self._cancel_move_base()
                            self._recover_from_dwa_failure(x, y, face_target=face_first)
                            goal.target_pose.header.stamp = rospy.Time.now()
                            self._reset_dwa_failure_window()
                            self._goto_active = True
                            self.mb.send_goal(goal)
                            stall_cleared = True
                            no_translate_windows = 0
                            last_pose, last_check_t = self._pose3(), rospy.Time.now()
                            self.win_stats = {"max_lin": 0.0, "max_ang": 0.0}
                            continue
                        reason = "stalled: no progress after clearing the costmaps"
                        break
                    self.win_stats = {"max_lin": 0.0, "max_ang": 0.0}
                    last_pose, last_check_t = cur or last_pose, now
                if stop_when and stop_when():
                    self._cancel_move_base()
                    self.interrupted = True
                    return False  # deliberate stop (a cube appeared), not a failure
                if watch_cube:
                    if self.cube_visible(watch_cube):
                        watch_missing_since = None
                    else:
                        now_watch = rospy.Time.now()
                        if watch_missing_since is None:
                            watch_missing_since = now_watch
                        elif (now_watch - watch_missing_since).to_sec() >= 1.0:
                            rospy.logwarn("target cube vanished -> re-plan")
                            self._cancel_move_base()
                            return False
        finally:
            self._goto_active = False
        self._log_goto_failure(x, y, start_xy, reason)
        self._cancel_move_base()
        return False

    # -- stuck recovery: undo the move, try another way ------------------------------------
    def _live_zones(self):
        now = rospy.Time.now().to_sec()
        self.zones = [z for z in self.zones if z["until"] > now]
        return self.zones

    def _add_bad_zone(self, x, y, r=0.08, ttl=20.0):
        """Mark (x, y) as a place to plan around for `ttl` s (cube_layer puts it in the GLOBAL costmap)."""
        self._live_zones()
        self.zones.append({"x": x, "y": y, "r": r, "until": rospy.Time.now().to_sec() + ttl})
        self.zone_pub.publish(String(data=json.dumps(self.zones)))

    def _cube_hit_ahead(self):
        """(x, y) of a cube that the planner's current command would drive the chassis into, or None."""
        pose = self._pose3()
        if pose is None:
            return None
        v, w = self.last_cmd
        transferred = self._transferred_snapshot()
        held = getattr(self, "held_id", None)
        pts_other = [
            (c["x"], c["y"])
            for c in self.cubes
            if c["id"] != self.target_id and c["id"] != held and c["id"] not in transferred
        ]
        # Keep the projection short because move_base may change this velocity
        # sample on its next controller cycle.
        i = motion_hits(pose, v, w, pts_other, horizon=0.45, dt=0.05, margin=0.048)
        if i is not None:
            return pts_other[i]
        if self.target_id is not None and self.target_id != held and self.target_id not in transferred:
            pts_target = [(c["x"], c["y"]) for c in self.cubes if c["id"] == self.target_id]
            j = motion_hits(pose, v, w, pts_target, horizon=0.35, dt=0.05, margin=0.025)
            if j is not None:
                return pts_target[j]
        return None

    def _stuck_cube_candidate(self, hint_xy=None, max_dist=None):
        """Own-side cube that is blocking/stalling the robot and can be picked to free it.

        Prefers the cube the planner was about to hit (`hint_xy`), then a cube
        touching/next to the chassis, then the current target cube sitting just
        ahead (failed final approach). Never picks while already holding a cube.
        Returns the cube dict or None.
        """
        if getattr(self, "held_id", None):
            return None
        pose = self._pose3()
        if pose is None:
            return None
        # The arm fine-aligns by rotating/creeping the base and does not check walls.
        # Close to any arena wall, leave it to the escape/back-out recovery instead.
        arena = self.cfg["arena"]
        wall_clearance = min(
            arena["half_width_x"] - abs(pose[0]),
            arena["depth_per_side"] - abs(pose[1] - self.wall_y),
        )
        if wall_clearance < 0.28:
            return None
        if max_dist is None:
            max_dist = self.STUCK_CUBE_DIST
        transferred = self._transferred_snapshot()
        max_fail = self.cfg["max_grasp_retries"] + 1
        best = None
        for c in self.cubes:
            if c["id"] in transferred or c["id"] == self.held_id:
                continue
            if not on_own_side(c, self.own_side, self.wall_y):
                continue
            if not cube_clear_of_walls(c, self.cfg["arena"], self.cfg["cube_size"],
                                       self.cfg["cube_wall_clearance"]):
                continue
            if self.failures.get(c["id"], 0) >= max_fail:
                continue
            d = math.hypot(c["x"] - pose[0], c["y"] - pose[1])
            if d > max_dist:
                continue
            # Only cubes in front/slightly to the side: the arm cannot reach behind us, and
            # spinning toward a cube beside the chassis would just push it away.
            a, l = to_robot_frame(pose, c["x"], c["y"])
            if a < 0.02 or abs(math.atan2(l, a)) > math.radians(75.0):
                continue
            if hint_xy is not None and math.hypot(c["x"] - hint_xy[0],
                                                  c["y"] - hint_xy[1]) < 0.08:
                rank = (0, d)
            else:
                gap = rect_gap(pose, c["x"], c["y"])
                if gap <= self.STUCK_CUBE_GAP:
                    rank = (1, gap)
                elif c["id"] == self.target_id and a <= max_dist and abs(l) <= 0.26:
                    rank = (2, d)
                else:
                    continue
            if best is None or rank < best[0]:
                best = (rank, c)
        return best[1] if best else None

    def _request_stuck_pick(self, hint_xy=None):
        """Queue picking the cube that is blocking us (handled by run() -> PICK)."""
        c = self._stuck_cube_candidate(hint_xy)
        if c is None:
            return False
        self._pending_pick = c["id"]
        rospy.logwarn(
            "stuck on cube %s (%s) at (%.2f, %.2f): picking it to get free",
            c["id"], c.get("color", "?"), c["x"], c["y"],
        )
        return True

    def _begin_pick_target(self, c):
        """Make cube `c` the arm's target (the pick service reads limo_cup/target_cube)."""
        # A previous failed approach may have dropped a no-go zone on this cube. It is now
        # the target, so that zone must go or move_base keeps refusing to plan around it.
        live = self._live_zones()
        kept = [z for z in live
                if math.hypot(z["x"] - c["x"], z["y"] - c["y"]) > 0.15]
        if len(kept) != len(live):
            self.zones = kept
            self.zone_pub.publish(String(data=json.dumps(kept)))
        if c["id"] != self.target_id:
            self.target_id = c["id"]
            self.target_pub.publish(String(data=c["id"]))
            # Let old non-target marks expire and cube_layer re-mark with the new target free.
            rospy.sleep(0.55)
            self._clear_costmaps()

    def _replan_around_cube(self, cube_xy, goal, imminent=False):
        """Refresh the obstacle layer and retry from the current pose (nudging clear if imminent)."""
        rospy.logwarn(
            "predicted cube conflict at (%.2f, %.2f); refreshing obstacle map and replanning",
            cube_xy[0], cube_xy[1],
        )
        self._cancel_move_base(wait=0.3)
        target = next((c for c in self.cubes if c["id"] == self.target_id), None)
        if target is None or math.hypot(target["x"] - cube_xy[0],
                                        target["y"] - cube_xy[1]) > 0.45:
            self._add_bad_zone(cube_xy[0], cube_xy[1], r=0.045, ttl=12.0)
        cur_pose = self._pose3()
        if imminent or (cur_pose is not None and rect_gap(cur_pose, cube_xy[0], cube_xy[1]) < 0.065):
            self._escape_nudge()
        # Clear stale cells, then wait long enough for cube_layer and avoid_zones to repopulate.
        self._clear_costmaps()
        self._reset_dwa_failure_window()
        self._goto_active = True
        self.mb.send_goal(goal)

    def _motion_ok(self, v, w, horizon=0.6, dt=0.05, cube_margin=0.045):
        """True if driving (v, w) for `horizon` s keeps the chassis off every floor cube (except
        the carried cube), central/outer walls and lethal local-costmap cells."""
        pose = self._pose3()
        if pose is None:
            return False
        transferred = self._transferred_snapshot()
        held = getattr(self, "held_id", None)
        pts = [(c["x"], c["y"]) for c in self.cubes
               if c["id"] not in transferred and c["id"] != held]
        if motion_hits(pose, v, w, pts, horizon, dt, margin=cube_margin) is not None:
            return False
        hx_lim = self.cfg["arena"]["half_width_x"] - 0.04
        y_outer = self.wall_y + self.own_side * (self.cfg["arena"]["depth_per_side"] - 0.04)
        corners = ((0.16, 0.11), (0.16, -0.11), (-0.16, 0.11), (-0.16, -0.11))
        c0, s0 = math.cos(pose[2]), math.sin(pose[2])
        outer_g0 = min(
            min(
                hx_lim - abs(pose[0] + c0 * lx - s0 * ly),
                (y_outer - (pose[1] + s0 * lx + c0 * ly)) * self.own_side,
            )
            for lx, ly in corners
        )
        g0 = wall_gap(pose, self.wall_y, self.own_side)
        for p in predict_poses(pose, v, w, horizon, dt):
            g = wall_gap(p, self.wall_y, self.own_side)
            if g < 0.07 and g < g0 - 0.002:
                return False
            cp_c, cp_s = math.cos(p[2]), math.sin(p[2])
            for lx, ly in corners:
                cx = p[0] + cp_c * lx - cp_s * ly
                cy = p[1] + cp_s * lx + cp_c * ly
                og = min(hx_lim - abs(cx), (y_outer - cy) * self.own_side)
                if og < 0.0 and (outer_g0 >= 0.0 or og < outer_g0 - 0.002):
                    return False
        m = self.lcost
        if m is not None:
            try:
                cp = self._pose_in(m.header.frame_id)
                cost = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
                origin = (m.info.origin.position.x, m.info.origin.position.y)
                if not grid_motion_ok(cost, m.info.resolution, origin, cp, v, w, horizon, dt):
                    return False
            except Exception:
                pass
        return True

    def _clear_enough(self, pose):
        """Room to turn: no lethal cell within 0.28 m, no cube within 0.12 m of the chassis, off the wall."""
        ok, _ = self.rotation_clear(radius=0.28)
        transferred = self._transferred_snapshot()
        pts = [(c["x"], c["y"]) for c in self.cubes
               if c["id"] != self.target_id and c["id"] not in transferred]
        cubes_ok = all(rect_gap(pose, x, y) >= 0.12 for x, y in pts)
        wd = self._wall_dist_now()
        return ok and cubes_ok and (wd is None or wd >= 0.40)

    def back_out(self, why, max_dist=0.60, min_dist=0.20, timeout=8.0):
        """Reverse along our own trail (straight back if the trail is useless) until there is room
        around the robot. Every 50 ms step is checked against cubes, the wall and the costmap, and
        the reverse stops the moment the next step would hit something. Returns metres reversed."""
        self._cancel_move_base(wait=0.3)
        self.cmd_pub.publish(Twist())
        start = self._pose3()
        if start is None:
            return 0.0
        crumbs = self.trail.retrace((start[0], start[1]), max_len=max_dist)
        rospy.logwarn("BACK-OUT (%s): reversing along %d breadcrumb(s) from (%.2f, %.2f)",
                      why, len(crumbs), start[0], start[1])
        rate, t0 = rospy.Rate(20), rospy.Time.now()
        moved, last = 0.0, (start[0], start[1])
        stop_reason = "timeout"
        while not rospy.is_shutdown() and (rospy.Time.now() - t0).to_sec() < timeout:
            pose = self._pose3()
            if pose is None:
                stop_reason = "pose lost"
                break
            moved += math.hypot(pose[0] - last[0], pose[1] - last[1])
            last = (pose[0], pose[1])
            if moved >= max_dist:
                stop_reason = "reversed %.2f m" % max_dist
                break
            if moved >= min_dist and self._clear_enough(pose):
                stop_reason = "clear of obstacles"
                break
            while crumbs and math.hypot(crumbs[0][0] - pose[0], crumbs[0][1] - pose[1]) < 0.08:
                crumbs.pop(0)
            # Aim at the first crumb that is >= 0.10 m away AND behind us: after an earlier back-out
            # the trail also holds the forward run, whose crumbs now lie ahead of the robot.
            tgt = next((c for c in crumbs
                        if math.hypot(c[0] - pose[0], c[1] - pose[1]) >= 0.10
                        and to_robot_frame(pose, c[0], c[1])[0] < -0.02), None)
            if tgt is None:  # no trail left: straight back
                tgt = (pose[0] - 0.4 * math.cos(pose[2]), pose[1] - 0.4 * math.sin(pose[2]))
            v, w = reverse_cmd(pose, tgt)
            if not self._motion_ok(v, w):
                v, w = -0.10, 0.0
                if not self._motion_ok(v, w):
                    stop_reason = "blocked behind (cube / wall / obstacle)"
                    break
            self.cmd_pub.publish(Twist(linear=Vector3(v, 0.0, 0.0), angular=Vector3(0.0, 0.0, w)))
            rate.sleep()
        self.cmd_pub.publish(Twist())
        rospy.loginfo("back-out done: %.2f m, %s", moved, stop_reason)
        return moved

    def _unstick(self, goal, x, y, why, zone=True):
        """Back out, plan around the spot we got stuck at, re-aim, and re-send the same goal."""
        before = self._pose3()
        moved = self.back_out(why)
        if moved < 0.08:  # could not reverse (blocked behind): a cube-aware nudge instead
            self._escape_nudge()
        if zone and before is not None:
            zx = before[0] + 0.25 * math.cos(before[2])
            zy = before[1] + 0.25 * math.sin(before[2])
            tgt = next((c for c in self.cubes if c["id"] == self.target_id), None)
            if tgt is None or math.hypot(tgt["x"] - zx, tgt["y"] - zy) > 0.45:
                self._add_bad_zone(zx, zy)
                rospy.sleep(0.6)  # let the costmap pick it up before the planner runs
        try:
            self.clear_srv()
        except rospy.ServiceException:
            pass
        rospy.sleep(0.2)
        self.face(x, y)
        goal.target_pose.header.stamp = rospy.Time.now()
        self.mb.send_goal(goal)

    def stall_report(self):
        """Log a concise stall summary without blocking the FSM thread."""
        lines = [
            "planner's latest cmd_vel: linear.x %.3f m/s, angular.z %.3f rad/s"
            % self.last_cmd
        ]
        try:
            m = self.lcost
            t = self.tf.lookup_transform(
                m.header.frame_id, self.base_frame, rospy.Time(0), rospy.Duration(0.2)
            )
            q = t.transform.rotation
            pose = (
                t.transform.translation.x,
                t.transform.translation.y,
                euler_from_quaternion([q.x, q.y, q.z, q.w])[2],
            )
            fp = parse_footprint(
                rospy.get_param("move_base/local_costmap/footprint", DEFAULT_FOOTPRINT)
            )
            _, st = render(
                m.data,
                m.info.width,
                m.info.height,
                m.info.resolution,
                (m.info.origin.position.x, m.info.origin.position.y),
                pose,
                fp,
                half=0.35,
                step=0.05,
            )
            lines.append(describe(st))
        except Exception as e:
            lines.append("costmap stats unavailable: %s" % e)
        rospy.logwarn("STALL REPORT: " + " | ".join(lines))

    def _lethal_centroid(self):
        """Return (cx, cy) of lethal cells in robot frame, or None."""
        try:
            m = self.lcost
            t = self.tf.lookup_transform(m.header.frame_id, self.base_frame, rospy.Time(0),
                                         rospy.Duration(0.2))
            q = t.transform.rotation
            pose = (t.transform.translation.x, t.transform.translation.y,
                    euler_from_quaternion([q.x, q.y, q.z, q.w])[2])
            fp = parse_footprint(rospy.get_param("move_base/local_costmap/footprint",
                                                 DEFAULT_FOOTPRINT))
            _, st = render(m.data, m.info.width, m.info.height, m.info.resolution,
                           (m.info.origin.position.x, m.info.origin.position.y), pose, fp,
                           half=0.35, step=0.05)
            pts = st.get("inside_cells_xy") or []
            if not pts:
                return None
            return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
        except Exception:
            return None

    def _escape_nudge(self):
        """Short move toward more clearance when trapped. Cube-, wall- and costmap-aware: returns
        True if a safe move executed, or False if every escape direction was blocked."""
        m = self.lcost
        grid_args = None
        if m is not None:
            try:
                px, py, pyaw = self._pose_in(m.header.frame_id)
                cost = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
                origin = (m.info.origin.position.x, m.info.origin.position.y)
                grid_args = (cost, m.info.resolution, origin, px, py, pyaw)
            except Exception:
                grid_args = None
        c = self._lethal_centroid()
        pose_now = self._pose3()
        wd = self._wall_dist_now()
        vx, wz, nudge_dur, chosen_cm = None, None, 1.1, 0.045
        for cm in (0.045, 0.030):
            vx, wz, nudge_dur = None, None, 1.1
            if grid_args is not None:
                cost, res, origin, px, py, pyaw = grid_args
                for hz in (1.0, 0.7, 0.45, 0.30):
                    cmd = best_escape_twist(
                        cost, res, origin, px, py, pyaw, dur=hz,
                        veto=lambda tv, tw, horizon=hz, margin=cm: not self._motion_ok(
                            tv, tw, horizon=horizon, dt=0.1, cube_margin=margin
                        ),
                    )
                    if cmd is not None:
                        vx, wz = cmd
                        nudge_dur = hz
                        break
            if vx is None:
                cand_v = 0.12 if (c is not None and c[0] <= 0.0) else -0.12
                cand_w = (-0.55 if c[1] > 0.0 else 0.55) if c is not None else 0.0
                for hz in (0.8, 0.5, 0.3):
                    if self._motion_ok(cand_v, cand_w, horizon=hz, dt=0.1, cube_margin=cm):
                        vx, wz, nudge_dur = cand_v, cand_w, hz
                        break
            if pose_now is not None and wd is not None and wd < 0.34:
                sin_wall = -self.own_side * math.sin(pose_now[2])
                # Only force straight reverse when actually facing the wall; drive forward when facing away.
                if sin_wall > 0.65 and self._motion_ok(-0.12, 0.0, horizon=0.6, dt=0.1, cube_margin=cm):
                    vx, wz, nudge_dur = -0.12, 0.0, 0.6
                elif sin_wall < -0.65 and self._motion_ok(0.12, 0.0, horizon=0.6, dt=0.1, cube_margin=cm):
                    vx, wz, nudge_dur = 0.12, 0.0, 0.6
            if vx is not None and self._motion_ok(vx, wz, horizon=nudge_dur, dt=0.1, cube_margin=cm):
                chosen_cm = cm
                break
            vx, wz = None, None
        if vx is None:
            rospy.logwarn("escape nudge: every direction would hit a cube/wall/obstacle - staying put")
            return False
        rospy.logwarn("escape nudge (vx=%.2f, wz=%.2f, margin=%.3f) to clear obstacle band", vx, wz, chosen_cm)
        self._cancel_move_base(wait=0.3)
        tw = Twist(linear=Vector3(vx, 0.0, 0.0), angular=Vector3(0.0, 0.0, wz))
        r = rospy.Rate(10)
        moved = False
        check_hz = min(0.4, nudge_dur)
        for _ in range(max(3, int(round(nudge_dur * 10)))):
            if rospy.is_shutdown():
                break
            if not self._motion_ok(vx, wz, horizon=check_hz, dt=0.1, cube_margin=chosen_cm):
                break
            self.cmd_pub.publish(tw)
            moved = True
            r.sleep()
        self.cmd_pub.publish(Twist())
        return moved

    def _pose_in(self, frame):
        t = self.tf.lookup_transform(
            frame, self.base_frame, rospy.Time(0), rospy.Duration(1.0)
        )
        q = t.transform.rotation
        return (
            t.transform.translation.x,
            t.transform.translation.y,
            euler_from_quaternion([q.x, q.y, q.z, q.w])[2],
        )

    def _near_costmap_obstacle(self, threshold=90, search=0.35):
        """Distance to the nearest high-cost inflation cell around the robot."""
        m = self.lcost
        if m is None:
            return None
        try:
            x, y, _ = self._pose_in(m.header.frame_id)
            cost = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
            origin = (m.info.origin.position.x, m.info.origin.position.y)
            return nearest_blocked(cost, m.info.resolution, origin, x, y,
                                   search=search, thresh=threshold)
        except Exception:
            return None

    def rotation_clear(self, radius=0.22):
        """(ok, nearest) - ok is True if no LETHAL cell (value >= 100) lies within `radius` of
        the robot centre (footprint corners sweep 0.194 m; 0.22 adds half a cell of margin)."""
        m = self.lcost
        if m is None:
            return False, None
        try:
            px, py, _ = self._pose_in(m.header.frame_id)
        except Exception:
            return False, None
        cost = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        origin = (m.info.origin.position.x, m.info.origin.position.y)
        nearest = nearest_blocked(cost, m.info.resolution, origin, px, py, thresh=100)
        ok = clear_circle(cost, m.info.resolution, origin, px, py, radius, thresh=100)
        return ok, nearest

    def face(self, gx, gy, trigger=0.70, tol=0.22, max_s=10.0,
             clearance_nudge=True):
        """Turn in place toward (gx, gy) before handing the goal to DWA.

        A goal almost straight BEHIND the robot makes DWA dither (equal cost to turn either
        way). So when the goal is more than `trigger` rad off our heading and the costmap shows
        room to spin, commit to one direction and rotate above the skid-steer deadband until
        within `tol`. Only runs while no move_base goal is active."""
        pose = self._pose3()
        if pose is None:
            return
        if math.hypot(gx - pose[0], gy - pose[1]) < 0.10:
            return  # already there
        err = wrap_angle(math.atan2(gy - pose[1], gx - pose[0]) - pose[2])
        if abs(err) < trigger:
            return
        # A spin sweeps the chassis corners (0.194 m): never spin on top of a nearby floor cube.
        if self._cube_clearance(pose[0], pose[1]) < 0.24:
            if clearance_nudge:
                self._escape_nudge()
                pose = self._pose3()
                if pose is None:
                    return
                err = wrap_angle(math.atan2(gy - pose[1], gx - pose[0]) - pose[2])
                if abs(err) < trigger:
                    return
            if self._cube_clearance(pose[0], pose[1]) < 0.24:
                rospy.logwarn("cube within 0.24 m: not spinning in place (would push it)")
                return
        wd = self._wall_dist_now()
        if wd is not None and wd < 0.28:
            # chassis corners sweep 0.194 m and the wall face is 2.5 cm from its line: a spin here
            # scrapes the wall (this is what wedged the robot in the logs). Back out first.
            rospy.logwarn("only %.2f m from the wall: backing out before turning", wd)
            self.back_away_from_wall(clear_dist=0.36)
            pose = self._pose3()
            if pose is None:
                return
            err = wrap_angle(math.atan2(gy - pose[1], gx - pose[0]) - pose[2])
            if abs(err) < trigger:
                return
        ok, nearest = self.rotation_clear()
        nudged = False
        near_obstacle = self._near_costmap_obstacle()
        if (
            clearance_nudge
            and (not ok or (nearest is not None and nearest < 0.21))
            and near_obstacle is not None
            and near_obstacle < 0.30
        ):
            # Keep a useful margin from the obstacle/cube inflation band before beginning a
            # goal turn. The nudge checks every short motion against the footprint,
            # cubes and wall, and picks the direction that gains the most clearance.
            rospy.logwarn(
                "near obstacle cost band (%.3f m); moving toward more clearance",
                near_obstacle,
            )
            self._escape_nudge()
            nudged = True
            pose = self._pose3()
            if pose is not None:
                err = wrap_angle(math.atan2(gy - pose[1], gx - pose[0]) - pose[2])
                ok, nearest = self.rotation_clear()
        if not ok:
            # One stale/noisy lethal cell is enough to block the spin; clear the non-static
            # layers once and let cube_layer/virtual_wall repopulate before re-checking.
            self._clear_costmaps()
            ok, nearest = self.rotation_clear()
        if clearance_nudge and not ok and abs(err) > 1.2 and not nudged:
            # A goal well behind us can leave DWA with no valid command when the footprint
            # cannot turn in place. DWA reverse samples are disabled to avoid oscillation
            # during normal tracking, so first make one short, costmap- and cube-checked
            # clearance move, then give the turn another chance from the new pose.
            rospy.logwarn(
                "goal is %.0f deg off our heading (nearest blocked cell %s); "
                "trying a checked escape nudge before DWA",
                math.degrees(err),
                "unknown" if nearest is None else "%.3f m" % nearest,
            )
            self._escape_nudge()
            pose = self._pose3()
            if pose is not None:
                err = wrap_angle(math.atan2(gy - pose[1], gx - pose[0]) - pose[2])
                ok, nearest = self.rotation_clear()
        if not ok:
            rospy.logwarn(
                "goal is %.0f deg off our heading but there is no room to spin in "
                "place (nearest blocked cell %s, needs > 0.22 m) - leaving it to DWA",
                math.degrees(err),
                "unknown" if nearest is None else "%.3f m" % nearest,
            )
            return
        rospy.loginfo(
            "turning in place toward the goal first (%.0f deg off)", math.degrees(err)
        )
        direction = 1.0 if err > 0 else -1.0  # decide once: no left/right dithering
        t0, rate = rospy.Time.now(), rospy.Rate(20)
        while not rospy.is_shutdown() and (rospy.Time.now() - t0).to_sec() < max_s:
            pose = self._pose3()
            if pose is None:
                break
            if self._cube_clearance(pose[0], pose[1]) < 0.24 or not self.rotation_clear(radius=0.20)[0]:
                rospy.logwarn("cube/obstacle entered spin radius during turn - stopping spin")
                break
            err = wrap_angle(math.atan2(gy - pose[1], gx - pose[0]) - pose[2])
            if abs(err) < tol:
                break
            # Keep turns above the skid-steer deadband while capping the rate for better
            # camera visibility and smoother obstacle approach.
            w = direction * min(0.75, max(0.40, 1.2 * abs(err)))
            self.cmd_pub.publish(Twist(angular=Vector3(0.0, 0.0, w)))
            rate.sleep()
        self.cmd_pub.publish(Twist())  # stop before move_base takes over

    def _wall_dist_now(self):
        """Distance (m) from base_link to the wall line, or None if the pose is unknown."""
        pose = self._pose3()
        if pose is None:
            return None
        return (self.wall_y - pose[1]) * (-self.own_side)

    def back_away_from_wall(self, timeout=10.0, clear_dist=None):
        """Move away from the central wall safely according to robot heading and collision checks."""
        if clear_dist is None:
            clear_dist = self.cfg["wall_standoff"] + 0.04
        yaw_wall = math.pi / 2 if self.own_side < 0 else -math.pi / 2
        yaw_away = -yaw_wall
        rate, t0 = rospy.Rate(20), rospy.Time.now()
        while not rospy.is_shutdown() and (rospy.Time.now() - t0).to_sec() < timeout:
            pose = self._pose3()
            if pose is None:
                rate.sleep()
                continue
            dist = (self.wall_y - pose[1]) * (-self.own_side)
            if dist >= clear_dist:
                self.cmd_pub.publish(Twist())
                rospy.loginfo("backed away from wall to %.2f m", dist)
                return True
            sin_wall = -self.own_side * math.sin(pose[2])

            def _best_wall_escape(cands, min_gain, cube_margin):
                best_end = dist + min_gain
                best_cmd = None
                for cv, cw in cands:
                    if not self._motion_ok(cv, cw, horizon=0.35, dt=0.1, cube_margin=cube_margin):
                        continue
                    py_end = predict_poses(pose, cv, cw, 0.35, 0.1)[-1][1]
                    end_dist = (self.wall_y - py_end) * (-self.own_side)
                    if end_dist > best_end:
                        best_end = end_dist
                        best_cmd = (cv, cw)
                return best_cmd

            cmd_vw = None
            if sin_wall >= 0.40 or sin_wall <= -0.40:
                v_dir = -1.0 if sin_wall >= 0.40 else 1.0
                target_yaw = yaw_wall if sin_wall >= 0.40 else yaw_away
                w_cand = max(-0.40, min(0.40, 1.5 * wrap_angle(target_yaw - pose[2])))
                for tv, tw in ((v_dir * 0.12, w_cand), (v_dir * 0.12, 0.0)):
                    if self._motion_ok(tv, tw, horizon=0.35, dt=0.1):
                        cmd_vw = (tv, tw)
                        break
                if cmd_vw is None:
                    curved = (
                        (v_dir * 0.11, 0.45), (v_dir * 0.11, -0.45),
                        (v_dir * 0.10, 0.70), (v_dir * 0.10, -0.70),
                        (v_dir * 0.08, 0.85), (v_dir * 0.08, -0.85),
                    )
                    cmd_vw = _best_wall_escape(curved, min_gain=0.003, cube_margin=0.035)
            else:
                if (
                    dist >= 0.23
                    and self.rotation_clear(radius=0.20)[0]
                    and self._cube_clearance(pose[0], pose[1]) >= 0.24
                ):
                    err_away = wrap_angle(yaw_away - pose[2])
                    err_wall = wrap_angle(yaw_wall - pose[2])
                    turn_err = err_away if abs(err_away) <= abs(err_wall) else err_wall
                    cmd_vw = (0.0, 0.55 if turn_err >= 0 else -0.55)
                else:
                    cmd_vw = _best_wall_escape(
                        ((0.10, 0.55), (0.10, -0.55), (-0.10, 0.55), (-0.10, -0.55)),
                        min_gain=0.004,
                        cube_margin=0.045,
                    )
            if cmd_vw is None:
                self.cmd_pub.publish(Twist())
                if dist >= 0.27:
                    rospy.logwarn(
                        "stopped moving away from wall at %.2f m to avoid obstacle/cube/wall",
                        dist,
                    )
                    return True
                self._escape_nudge()
                wd_after = self._wall_dist_now()
                return bool(wd_after is not None and wd_after >= 0.27)
            self.cmd_pub.publish(
                Twist(
                    linear=Vector3(cmd_vw[0], 0.0, 0.0),
                    angular=Vector3(0.0, 0.0, cmd_vw[1]),
                )
            )
            rate.sleep()
        self.cmd_pub.publish(Twist())
        rospy.logwarn(
            "could not back away from wall to %.2f m after transfer", clear_dist
        )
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
            rospy.logwarn(
                "goal (%.2f, %.2f) FAILED: %s | move_base: %s '%s' | robot moved %.2f m, "
                "turned %s net, %.2f m still to go, now at (%.2f, %.2f) | cmd_vel: "
                "%d msgs, linear.x in [%.2f, %.2f], max |angular.z| %.2f",
                gx,
                gy,
                reason,
                state,
                text,
                moved,
                turned,
                left,
                cur[0],
                cur[1],
                s["n"],
                s["min_lin"],
                s["max_lin"],
                s["max_ang"],
            )
        else:
            rospy.logwarn(
                "goal (%.2f, %.2f) FAILED: %s | move_base: %s '%s' | robot pose unknown",
                gx,
                gy,
                reason,
                state,
                text,
            )

    def _spot_cost(self, x, y):
        """Global costmap cost at (x, y) in 0..100, or 50 if unavailable."""
        gc = self.gcost
        if gc is None:
            return 0
        res = gc.info.resolution
        ci = int((x - gc.info.origin.position.x) / res)
        ri = int((y - gc.info.origin.position.y) / res)
        if 0 <= ri < gc.info.height and 0 <= ci < gc.info.width:
            v = gc.data[ri * gc.info.width + ci]
            return 50 if v < 0 else int(v)
        return 100

    def _pick_clear_pose(self, candidates, rx, ry, check_fn=None, max_cost=None):
        """Pick the cleanest clear, reachable candidate (lowest obstacle cost & best clearance)."""
        transferred = self._transferred_snapshot()
        held = getattr(self, "held_id", None)
        other_pts = [
            (c["x"], c["y"])
            for c in self.cubes
            if c["id"] != self.target_id and c["id"] != held and c["id"] not in transferred
        ]
        scored = []
        seen = set()
        for cx, cy in candidates:
            spot = self.clear_spot((cx, cy), max_cost=max_cost)
            if spot is None:
                continue
            key = (round(spot[0], 2), round(spot[1], 2))
            if key in seen:
                continue
            seen.add(key)
            if check_fn is not None and not check_fn(cx, cy, spot):
                continue
            ok_plan, path_len, pinch_cells = self._plan_metrics(rx, ry, spot[0], spot[1])
            if not ok_plan:
                continue
            cost = self._spot_cost(spot[0], spot[1])
            obs_clr = self._obstacle_clearance(spot[0], spot[1])
            obs_pen = 120.0 * max(0.0, 0.34 - obs_clr)
            # Places we recently got stuck at: pick another spot / another way round.
            zone_pen = 0.0
            for z in self._live_zones():
                if math.hypot(spot[0] - z["x"], spot[1] - z["y"]) < z["r"] + 0.24:
                    zone_pen += 40.0
                elif seg_point_dist((rx, ry), spot, (z["x"], z["y"])) < z["r"] + 0.22:
                    zone_pen += 25.0
            cube_chord_pen = sum(
                35.0 for qx, qy in other_pts if seg_point_dist((rx, ry), spot, (qx, qy)) < 0.24
            )
            scored.append((
                2.0 * cost + obs_pen + 2.2 * path_len + 8.0 * pinch_cells + zone_pen + cube_chord_pen,
                spot,
            ))
        if not scored:
            return None
        scored.sort(key=lambda item: item[0])
        return scored[0][1]

    def _obstacle_clearance(self, x, y):
        """Distance (m) from (x, y) to the nearest own-side obstacle surface."""
        obs_all = self.current_obstacles()
        return min(
            (math.hypot(x - ox, y - oy) - r for ox, oy, r in obs_all),
            default=9.0,
        )

    def _cube_clearance(self, x, y, ignore=()):
        """Distance (m) from (x, y) to the nearest floor cube we must not drive over."""
        transferred = self._transferred_snapshot()
        held = getattr(self, "held_id", None)
        return min(
            (
                math.hypot(x - c["x"], y - c["y"])
                for c in self.cubes
                if c["id"] not in ignore and c["id"] != held and c["id"] not in transferred
            ),
            default=9.0,
        )

    def _escape_to_open_space(self):
        """Drive to a wide-open interior hub to break out of corner/wall traps."""
        rx, ry = self.robot_xy()
        y_mid = self.wall_y + self.own_side * 0.65
        hubs = [(0.0, y_mid), (-0.45, y_mid), (0.45, y_mid), (0.0, self.wall_y + self.own_side * 0.85)]
        spot = self._pick_clear_pose(
            hubs, rx, ry,
            check_fn=lambda _x, _y, s: math.hypot(s[0] - rx, s[1] - ry) >= 0.30,
        )
        if spot is None:
            return False
        rospy.logwarn("escaping trapped pocket toward open hub (%.2f, %.2f)", spot[0], spot[1])
        yaw = math.atan2(spot[1] - ry, spot[0] - rx)
        return self.goto(spot[0], spot[1], yaw, timeout=25.0, reach_dist=0.25)

    def _wait_fresh_cube_frames(self, count=2, timeout=3.0):
        """Block until `count` new `/cubes` frames arrive (proving the camera stream is live)."""
        target_seq = self.cubes_seq + count
        t0 = rospy.Time.now()
        while not rospy.is_shutdown() and self.cubes_seq < target_seq:
            if (rospy.Time.now() - t0).to_sec() >= timeout:
                return False
            rospy.sleep(0.05)
        return self.cubes_seq >= target_seq

    def _initial_scan(self):
        """Full 360-deg camera sweep once camera feed is live so own-side red cubes are cataloged first."""
        if len(self.cubes) >= 6:
            return
        pose0 = self._pose3()
        if pose0 is None:
            return
        wd = self._wall_dist_now()
        if (
            (wd is not None and wd < 0.32)
            or not self.rotation_clear(radius=0.21)[0]
            or self._cube_clearance(pose0[0], pose0[1]) < 0.25
        ):
            return
        self._wait_fresh_cube_frames(count=2, timeout=4.0)
        rate = rospy.Rate(20)
        tw_spin = Twist(angular=Vector3(0.0, 0.0, 1.0))
        total_turned = 0.0
        step_rad = math.radians(55.0)
        next_pause = step_rad
        prev_yaw = pose0[2]
        t0 = rospy.Time.now()
        while not rospy.is_shutdown() and total_turned < 2.0 * math.pi and (rospy.Time.now() - t0).to_sec() < 40.0:
            cur = self._pose3()
            if cur is None:
                break
            if self._cube_clearance(cur[0], cur[1]) < 0.23 or not self.rotation_clear(radius=0.20)[0]:
                break
            dyaw = wrap_angle(cur[2] - prev_yaw)
            prev_yaw = cur[2]
            if dyaw > 0.0:
                total_turned += dyaw
            if total_turned >= next_pause:
                self.cmd_pub.publish(Twist())
                rospy.sleep(0.12)
                self._wait_fresh_cube_frames(count=2, timeout=3.0)
                cur_after = self._pose3()
                if cur_after is not None:
                    prev_yaw = cur_after[2]
                next_pause += step_rad
                continue
            self.cmd_pub.publish(tw_spin)
            rate.sleep()
        self.cmd_pub.publish(Twist())
        self._wait_fresh_cube_frames(count=2, timeout=2.0)
        rospy.loginfo(
            "initial 360 scan complete (%.0f deg): %d own-side cube(s) detected",
            math.degrees(total_turned),
            len(self.cubes),
        )

    # -- main loop -------------------------------------------------------
    def run(self):
        rospy.loginfo("waiting for move_base ...")
        self.mb.wait_for_server()
        t_wait = rospy.Time.now()
        while not rospy.is_shutdown() and (self.map is None or self.gcost is None):
            if (rospy.Time.now() - t_wait).to_sec() > 8.0:
                break
            rospy.sleep(0.2)
        if len(self.cubes) < 6:
            rospy.loginfo("waiting for live camera / cube detector stream ...")
            if not self._wait_fresh_cube_frames(count=3, timeout=55.0):
                rospy.logwarn("live camera stream did not arrive within 55 s; proceeding")
        self._initial_scan()
        state = "SELECT"
        cube = None
        cube_is_held = False
        wall_fails = 0
        nav_failed = False
        stuck_pick_failed = False
        while not rospy.is_shutdown():
            if self._pending_pick:
                pid = self._pending_pick
                self._pending_pick = None
                pc = next((c for c in self.cubes if c["id"] == pid), None)
                if pc is not None and not getattr(self, "held_id", None):
                    xy = self._safe_xy()
                    rx, ry = xy if xy is not None else (pc["x"], pc["y"])
                    rospy.logwarn(
                        "picking blocking cube %s (%s) near (%.2f, %.2f) to get unstuck",
                        pc["id"], pc.get("color", "?"), rx, ry,
                    )
                    self._cancel_move_base()
                    self._begin_pick_target(pc)
                    cube = pc
                    cube_is_held = False
                    nav_failed = False
                    self.nav_fails_here = 0
                    self.stuck_pos = None
                    self._stuck_pick_id = pc["id"]
                    state = "PICK"
                    continue
            if self.explored_at is None:  # stay quiet while idling
                rospy.loginfo("state: %s", state)
            if state == "SELECT":
                cube = self._select_candidate(self.robot_xy(), log_cooldown=True, compute_paths=True)
                new_target = cube["id"] if cube else None
                target_changed = new_target != self.target_id
                self.target_pub.publish(String(data=new_target or ""))
                self.target_id = cube["id"] if cube else None
                if target_changed:
                    # Cube-layer marks are not ray-cleared. Let the previous target cloud
                    # expire, clear stale cells, then wait for non-target cubes to re-mark.
                    rospy.sleep(0.55)
                    self._clear_costmaps()
                if cube is None:
                    state = "EXPLORE"
                else:
                    self.explored_at = None
                    rospy.loginfo(
                        "target %s (%s) at (%.2f, %.2f)",
                        cube["id"],
                        cube["color"],
                        cube["x"],
                        cube["y"],
                    )
                    state = "GOTO_CUBE"

            elif state == "EXPLORE":
                transferred = self._transferred_snapshot()
                uncollected = [
                    c for c in self.cubes
                    if on_own_side(c, self.own_side, self.wall_y)
                    and c["id"] not in transferred
                    and cube_clear_of_walls(
                        c,
                        self.cfg["arena"],
                        self.cfg["cube_size"],
                        self.cfg["cube_wall_clearance"],
                    )
                ]
                if not self.explore_once():
                    if uncollected:
                        max_fail = self.cfg["max_grasp_retries"] + 1
                        active_uncollected = [
                            c for c in uncollected
                            if self.failures.get(c["id"], 0) < max_fail
                        ]
                        now_s = rospy.Time.now().to_sec()
                        if active_uncollected or now_s - self._last_uncollected_reset < 30.0:
                            # Wait out active cooldowns / avoid tight DWA loops on boxed-in cubes.
                            if not self.rotation_clear()[0]:
                                self._escape_nudge()
                            self.patrol_once()
                            state = "SELECT"
                            continue
                        self._last_uncollected_reset = now_s
                        rospy.logwarn(
                            "%d cube(s) still on own side (%s); clearing retry counts and "
                            "repositioning to open area",
                            len(uncollected),
                            ", ".join(c["id"] for c in uncollected),
                        )
                        self.failures.clear()
                        self.cooldown.clear()
                        self._escape_nudge()
                        self._clear_costmaps()
                        if not self._escape_to_open_space():
                            self.patrol_once()
                        rospy.sleep(0.5)
                        state = "SELECT"
                        continue
                    if (self.explore_reached == 0 and not self.score_log
                            and self.explore_retries < 2):
                        # Every goal failed: that is a navigation problem, not a finished
                        # exploration. Clear stale costmap data and the blacklist, retry.
                        self.explore_retries += 1
                        rospy.logerr(
                            "no frontier goal was reached (%d failed) - clearing costmaps "
                            "and retrying (%d/2)",
                            len(self.frontier_blacklist),
                            self.explore_retries,
                        )
                        self._clear_costmaps()
                        self.frontier_blacklist = []
                        state = "SELECT"
                        continue
                    if self.explore_reached == 0 and not self.score_log:
                        # Never quit: keep trying from a clean state every 10 s.
                        rospy.logerr(
                            "NAVIGATION FAILURE: 0 goals reached, so exploration did NOT "
                            "finish. See the 'FAILED' lines above. Retrying in 10 s."
                        )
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
                            rospy.loginfo(
                                "exploration finished: %d goals reached, no frontiers "
                                "left (%d skipped) - switching to patrol for new cubes",
                                self.explore_reached,
                                len(self.frontier_blacklist),
                            )
                            self.explored_at = now
                        elif now - self.explored_at > 60.0:
                            self.frontier_blacklist = []
                            self.explored_at = None
                        self.patrol_once()
                        state = "SELECT"
                        continue
                state = "SELECT"

            elif state == "GOTO_CUBE":
                self._stuck_pick_id = None  # a normal approach is not a stuck-pick attempt
                if cube is None or not self.cube_visible(cube["id"]):
                    rospy.logwarn(
                        "target cube %s is no longer tracked - re-selecting",
                        cube["id"] if cube else "?",
                    )
                    cube = None
                    cube_is_held = False
                    nav_failed = False
                    self.nav_fails_here = 0
                    self.target_id = None
                    self.target_pub.publish(String(data=""))
                    state = "SELECT"
                    continue
                rx, ry = self.robot_xy()
                fail_n = self.failures.get(cube["id"], 0) + self.nav_fail_count.get(cube["id"], 0)
                cands, wall_face_yaw = cube_approach_candidates(
                    cube,
                    (rx, ry),
                    self.cfg["arena"],
                    self.own_side,
                    standoff=self.cfg["cube_standoff"],
                    fail_n=fail_n,
                )
                d_now = math.hypot(cube["x"] - rx, cube["y"] - ry)
                if self._cube_in_pick_range(cube["id"], target_yaw=wall_face_yaw):
                    self.nav_fails_here = 0
                    nav_failed = False
                    state = "PICK"
                    continue
                if (
                    0.22 <= d_now <= 0.38
                    and (
                        wall_face_yaw is None
                        or abs(wrap_angle(math.atan2(cube["y"] - ry, cube["x"] - rx) - wall_face_yaw))
                        <= math.radians(50)
                    )
                    and self.rotation_clear(radius=0.20)[0]
                    and self._cube_clearance(rx, ry, (cube["id"],)) >= 0.24
                ):
                    self.face(
                        cube["x"],
                        cube["y"],
                        trigger=0.15,
                        tol=0.18,
                        clearance_nudge=False,
                    )
                    if self._cube_in_pick_range(cube["id"], target_yaw=wall_face_yaw):
                        self.nav_fails_here = 0
                        nav_failed = False
                        state = "PICK"
                        continue
                spot = self._pick_clear_pose(
                    cands, rx, ry,
                    check_fn=lambda _cx, _cy, s: (
                        0.16 <= math.hypot(cube["x"] - s[0], cube["y"] - s[1]) <= 0.52
                        # Never park the chassis on top of another cube or tight against an obstacle.
                        and self._cube_clearance(s[0], s[1], (cube["id"],)) >= 0.28
                        and self._obstacle_clearance(s[0], s[1]) >= 0.24
                        and (
                            wall_face_yaw is None
                            or abs(wrap_angle(math.atan2(cube["y"] - s[1], cube["x"] - s[0]) - wall_face_yaw))
                            <= math.radians(50)
                        )
                    ),
                )
                if spot is None:
                    spot = self._pick_clear_pose(
                        cands, rx, ry,
                        check_fn=lambda _cx, _cy, s: (
                            0.16 <= math.hypot(cube["x"] - s[0], cube["y"] - s[1]) <= 0.55
                            and self._cube_clearance(s[0], s[1], (cube["id"],)) >= 0.24
                            and self._obstacle_clearance(s[0], s[1]) >= 0.21
                            and (
                                wall_face_yaw is None
                                or abs(wrap_angle(math.atan2(cube["y"] - s[1], cube["x"] - s[0]) - wall_face_yaw))
                                <= math.radians(60)
                            )
                        ),
                        max_cost=65,
                    )
                if spot is None:
                    # Every approach sits in moderate/high cost: pick the lowest-cost safe spot.
                    safe_cands = [
                        p for p in cands
                        if self._cube_clearance(p[0], p[1], (cube["id"],)) >= 0.24
                        and self._obstacle_clearance(p[0], p[1]) >= 0.23
                        and self._spot_cost(p[0], p[1]) < 95
                    ]
                    if not safe_cands:
                        clr = max(
                            (self._cube_clearance(p[0], p[1], (cube["id"],)) for p in cands),
                            default=0.0,
                        )
                        rospy.logwarn(
                            "no safe approach to %s: nearest other cube %.2f m - skipping",
                            cube["id"],
                            clr,
                        )
                        # Treat it like a failed approach so RECOVER nudges/escapes and
                        # eventually penalises this cube instead of retrying it forever.
                        nav_failed = True
                        state = "RECOVER"
                        continue
                    spot = min(
                        safe_cands,
                        key=lambda p: 2.0 * self._spot_cost(p[0], p[1]) + 1.5 * math.hypot(p[0] - rx, p[1] - ry),
                    )
                    rospy.logwarn(
                        "no fully clear approach to %s; using best-effort spot (%.2f, %.2f)",
                        cube["id"],
                        spot[0],
                        spot[1],
                    )
                gx, gy = spot
                yaw = math.atan2(cube["y"] - gy, cube["x"] - gx)
                ok = self.goto(
                    gx,
                    gy,
                    yaw,
                    watch_cube=cube["id"],
                    stop_when=lambda cur=cube: self._has_better_cube(cur),
                    reach_dist=0.13,
                    reach_yaw_tol=0.45,
                    ready_when=lambda cid=cube["id"], ty=wall_face_yaw: self._cube_in_pick_range(
                        cid, target_yaw=ty
                    ),
                )
                if self.interrupted:
                    rospy.loginfo(
                        "preempting %s (%s) for a better-scoring cube",
                        cube["id"],
                        cube["color"],
                    )
                    nav_failed = False
                    state = "SELECT"
                    continue
                if ok:
                    self.nav_fails_here = 0
                if not ok and (cube is None or not self.cube_visible(cube["id"])):
                    rospy.logwarn(
                        "target cube %s vanished while approaching - re-selecting",
                        cube["id"] if cube else "?",
                    )
                    cube = None
                    cube_is_held = False
                    nav_failed = False
                    self.nav_fails_here = 0
                    self.target_id = None
                    self.target_pub.publish(String(data=""))
                    state = "SELECT"
                    continue
                nav_failed = not ok
                state = "PICK" if ok else "RECOVER"

            elif state == "PICK":
                stuck_attempt = cube is not None and self._stuck_pick_id == cube["id"]
                try:
                    ok = self.pick_srv().success
                except rospy.ServiceException:
                    ok = False
                cube_is_held = ok
                if ok and cube:
                    dup_ids = self._nearby_same_color_ids(cube, radius=0.15)
                    self.held_id = cube["id"]
                    with self.transferred_lock:
                        for did in dup_ids:
                            if did != cube["id"]:
                                self.transferred.add(did)
                                self.transferred_absent_since.pop(did, None)
                    self._publish_clean()
                    for did in dup_ids:
                        self.picked_pub.publish(String(data=did))
                    # Wipe gripper lidar hits painted at x=0.24 m during pick and wait for
                    # clean lidar + cube_layer/virtual_wall marks before planning to the wall.
                    self._clear_costmaps()
                if ok:
                    self._stuck_pick_id = None
                else:
                    if stuck_attempt:
                        # The pick was our way out of a blockage; it failed, so RECOVER must
                        # also nudge/back out instead of only counting a grasp failure.
                        stuck_pick_failed = True
                    self._stuck_pick_id = None
                wall_fails = 0
                nav_failed = False
                state = "GOTO_WALL" if ok else "RECOVER"

            elif state == "GOTO_WALL":
                x, y, yaw = wall_transfer_pose(
                    (cube["x"], cube["y"]),
                    self.own_side,
                    self.wall_y,
                    self.cfg["wall_standoff"],
                )
                transferred = self._transferred_snapshot()
                held = getattr(self, "held_id", None)
                other_cubes = [
                    c for c in self.cubes
                    if c["id"] != cube["id"] and c["id"] != held and c["id"] not in transferred
                ]
                now_s = rospy.Time.now().to_sec()
                self.bad_wall_xs = [(bx, t) for bx, t in self.bad_wall_xs if t > now_s]
                bad_active = [bx for bx, _ in self.bad_wall_xs]

                def _can_transfer_here(pose):
                    """True if `pose=(rx, ry, ryaw)` can dock straight to the wall from here."""
                    prx, pry, pryaw = pose
                    wd = (self.wall_y - pry) * (-self.own_side)
                    if not (0.20 <= wd <= 0.62):
                        return False
                    if abs(prx) > self.cfg["arena"]["half_width_x"] - 0.25:
                        return False
                    if any(abs(prx - bx) < 0.16 for bx in bad_active):
                        return False
                    dock_end_y = self.wall_y + self.own_side * 0.22
                    dock_mid_y = self.wall_y + self.own_side * min(wd, 0.30)
                    if (
                        self._obstacle_clearance(prx, pry) < 0.20
                        or self._obstacle_clearance(prx, dock_mid_y) < 0.20
                        or self._obstacle_clearance(prx, dock_end_y) < 0.20
                    ):
                        return False
                    yaw_err = abs(wrap_angle(yaw - pryaw))
                    need_spin = yaw_err > 0.10
                    if need_spin:
                        if wd < 0.30 and yaw_err > 0.20:
                            return False
                        if self._obstacle_clearance(prx, pry) < 0.23:
                            return False
                        if any(math.hypot(prx - c["x"], pry - c["y"]) < 0.23 for c in other_cubes):
                            return False
                    for c in other_cubes:
                        dy_wall = (c["y"] - self.wall_y) * self.own_side
                        if 0.0 < dy_wall < wd + 0.05 and abs(prx - c["x"]) < 0.175:
                            return False
                        if math.hypot(prx - c["x"], pry - c["y"]) < 0.175:
                            return False
                    if self.gcost is not None and self._spot_cost(prx, pry) >= 100:
                        return False
                    return True

                pose_here = self._pose3()
                if pose_here is not None and _can_transfer_here(pose_here):
                    wd_here = (self.wall_y - pose_here[1]) * (-self.own_side)
                    yerr_here = abs(wrap_angle(yaw - pose_here[2]))
                    rospy.loginfo(
                        "already in clear wall lane at (%.2f, %.2f, wd=%.2f m, yerr=%.0f deg) - transferring directly",
                        pose_here[0], pose_here[1], wd_here, math.degrees(yerr_here),
                    )
                    if yerr_here > 0.10 and wd_here >= 0.30:
                        self.face(pose_here[0], self.wall_y, trigger=0.10, tol=0.08, clearance_nudge=False)
                    self.nav_fails_here = 0
                    nav_failed = False
                    state = "TRANSFER"
                    continue

                rx, ry = self.robot_xy()
                if self.gcost is not None and self._spot_cost(rx, ry) >= 95:
                    self._escape_nudge()
                    self._clear_costmaps()
                    rx, ry = self.robot_xy()
                hx = self.cfg["arena"]["half_width_x"] - 0.35
                # Pick a clear, reachable spot along the wall at 0.20 m spacing, preferring the
                # robot's current x and the cube's x first.
                grid_xs = []
                gx_cur = -hx
                while gx_cur <= hx + 1e-6:
                    grid_xs.append(round(gx_cur, 2))
                    gx_cur += 0.20
                grid_xs.sort(key=lambda cx: abs(cx - rx))
                x_cur = round(max(-hx, min(hx, rx)), 2)
                x_pref = round(max(-hx, min(hx, x)), 2)
                xs = [x_cur]
                if abs(x_pref - x_cur) >= 0.05:
                    xs.append(x_pref)
                xs.extend(cx for cx in grid_xs if all(abs(cx - prev) >= 0.05 for prev in xs))
                if wall_fails:
                    shift = wall_fails % len(xs)
                    xs = xs[shift:] + xs[:shift]

                def _lane_blocked(s, c, half_lane):
                    """A floor cube sits between the dock spot and the wall, inside the chassis lane."""
                    between = (c["y"] - self.wall_y) * self.own_side > 0 and \
                        abs(c["y"] - self.wall_y) < abs(s[1] - self.wall_y) + 0.10
                    return between and abs(s[0] - c["x"]) < half_lane

                def _find_wall_spot(cur_rx, cur_ry):
                    dock_mid_y = self.wall_y + self.own_side * 0.26
                    for use_bad in (True, False):
                        bad = bad_active if use_bad else []
                        for clear_corridor in (True, False):
                            found = self._pick_clear_pose(
                                [(cx, y) for cx in xs], cur_rx, cur_ry,
                                check_fn=lambda _cx, _cy, s, cc=clear_corridor, bad=bad: (
                                    abs(s[1] - self.wall_y) >= self.cfg["wall_standoff"] - 0.05
                                    and all(abs(s[0] - bx) >= 0.16 for bx in bad)
                                    and (
                                        (
                                            self._obstacle_clearance(s[0], s[1]) >= 0.33
                                            and self._obstacle_clearance(s[0], dock_mid_y) >= 0.30
                                        )
                                        if cc
                                        else self._obstacle_clearance(s[0], s[1]) >= 0.26
                                    )
                                    and all(
                                        math.hypot(s[0] - c["x"], s[1] - c["y"]) >= (0.36 if cc else 0.28)
                                        # The final creep to the wall drives straight ahead: never
                                        # pick a slot with a floor cube in the chassis lane.
                                        and not _lane_blocked(s, c, 0.28 if cc else 0.20)
                                        for c in other_cubes
                                    )
                                ),
                            )
                            if found is not None:
                                return found
                        if not bad_active:
                            break
                    return None

                spot = _find_wall_spot(rx, ry)
                if spot is None:
                    self._escape_nudge()
                    self._clear_costmaps()
                    rx, ry = self.robot_xy()
                    spot = _find_wall_spot(rx, ry)
                gx, gy = spot if spot is not None else (x, y)
                rospy.loginfo(
                    "wall transfer slot (%.2f, %.2f) from (%.2f, %.2f)%s",
                    gx, gy, rx, ry, "" if spot is not None else " [fallback]",
                )
                # Never start (or retry) a wall approach from inside the wall band: spinning there
                # scrapes the real wall and the planner's start cell is already inflated.
                wd0 = self._wall_dist_now()
                if wd0 is not None and wd0 < 0.38:
                    self.back_away_from_wall(clear_dist=0.46)
                # Require lateral alignment within 0.07 m of the chosen clear slot while allowing
                # up to 0.13 m along-y tolerance before squaring up straight for arm transfer.
                def _wall_docked(tx=gx, ty=gy):
                    p = self._safe_xy()
                    return p is not None and abs(p[0] - tx) <= 0.07 and abs(p[1] - ty) <= 0.13

                ok = self.goto(gx, gy, yaw, ready_when=_wall_docked)
                if ok:
                    rx_now = (self._safe_xy() or (gx, gy))[0]
                    self.face(rx_now, self.wall_y, trigger=0.15, tol=0.10, clearance_nudge=False)
                    self.nav_fails_here = 0
                else:
                    wall_fails += 1
                nav_failed = not ok
                state = "TRANSFER" if ok else "RECOVER"

            elif state == "TRANSFER":
                try:
                    ok = self.transfer_srv().success
                except rospy.ServiceException:
                    ok = False
                if ok:
                    dup_ids = self._nearby_same_color_ids(cube, radius=0.15)
                    cube_is_held = False
                    self.held_id = None
                    self.score_log.append(cube["id"])
                    with self.transferred_lock:
                        for did in dup_ids:
                            self.transferred.add(did)
                            self.transferred_absent_since.pop(did, None)
                    self._publish_clean()
                    for did in dup_ids:
                        self.transferred_pub.publish(String(data=did))
                        self.failures.pop(did, None)
                        self.nav_fail_count.pop(did, None)
                        self.cooldown.pop(did, None)
                    self.cooldown.clear()
                    for k in list(self.nav_fail_count):
                        nxt = self.nav_fail_count[k] - 1
                        if nxt > 0:
                            self.nav_fail_count[k] = nxt
                        else:
                            self.nav_fail_count.pop(k, None)
                    rospy.loginfo(
                        "transferred %s (%d total)", cube["id"], len(self.score_log)
                    )
                    self.back_away_from_wall()
                    if self._clear_costmaps():
                        rospy.loginfo("cleared navigation costmaps after transfer")
                    else:
                        rospy.logwarn("could not refresh costmaps after transfer")
                else:
                    wall_fails += 1
                    # Do not retry the exact same wall slot (e.g. the arm refused to creep because a
                    # floor cube is in the docking lane): blacklist it for a while.
                    xy_fail = self._safe_xy()
                    if xy_fail is not None:
                        self.bad_wall_xs.append((xy_fail[0], rospy.Time.now().to_sec() + 90.0))
                        rospy.logwarn(
                            "transfer failed at wall slot x=%.2f; trying a different slot", xy_fail[0]
                        )
                nav_failed = False
                state = "SELECT" if ok else "RECOVER"

            elif state == "RECOVER":
                recovering_stuck_pick = stuck_pick_failed
                stuck_pick_failed = False
                try:
                    holding = self.holding_srv().success
                except rospy.ServiceException:
                    holding = cube_is_held
                if not holding:
                    self.held_id = None
                try:
                    self.stow_srv()
                except rospy.ServiceException:
                    pass
                self.mb.cancel_all_goals()
                self.mb.wait_for_result(rospy.Duration(0.3))
                cur_xy = self._safe_xy()
                if nav_failed and not holding:
                    sc = self._stuck_cube_candidate()
                    if sc is not None:
                        rospy.logwarn(
                            "navigation failed while cube %s (%s) is blocking; picking it",
                            sc["id"], sc.get("color", "?"),
                        )
                        self._begin_pick_target(sc)
                        cube = sc
                        cube_is_held = False
                        nav_failed = False
                        self.nav_fails_here = 0
                        self.stuck_pos = None
                        self._stuck_pick_id = sc["id"]
                        state = "PICK"
                        continue
                if nav_failed or recovering_stuck_pick:
                    target_xy = None
                    if cube is not None:
                        target_xy = (cube["x"], cube["y"])
                    close_cube = (
                        cur_xy is not None
                        and self._cube_clearance(cur_xy[0], cur_xy[1]) < 0.24
                    )
                    if (
                        recovering_stuck_pick
                        and cur_xy is not None
                        and target_xy is not None
                        and math.hypot(cur_xy[0] - target_xy[0],
                                       cur_xy[1] - target_xy[1]) < 0.30
                    ):
                        close_cube = True
                    if not self.rotation_clear()[0] or close_cube:
                        self._escape_nudge()
                    self._clear_costmaps()
                    cur_xy = self._safe_xy()
                escaped_pocket = False
                if (nav_failed or recovering_stuck_pick) and cur_xy is not None:
                    if self.stuck_pos and math.hypot(cur_xy[0] - self.stuck_pos[0], cur_xy[1] - self.stuck_pos[1]) < 0.35:
                        self.nav_fails_here += 1
                    else:
                        self.nav_fails_here = 1
                        self.stuck_pos = cur_xy
                    if self.nav_fails_here >= 2:
                        escaped_pocket = bool(self._escape_to_open_space())
                        if not escaped_pocket:
                            escaped_pocket = self._escape_nudge()
                        if not escaped_pocket:
                            moved = self.back_out(
                                "recover pocket",
                                max_dist=0.35,
                                min_dist=0.10,
                                timeout=3.5,
                            )
                            escaped_pocket = moved >= 0.08
                        self.nav_fails_here = 0
                        self.stuck_pos = None
                if cube and not holding and self.cube_visible(cube["id"]):
                    if not nav_failed:
                        self.failures[cube["id"]] = self.failures.get(cube["id"], 0) + 1
                    else:
                        n = self.nav_fail_count.get(cube["id"], 0) + 1
                        self.nav_fail_count[cube["id"]] = n
                        # Never abandon a red cube permanently on nav stalls; retry twice with rotated
                        # candidates before a short cooldown, and clear cooldowns after every transfer.
                        if n >= 3:
                            cd = 12.0 if self._cube_points(cube) >= 5 else min(60.0, 20.0 * (n - 2))
                            self.cooldown[cube["id"]] = rospy.Time.now().to_sec() + cd
                nav_failed = False
                cube_is_held = holding
                state = "GOTO_WALL" if holding and cube else "SELECT"


if __name__ == "__main__":
    rospy.init_node("mission_fsm")
    Mission().run()
