#!/usr/bin/env python3
"""cube_grab_demo.py — autonomous demo: pick the nearest cube and transfer it.

Calls the arm services sequentially.  Repeats for each cube the oracle sees,
pausing between cycles so the user can watch the motion in Gazebo.
"""
import json
import rospy
from std_msgs.msg import String
from std_srvs.srv import Trigger


class CubeGrabDemo:
    def __init__(self):
        self.cubes = []
        self.done  = set()
        rospy.Subscriber("/limo_cup/cubes", String, self._cubes_cb, queue_size=1)

        rospy.loginfo("[demo] Waiting 6 s for arm + controllers to init …")
        rospy.sleep(6.0)

        self.pick_srv     = rospy.ServiceProxy("/limo_cup/arm/pick",     Trigger)
        self.transfer_srv = rospy.ServiceProxy("/limo_cup/arm/transfer", Trigger)
        self.stow_srv     = rospy.ServiceProxy("/limo_cup/arm/stow",     Trigger)

        rospy.loginfo("[demo] Starting grab loop")
        self.run()

    def _cubes_cb(self, msg):
        self.cubes = json.loads(msg.data)

    def run(self):
        rate = rospy.Rate(0.5)   # check every 2 s
        while not rospy.is_shutdown():
            for cube in self.cubes:
                cid = cube.get("id", "?")
                if cid in self.done:
                    continue
                rospy.loginfo("[demo] ── Grabbing cube %s at (%.2f, %.2f) ──",
                              cid, cube.get("x", 0), cube.get("y", 0))
                # stow first (safety)
                self.stow_srv()
                rospy.sleep(0.5)
                # pick
                res = self.pick_srv()
                if not res.success:
                    rospy.logwarn("[demo] pick failed: %s — skipping", res.message)
                    self.done.add(cid)
                    continue
                rospy.sleep(1.0)
                # transfer
                res = self.transfer_srv()
                if res.success:
                    rospy.loginfo("[demo] cube %s transferred ✓", cid)
                else:
                    rospy.logwarn("[demo] transfer failed: %s", res.message)
                self.done.add(cid)
                rospy.sleep(2.0)   # pause between cubes
            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("cube_grab_demo")
    CubeGrabDemo()
