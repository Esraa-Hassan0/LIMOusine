#!/usr/bin/env python3
"""SIMULATION demo for arm_test.launch: spawn a cube in front of the robot, then run
pick -> transfer through the same services the mission FSM uses, and report the result."""
import json
import math
import subprocess

import rospy
from std_msgs.msg import String
from std_srvs.srv import Trigger


def main():
    rospy.init_node("arm_demo")
    here = __file__.rsplit("/", 1)[0]
    rospy.wait_for_service("/limo_cup/arm/pick", timeout=180)
    rospy.sleep(2.0)
    # cube 0.25 m ahead of base_link (robot spawns at (0,-0.40) facing +x; arm shoulder is 0.03 ahead)
    subprocess.call(["rosrun", "limo_cup", "spawn_cube.py", "red", "0.25", "-0.40", "cube_red_1"])
    # the oracle only lists cube_* names: wait for it to see the cube
    cube = None
    while not rospy.is_shutdown() and cube is None:
        msg = rospy.wait_for_message("/limo_cup/cubes", String, timeout=30)
        cube = next((c for c in json.loads(msg.data) if c["id"] == "cube_red_1"), None)
        rospy.sleep(0.5)
    pub = rospy.Publisher("/limo_cup/target_cube", String, queue_size=1, latch=True)
    pub.publish(String(data=cube["id"]))
    rospy.sleep(1.0)
    rospy.loginfo("DEMO: picking %s at (%.2f, %.2f)", cube["id"], cube["x"], cube["y"])
    r = rospy.ServiceProxy("/limo_cup/arm/pick", Trigger)()
    rospy.loginfo("DEMO pick:     success=%s  %s", r.success, r.message)
    if not r.success:
        return
    r = rospy.ServiceProxy("/limo_cup/arm/transfer", Trigger)()
    rospy.loginfo("DEMO transfer: success=%s  %s", r.success, r.message)


if __name__ == "__main__":
    main()
