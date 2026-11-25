#!/usr/bin/env python3
"""Arm/gripper interface (STUB - to be implemented by the manipulation owner).

Exposes the services the mission FSM relies on:
  /limo_cup/arm/pick      (std_srvs/Trigger)  grasp the cube in front of the robot
  /limo_cup/arm/transfer  (std_srvs/Trigger)  lift over the wall and release
  /limo_cup/arm/stow      (std_srvs/Trigger)  safe travel pose (keeps arm inside chassis envelope)

Replace the bodies with real joint/IK commands for the LIMO arm
(or the sim arm). Return success=False on a failed grasp so the FSM can
retry or blacklist the cube.

Suggested implementation order: stow -> pick (fixed pose in front of robot,
robot aligns using the detector) -> transfer (raise, extend past the wall,
open gripper) -> grasp verification (gripper width / effort).
"""
import rospy
from std_srvs.srv import Trigger, TriggerResponse


class ArmController:
    def __init__(self):
        rospy.Service("/limo_cup/arm/pick", Trigger, self.pick)
        rospy.Service("/limo_cup/arm/transfer", Trigger, self.transfer)
        rospy.Service("/limo_cup/arm/stow", Trigger, self.stow)
        self.simulate_only = rospy.get_param("~simulate_only", True)

    def pick(self, _req):
        rospy.loginfo("[arm] pick (stub)")
        rospy.sleep(1.0)
        return TriggerResponse(success=True, message="stub: grasp ok")

    def transfer(self, _req):
        rospy.loginfo("[arm] transfer over wall (stub)")
        rospy.sleep(1.0)
        return TriggerResponse(success=True, message="stub: released")

    def stow(self, _req):
        rospy.loginfo("[arm] stow (stub)")
        return TriggerResponse(success=True, message="stub: stowed")


if __name__ == "__main__":
    rospy.init_node("arm_controller")
    ArmController()
    rospy.spin()
