#!/usr/bin/env python3
"""Wheel-odometry + IMU fusion (heading), no extra dependencies.

Why: a skid-steer robot's wheel odometry gets its YAW badly wrong whenever it turns (the wheels
slip sideways), and gmapping's particle filter is only as good as its odometry prior. The IMU
gyro gives a much better short-term yaw rate. Wheel odometry still gives good forward distance.

Filter (YawFuser):
  * yaw is propagated with the gyro rate minus an estimated gyro bias;
  * the bias is re-estimated whenever the robot is stationary (wheel speed ~0, odom yaw rate ~0);
  * while driving straight (no slip) yaw is pulled slowly toward the wheel-odometry yaw
    (time constant `tau`), which bounds long-term gyro drift; during turns the pull is off.
Position = integral of the wheel forward speed along the FUSED yaw.

Output: nav_msgs/Odometry on /limo_cup/odom_fused. TF is only published when ~publish_tf is true
(then the driver / Gazebo must NOT publish odom->base_link, or the two fight). gmapping and
move_base read TF, so in simulation leave it off unless the Gazebo drive plugin's TF is disabled
(publishOdomTF=false); on the real robot disable the driver's TF and enable this one.

The IMU topic is auto-discovered (first sensor_msgs/Imu publisher) unless ~imu_topic is set.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nav_utils import wrap_angle  # noqa: E402


class YawFuser:
    def __init__(self, tau=20.0, still_v=0.01, still_w=0.02, bias_gain=0.02):
        self.tau, self.still_v, self.still_w, self.bias_gain = tau, still_v, still_w, bias_gain
        self.yaw = None
        self.bias = 0.0
        self.x = self.y = 0.0
        self.odom_yaw0 = None

    def update(self, dt, gyro_z, wheel_v, odom_yaw, odom_w):
        """dt s, gyro_z rad/s (IMU), wheel_v m/s forward (odom twist), odom_yaw rad (odom pose),
        odom_w rad/s (odom twist). Returns (x, y, yaw)."""
        if self.yaw is None:
            self.yaw = odom_yaw
        if dt <= 0.0 or dt > 1.0:          # first sample / clock jump
            return self.x, self.y, self.yaw
        if abs(wheel_v) < self.still_v and abs(odom_w) < self.still_w:
            self.bias += self.bias_gain * ((gyro_z - self.bias) )     # learn the gyro offset
            w = 0.0
        else:
            w = gyro_z - self.bias
        self.yaw = wrap_angle(self.yaw + w * dt)
        if abs(odom_w) < self.still_w and abs(w) < 0.05:               # straight: no slip
            self.yaw = wrap_angle(self.yaw + (dt / self.tau) * wrap_angle(odom_yaw - self.yaw))
        self.x += wheel_v * math.cos(self.yaw) * dt
        self.y += wheel_v * math.sin(self.yaw) * dt
        return self.x, self.y, self.yaw


def apply_init(x, y, yaw, init):
    """Shift/rotate a pose that starts at (0,0,0) so that it starts at init=(x0,y0,yaw0)."""
    ix, iy, iyaw = init
    c, s = math.cos(iyaw), math.sin(iyaw)
    return ix + c * x - s * y, iy + s * x + c * y, wrap_angle(yaw + iyaw)


def _self_test():
    # 1) gyro bias is learned while still, then does not make the heading drift
    f = YawFuser()
    for _ in range(400):
        f.update(0.02, 0.05, 0.0, 0.0, 0.0)           # stationary, gyro reads +0.05 rad/s offset
    assert abs(f.bias - 0.05) < 0.01, f.bias
    y0 = f.yaw
    for _ in range(100):
        f.update(0.02, 0.05, 0.0, 0.0, 0.0)
    assert abs(wrap_angle(f.yaw - y0)) < 1e-6          # no drift while still
    # 2) a true 90 deg turn at 0.5 rad/s: the gyro is right, the slipping wheel odom says 40 deg
    f = YawFuser()
    f.update(0.02, 0.0, 0.0, 0.0, 0.0)
    t = 0.0
    while t < math.pi / 2 / 0.5:
        f.update(0.02, 0.5, 0.0, math.radians(40) * t / 3.14, 0.4)
        t += 0.02
    assert abs(f.yaw - math.pi / 2) < 0.06, f.yaw      # fused ~ gyro, not wheel odom
    # 3) driving straight east for 2 m at 0.2 m/s: position integrates along the fused yaw
    f = YawFuser()
    f.update(0.02, 0.0, 0.0, 0.0, 0.0)
    for _ in range(500):
        x, y, yaw = f.update(0.02, 0.0, 0.2, 0.0, 0.0)
    assert abs(x - 2.0) < 0.05 and abs(y) < 0.05, (x, y)
    # 4) straight-line drift of a biased gyro is bounded by the pull toward wheel yaw
    f = YawFuser()
    f.update(0.02, 0.0, 0.0, 0.0, 0.0)
    for _ in range(3000):                               # 60 s driving, gyro bias 0.02 rad/s unknown
        f.update(0.02, 0.02, 0.2, 0.0, 0.0)
    assert abs(f.yaw) < 0.45, f.yaw                     # unbounded drift would be 1.2 rad
    # 5) clock jump / first sample are ignored
    f = YawFuser()
    assert f.update(5.0, 1.0, 0.0, 0.3, 0.0)[2] == 0.3
    print("odom_fusion ok")


def main():
    import rospy
    import tf2_ros
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from tf.transformations import euler_from_quaternion, quaternion_from_euler

    rospy.init_node("odom_fusion")
    odom_topic = rospy.get_param("~odom_topic", "odom")
    imu_topic = rospy.get_param("~imu_topic", "")
    publish_tf = rospy.get_param("~publish_tf", False)
    init = (rospy.get_param("~init_x", 0.0), rospy.get_param("~init_y", 0.0),
            rospy.get_param("~init_yaw", 0.0))   # START pose in the arena (real robot)
    truth_model = rospy.get_param("~truth_model", "")   # SIMULATION ONLY: Gazebo model name, e.g. limo
    truth = None
    if truth_model:
        try:
            from gazebo_msgs.srv import GetModelState
            truth = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
        except ImportError:
            rospy.logwarn("odom_fusion: gazebo_msgs missing, truth_model ignored")
    fuser = YawFuser(tau=rospy.get_param("~tau", 20.0))
    pub = rospy.Publisher("limo_cup/odom_fused", Odometry, queue_size=10)
    br = tf2_ros.TransformBroadcaster() if publish_tf else None
    state = {"gyro": None, "t": None, "imu_t": None, "n": 0}

    if not imu_topic:                                   # auto-discover
        rospy.loginfo("odom_fusion: looking for a sensor_msgs/Imu topic ...")
        while not rospy.is_shutdown() and not imu_topic:
            # only this robot's namespace, so r1 never picks up /r2/limo/imu
            for name, typ in rospy.get_published_topics(rospy.get_namespace()):
                if typ == "sensor_msgs/Imu":
                    imu_topic = name
                    break
            else:
                rospy.sleep(1.0)
    rospy.loginfo("odom_fusion: odom=%s imu=%s publish_tf=%s", odom_topic, imu_topic, publish_tf)

    def imu_cb(m):
        state["gyro"] = m.angular_velocity.z
        state["imu_t"] = rospy.Time.now().to_sec()

    def odom_cb(m):
        t = m.header.stamp.to_sec()
        q = m.pose.pose.orientation
        oyaw = euler_from_quaternion([q.x, q.y, q.z, q.w])[2]
        # no IMU data for >0.5 s: fall back to the wheel yaw rate so we never output garbage
        have_imu = state["imu_t"] is not None and rospy.Time.now().to_sec() - state["imu_t"] < 0.5
        gz = state["gyro"] if have_imu else m.twist.twist.angular.z
        dt = 0.0 if state["t"] is None else t - state["t"]
        state["t"] = t
        x, y, yaw = fuser.update(dt, gz, m.twist.twist.linear.x, oyaw, m.twist.twist.angular.z)
        x, y, yaw = apply_init(x, y, yaw, init)
        o = Odometry()
        o.header, o.child_frame_id = m.header, m.child_frame_id
        o.pose.pose.position.x, o.pose.pose.position.y = x, y
        qq = quaternion_from_euler(0, 0, yaw)
        o.pose.pose.orientation.x, o.pose.pose.orientation.y = qq[0], qq[1]
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = qq[2], qq[3]
        o.twist = m.twist
        pub.publish(o)
        state["n"] += 1
        if state["n"] % 200 == 1 and truth is not None:
            # Which yaw is closer to the truth? (errors are angles, wrapped to +-180 deg)
            try:
                tq = truth(truth_model, "world").pose.orientation
                tyaw = euler_from_quaternion([tq.x, tq.y, tq.z, tq.w])[2]
                rospy.loginfo("TRUTH yaw %.1f deg | fused error %+.1f deg | wheel-odom error %+.1f deg",
                              math.degrees(tyaw), math.degrees(wrap_angle(yaw - tyaw)),
                              math.degrees(wrap_angle(oyaw - tyaw)))
            except Exception as e:
                rospy.logwarn_throttle(10, "truth query failed: %s", e)
        if state["n"] % 200 == 1:
            rospy.loginfo("fused yaw %.1f deg (wheel odom %.1f deg), gyro bias %.4f rad/s%s",
                          math.degrees(yaw), math.degrees(oyaw), fuser.bias,
                          "" if have_imu else "  [NO IMU - using wheel rate]")
        if br is not None:
            tr = TransformStamped()
            tr.header, tr.child_frame_id = m.header, m.child_frame_id
            tr.transform.translation.x, tr.transform.translation.y = x, y
            tr.transform.rotation = o.pose.pose.orientation
            br.sendTransform(tr)

    rospy.Subscriber(imu_topic, Imu, imu_cb, queue_size=50)
    rospy.Subscriber(odom_topic, Odometry, odom_cb, queue_size=50)
    rospy.spin()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        _self_test()
    else:
        main()
