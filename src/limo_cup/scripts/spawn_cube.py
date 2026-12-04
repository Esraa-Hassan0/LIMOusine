#!/usr/bin/env python3
"""SIMULATION ONLY: add or remove a cube while Gazebo is running (cubes may appear mid-run).

    rosrun limo_cup spawn_cube.py red -1.0 -1.5          # colour x y   (name: cube_red_<n>)
    rosrun limo_cup spawn_cube.py blue 0.5 -1.0 my_cube  # optional name
    rosrun limo_cup spawn_cube.py --delete cube_red_1    # remove one

Colours: red, blue, green, yellow (same RGB and size as the cubes in worlds/arena.world).
Cubes named cube_<colour>_<n> are also picked up by sim_cube_oracle.py.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_world import COLORS, static_model, box  # noqa: E402

CUBE_SIZE = 0.03   # keep equal to cube_size in config/arena.yaml


def cube_sdf(name, x, y, color, size=CUBE_SIZE):
    """<sdf> text for one dynamic cube resting on the floor."""
    model = static_model(name, x, y, size / 2, box(size, size, size), COLORS[color],
                         mass=0.015, size_for_inertia=size)
    return '<?xml version="1.0"?><sdf version="1.6">%s</sdf>' % model


def main(argv):
    import rospy
    from gazebo_msgs.srv import DeleteModel, SpawnModel
    from geometry_msgs.msg import Pose

    rospy.init_node("spawn_cube", anonymous=True)
    if argv and argv[0] == "--delete":
        rospy.wait_for_service("/gazebo/delete_model")
        r = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)(argv[1])
        print(r.status_message)
        return 0 if r.success else 1
    if len(argv) < 3 or argv[0] not in COLORS:
        print(__doc__)
        return 2
    color, x, y = argv[0], float(argv[1]), float(argv[2])
    name = argv[3] if len(argv) > 3 else "cube_%s_%d" % (color, int(time.time()) % 100000)
    rospy.wait_for_service("/gazebo/spawn_sdf_model")
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = x, y, CUBE_SIZE / 2 + 0.002
    pose.orientation.w = 1.0
    r = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)(
        name, cube_sdf(name, x, y, color), "", pose, "world")
    print("%s: %s" % (name, r.status_message))
    return 0 if r.success else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        s = cube_sdf("cube_red_1", -1.0, -1.5, "red")
        assert 'name="cube_red_1"' in s and "<mass>0.015</mass>" in s and "<static>false" in s
        assert "<pose>-1.0 -1.5 0.015 0 0 0</pose>" in s
        print("spawn_cube ok")
    else:
        sys.exit(main(sys.argv[1:]))
