cmake_minimum_required(VERSION 3.0.2)
project(limo_cup)

find_package(catkin REQUIRED COMPONENTS
  rospy std_msgs std_srvs geometry_msgs sensor_msgs nav_msgs
  move_base_msgs rosgraph_msgs actionlib tf2_ros tf2_geometry_msgs cv_bridge
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/gen_world.py
  scripts/cube_detector.py
  scripts/cube_selector.py
  scripts/frontier.py
  scripts/map_obstacles.py
  scripts/odom_fusion.py
  scripts/cube_layer.py
  scripts/spawn_cube.py
  scripts/spawn_obstacle.py
  scripts/nav_utils.py
  scripts/sim_cube_oracle.py
  scripts/costmap_probe.py
  scripts/virtual_wall.py
  scripts/scan_self_filter.py
  scripts/diag_blocked.py
  scripts/arm_controller.py
  scripts/controller_spawner.py
  scripts/arm_kinematics.py
  scripts/arm_demo.py
  scripts/mission_fsm.py
  scripts/robot_cfg.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch worlds config urdf meshes
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
