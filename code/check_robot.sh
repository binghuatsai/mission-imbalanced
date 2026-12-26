#!/usr/bin/env bash
# Run ON THE ROBOT (over SSH / NoMachine), with the robot's ROS 2 stack running
# (controller.launch.py or the default start_app_node service).
# Purpose: confirm the topic names / message types that tray_level_node.py assumes.
# Compare the output with the topic names in tray_level_node.py.

echo "== ROS_DISTRO: $ROS_DISTRO"

echo; echo "== Topics matching imu / cmd_vel / servo / joint"
ros2 topic list | grep -Ei "imu|cmd_vel|servo|joint"

echo; echo "== /imu type and rate (5 s)"
ros2 topic info /imu
timeout 5 ros2 topic hz /imu

echo; echo "== One /imu message (robot sitting still on flat floor)"
timeout 5 ros2 topic echo /imu --once

echo; echo "== Servo message definitions"
ros2 interface show servo_controller_msgs/msg/ServosPosition
ros2 interface show servo_controller_msgs/msg/ServoPosition

echo; echo "== Where set_servo_position is defined and which topic arm code publishes to"
grep -rn "def set_servo_position" ~/ros2_ws/src 2>/dev/null | head
grep -rn "create_publisher(ServosPosition" ~/ros2_ws/src 2>/dev/null | head

echo; echo "== Servo state topics (for measuring servo lag later)"
ros2 topic list | grep -Ei "state|position"
