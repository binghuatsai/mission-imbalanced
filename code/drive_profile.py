#!/usr/bin/env python3
"""Repeatable straight-line drive for experiments (ROS 2, rclpy).

Publishes a trapezoidal velocity profile on /controller/cmd_vel and, at the same
time, the PLANNED base acceleration on /tray/planned_accel. The acceleration is
published `preview` seconds early, so tray_level_node.py (mode waiter_ff) can
start tilting before the base actually accelerates, hiding servo lag.

Every trial is identical, which you need to compare B0/B1/B2.

Run (on the robot):
  python3 drive_profile.py --ros-args -p distance:=1.0 -p v_max:=0.3 -p a_max:=0.5 \
      -p preview:=0.1 -p go_and_return:=true
"""
import math

from geometry_msgs.msg import Twist, Vector3Stamped
from rclpy.node import Node

from ros_util import run_node


def trapezoid(distance, v_max, a_max):
    """Return (t_acc, t_cruise, v_peak) for a rest-to-rest move."""
    if distance <= v_max ** 2 / a_max:          # triangle profile
        v_peak = math.sqrt(distance * a_max)
        return v_peak / a_max, 0.0, v_peak
    t_acc = v_max / a_max
    return t_acc, (distance - v_max * t_acc) / v_max, v_max


class DriveProfile(Node):
    def __init__(self):
        super().__init__('drive_profile')
        p = self.declare_parameter
        self.cmd_topic = p('cmd_vel_topic', '/controller/cmd_vel').value
        distance = p('distance', 1.0).value          # m
        v_max = p('v_max', 0.3).value                # m/s (wiki: keep |v| <= 0.6)
        self.a_max = p('a_max', 0.5).value           # m/s^2
        self.axis = p('axis', 'x').value             # 'x' forward, 'y' strafe (mecanum)
        self.preview = p('preview', 0.1).value       # s
        self.pause = p('pause', 2.0).value           # s, still time before/between moves
        go_and_return = p('go_and_return', False).value
        self.rate = p('rate_hz', 50.0).value

        self.t_acc, self.t_cruise, self.v_peak = trapezoid(distance, v_max, self.a_max)
        self.t_move = 2 * self.t_acc + self.t_cruise
        # segments: (start_time, direction)
        self.segments = [(self.pause, +1.0)]
        if go_and_return:
            self.segments.append((2 * self.pause + self.t_move, -1.0))
        self.t_end = self.segments[-1][0] + self.t_move + self.pause

        self.cmd_pub = self.create_publisher(Twist, self.cmd_topic, 1)
        self.acc_pub = self.create_publisher(Vector3Stamped, '/tray/planned_accel', 10)
        self.t0 = self.now()
        self.done = False
        self.create_timer(1.0 / self.rate, self.on_timer)
        self.get_logger().info(
            f'v_peak={self.v_peak:.2f} m/s, t_acc={self.t_acc:.2f} s, '
            f't_cruise={self.t_cruise:.2f} s, total={self.t_end:.1f} s')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def profile(self, t):
        """(velocity, acceleration) at time t since node start."""
        for start, sign in self.segments:
            tau = t - start
            if 0.0 <= tau < self.t_move:
                if tau < self.t_acc:
                    return sign * self.a_max * tau, sign * self.a_max
                if tau < self.t_acc + self.t_cruise:
                    return sign * self.v_peak, 0.0
                return sign * self.a_max * (self.t_move - tau), -sign * self.a_max
        return 0.0, 0.0

    def publish(self, v, a_ahead):
        tw = Twist()
        acc = Vector3Stamped()
        acc.header.stamp = self.get_clock().now().to_msg()
        acc.header.frame_id = 'base_footprint'
        if self.axis == 'y':
            tw.linear.y, acc.vector.y = v, a_ahead
        else:
            tw.linear.x, acc.vector.x = v, a_ahead
        self.cmd_pub.publish(tw)
        self.acc_pub.publish(acc)

    def on_timer(self):
        t = self.now() - self.t0
        if t >= self.t_end:
            self.stop()
            return
        v, _ = self.profile(t)
        _, a_ahead = self.profile(t + self.preview)
        self.publish(v, a_ahead)

    def stop(self):
        if not self.done:
            self.done = True
            for _ in range(5):
                self.publish(0.0, 0.0)
            self.get_logger().info('done')
            raise SystemExit


def main():
    run_node(DriveProfile, cleanup=lambda n: n.publish(0.0, 0.0))


if __name__ == '__main__':
    main()
