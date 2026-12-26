#!/usr/bin/env python3
"""Dead-man switch for the base: if whoever drives goes silent while the car moves, send a stop.

  python3 cmd_vel_guard.py            # own window, leave it running during every driving test

【中文導讀】
原廠底盤沒有 cmd_vel 逾時：開車的程式當掉、被 kill，車子會照最後的速度一直走。
這個獨立的小程式聽 /controller/cmd_vel：最後一筆不是 0、而且 timeout 秒沒有新的 → 送停車指令。
我們的程式（b4_node、drive_profile）每 20 ms 送一次，正常時它什麼都不做。
"""
from geometry_msgs.msg import Twist
from rclpy.node import Node

from ros_util import run_node


class Guard(Node):
    def __init__(self):
        super().__init__('cmd_vel_guard')
        self.timeout = float(self.declare_parameter('timeout', 0.3).value)
        topic = self.declare_parameter('cmd_vel_topic', '/controller/cmd_vel').value
        self.moving, self.t_last = False, None
        self.pub = self.create_publisher(Twist, topic, 1)
        self.create_subscription(Twist, topic, self.on_cmd, 10)
        self.create_timer(0.05, self.check)
        self.get_logger().info(f'guarding {topic}: stop after {self.timeout} s of silence')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_cmd(self, m):
        # 自己送的停車指令也會收到（速度 0）→ moving 變 False，就不會再送
        self.moving = any(abs(v) > 1e-6 for v in (m.linear.x, m.linear.y, m.angular.z))
        self.t_last = self.now()

    def check(self):
        if self.moving and self.now() - self.t_last > self.timeout:
            self.get_logger().error('cmd_vel went silent while moving: STOP')
            self.pub.publish(Twist())


def main():
    run_node(Guard, cleanup=lambda n: n.pub.publish(Twist()) if n.moving else None)


if __name__ == '__main__':
    main()
