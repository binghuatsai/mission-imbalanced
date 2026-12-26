#!/usr/bin/env python3
"""Servo step response on the robot: send angle steps to one servo, poll its position, save a CSV.

  python3 tools/servo_step.py --id 4                    # wrist pitch: +5, -5, +10, -10 deg steps
  python3 tools/servo_step.py --id 5 --steps 5 -5 --duration 0.03

Stop tray_level_node / b4_node first (nothing else may command the arm). The arm goes to the home
pose, then each step is sent with `duration` (0.03 s = what the controller uses) and the position
is read back as fast as the bus allows (~each 10-20 ms) for `hold` seconds.
Writes /tmp/servo_step_<id>.csv: t_cmd, target_pulse, t_read, read_pulse  (t = s since start)
and prints dead time, 10-90 % rise time and overshoot of each step. Send the CSV back: it is used
to set ServoParams.latency / max_speed_deg_s / kv in the simulation.

【中文】伺服階梯響應：讓一顆伺服跳 ±5°、±10°，同時一直讀它的位置，存成 CSV，並印出
「死區時間（送出指令到開始動）」「10–90 % 上升時間」「超越量」。讀位置是一問一答（原廠 SDK 會鎖住
匯流排），所以取樣大約每 10–20 ms 一筆，時間戳取「問」和「答」的中間。要更準可以同時用手機慢動作
（240 fps）從側面拍托盤和量角器對照。
"""
import argparse
import csv
import time

import rclpy
from rclpy.node import Node
from rosidl_runtime_py.set_message import set_message_fields
from ros_robot_controller_msgs.msg import ServoPosition, ServosPosition
from ros_robot_controller_msgs.srv import GetBusServoState

DEG_PER_PULSE = 0.24


class StepTest(Node):
    def __init__(self):
        super().__init__('servo_step')
        self.pub = self.create_publisher(ServosPosition, '/ros_robot_controller/bus_servo/set_position', 1)
        t0 = time.monotonic()
        while self.pub.get_subscription_count() == 0 and time.monotonic() - t0 < 5.0:
            time.sleep(0.05)      # 還沒連上就送，home 指令會漏掉
        self.cli = self.create_client(GetBusServoState, '/ros_robot_controller/bus_servo/get_state')
        if not self.cli.wait_for_service(timeout_sec=5.0):
            raise RuntimeError('get_state service not found: is controller.launch.py running?')

    def send(self, pairs, duration):
        m = ServosPosition()
        m.duration = float(duration)
        m.position = [ServoPosition(id=int(i), position=int(p)) for i, p in pairs]
        self.pub.publish(m)

    def read(self, sid):
        req = GetBusServoState.Request()
        set_message_fields(req, {'cmd': [{'id': sid, 'get_position': 1}]})
        t0 = time.monotonic()
        fut = self.cli.call_async(req)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=0.5)
        t1 = time.monotonic()
        r = fut.result()
        if r is None or not r.state or not len(r.state[0].position):
            return None, 0.5 * (t0 + t1)
        return int(r.state[0].position[0]), 0.5 * (t0 + t1)


def analyse(rows, p0, p1, t_cmd):
    """dead time, 10-90 % rise, overshoot (%) of one step from p0 to p1."""
    d = p1 - p0
    if d == 0:
        return None
    pts = [(t - t_cmd, (p - p0) / d) for _, _, t, p in rows]
    dead = next((t for t, f in pts if f * abs(d) >= 1.0), float('nan'))     # moved by >= 1 pulse
    t10 = next((t for t, f in pts if f >= 0.1), float('nan'))
    t90 = next((t for t, f in pts if f >= 0.9), float('nan'))
    over = max(f for _, f in pts) - 1.0
    final = pts[-1][1]
    return dead, t90 - t10, 100 * over, final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--id', type=int, default=4)
    ap.add_argument('--steps', type=float, nargs='+', default=[5, -5, 10, -10], help='deg, relative to home')
    ap.add_argument('--duration', type=float, default=0.03)
    ap.add_argument('--hold', type=float, default=1.2, help='s to record after each step')
    ap.add_argument('--home', type=int, nargs=5, default=[500, 667, 14, 509, 504])
    args = ap.parse_args()
    assert all(abs(s) <= 15 for s in args.steps), 'keep steps within +-15 deg'

    rclpy.init()
    node = StepTest()
    home = dict(zip([1, 2, 3, 4, 5], args.home))
    print('going home (3 s)...')
    node.send(home.items(), 3.0)
    time.sleep(3.5)
    p_home = home[args.id]
    t_start = time.monotonic()
    rows = []
    prev = p_home
    for s in args.steps:
        target = int(round(p_home - s / DEG_PER_PULSE))      # angle = (500 - pulse) * 0.24
        t_cmd = time.monotonic()
        node.send([(args.id, target)], args.duration)
        step_rows = []
        while time.monotonic() - t_cmd < args.hold:
            p, t = node.read(args.id)
            if p is not None:
                step_rows.append((t_cmd - t_start, target, t - t_start, p))
        rows += step_rows
        res = analyse([(a, b, c + t_start, d) for a, b, c, d in step_rows], prev, target, t_cmd)
        n = len(step_rows)
        if res:
            dead, rise, over, final = res
            print(f'step {s:+5.1f} deg ({prev}->{target}): {n} reads ({n / args.hold:.0f} Hz), '
                  f'dead {1000 * dead:5.0f} ms, rise 10-90 % {1000 * rise:5.0f} ms, '
                  f'overshoot {over:5.1f} %, final {100 * final:5.1f} %')
        prev = target
    node.send(home.items(), 1.5)
    out = f'/tmp/servo_step_{args.id}.csv'
    with open(out, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['t_cmd', 'target_pulse', 't_read', 'read_pulse'])
        w.writerows(rows)
    print(f'saved {out}')
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
