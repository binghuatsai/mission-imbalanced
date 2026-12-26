"""Check that the refactored tray_level_node.py (+ tray_control.py) behaves exactly like the
original node, by replaying the real IMU log of tray_test1 through both with a fake rclpy.

  uv run python scripts/check_shared_controller.py [path/to/original_node.py]
  (default: reference/tray_level_node_2026-11-27.py)

Also compares with what the robot itself published during the test (tray_tilt_*.csv).

【中文】確認「把計算拆到 tray_control.py」沒有改變任何行為：
  用一個假的 rclpy（只記錄發布了什麼），把 tray_test1 的真實 IMU 紀錄依時間順序餵給
  原本的 node 和新的 node，比較兩邊發布的每一則訊息是否完全相同；
  再和那天機器人實際發布的 /tray/tilt_* 比較。
"""
import csv
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CODE = ROOT / 'code'
CSV = ROOT / 'results' / 'tray_test1_csv'
CALIB = ROOT / 'robot_files' / 'imu_level_calib.json'


# ------------------------------------------------------------------ fake ROS
class Clock:
    t = 0.0

    def now(self):
        return types.SimpleNamespace(nanoseconds=int(round(Clock.t * 1e9)),
                                     to_msg=lambda: None)


class Pub:
    def __init__(self, topic, sink):
        self.topic, self.sink = topic, sink

    def publish(self, msg):
        self.sink.append((Clock.t, self.topic, msg))

    def get_subscription_count(self):
        return 1


class Logger:
    def info(self, m): pass
    def warn(self, m): pass
    warning = warn
    def error(self, m): print('ERROR', m)


def make_fake_ros(overrides, sink):
    class Node:
        def __init__(self, name):
            self.timers, self.subs = [], {}

        def declare_parameter(self, name, default):
            return types.SimpleNamespace(value=overrides.get(name, default))

        def get_logger(self):
            return Logger()

        def get_clock(self):
            return Clock()

        def create_subscription(self, typ, topic, cb, qos):
            self.subs[topic] = cb

        def create_publisher(self, typ, topic, qos):
            return Pub(topic, sink)

        def create_timer(self, period, cb):
            self.timers.append((period, cb))

    def ns(**kw):
        return types.SimpleNamespace(**kw)

    class Vector3Stamped:
        def __init__(self):
            self.header = ns(stamp=None, frame_id='')
            self.vector = ns(x=0.0, y=0.0, z=0.0)

    class ServoPosition:
        def __init__(self, id=0, position=0):
            self.id, self.position = id, position

    class ServosPosition:
        def __init__(self):
            self.duration, self.position = 0.0, []

    mods = {
        'rclpy': ns(init=lambda: None, spin=None, ok=lambda: True, try_shutdown=lambda: None),
        'rclpy.node': ns(Node=Node),
        'rclpy.executors': ns(ExternalShutdownException=Exception),
        'rclpy.qos': ns(qos_profile_sensor_data=None),
        'geometry_msgs': ns(), 'geometry_msgs.msg': ns(Vector3Stamped=Vector3Stamped, PointStamped=object),
        'sensor_msgs': ns(), 'sensor_msgs.msg': ns(Imu=object),
        'ros_robot_controller_msgs': ns(),
        'ros_robot_controller_msgs.msg': ns(ServoPosition=ServoPosition, ServosPosition=ServosPosition),
    }
    for k, v in mods.items():
        sys.modules[k] = v


def load_node(path, overrides, sink, tag):
    make_fake_ros(overrides, sink)
    sys.path.insert(0, str(CODE))                  # tray_control.py
    spec = importlib.util.spec_from_file_location(f'node_{tag}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_csv(name):
    with open(CSV / name) as fh:
        r = csv.reader(fh)
        next(r)
        return np.array([[float(x) for x in row] for row in r])


def replay(node_path, tag, imu, overrides):
    sink = []
    mod = load_node(node_path, overrides, sink, tag)
    Clock.t = imu[0, 0]
    node = mod.TrayLevelNode()
    on_imu = node.subs['/imu_corrected']
    period, on_timer = node.timers[0]
    t_next = imu[0, 0] + period
    for row in imu:
        while t_next <= row[0]:
            Clock.t = t_next
            on_timer()
            t_next += period
        Clock.t = row[0]
        msg = types.SimpleNamespace(linear_acceleration=types.SimpleNamespace(x=row[1], y=row[2], z=row[3]),
                                    angular_velocity=types.SimpleNamespace(x=row[4], y=row[5], z=row[6]))
        on_imu(msg)
    out = {}
    for t, topic, msg in sink:
        if topic.startswith('/tray/'):
            out.setdefault(topic, []).append((t, msg.vector.x, msg.vector.y))
        else:
            out.setdefault('servo', []).append((t, msg.duration, *[(p.id, p.position) for p in msg.position]))
    return out


def main():
    # 中文：預設和 reference/ 裡拆分前的舊 node 比對（2026-11-27 在車上跑的版本）
    orig = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(__file__).resolve().parents[1] / 'reference' / 'tray_level_node_2026-11-27.py'
    imu = read_csv('imu_corrected.csv')
    rec_g = read_csv('tray_tilt_gravity.csv')
    # The test ran with mode gravity, max_tilt 10 deg. Start the replay 2.5 s before the robot's
    # first published sample so the startup stillness window covers the same data.
    t_start = rec_g[0, 0] - 2.5
    imu = imu[imu[:, 0] >= t_start]
    import shutil
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(CALIB, tmp / 'imu_level_calib.json')
    # tray_test1 was recorded with the OLD mount (edge clamp), so replay with its home pose
    over = {'mode': 'gravity', 'max_tilt_deg': 10.0, 'calib_file': str(tmp / 'imu_level_calib.json'),
            'home_pulses': [500, 667, 14, 444, 875],
            'servo_duration': 0.03,                       # 中文：舊 node 的值；現在實車預設是 0.01
            'max_rate_deg_s': 150.0}                      # the old node's default

    new = replay(CODE / 'tray_level_node.py', 'new', imu, over)
    print(f"new node: {len(new['/tray/tilt_cmd'])} tilt_cmd msgs, {len(new['servo'])} servo msgs")

    if orig:
        old = replay(orig, 'old', imu, over)
        same = True
        for k in old:
            a, b = old[k], new.get(k, [])
            if len(a) != len(b) or any(x != y for x, y in zip(a, b)):
                same = False
                print(f'DIFFERENT: {k} ({len(a)} vs {len(b)})')
        print('old vs new node: IDENTICAL outputs on every topic' if same else 'old vs new: MISMATCH')

    # compare with the robot's own recording (same algorithm, but start time / bias window differ)
    g = np.array(new['/tray/tilt_gravity'])
    for name, key in (('gravity', '/tray/tilt_gravity'), ('specific_force', '/tray/tilt_specific_force')):
        rec = read_csv(f'tray_tilt_{name}.csv')
        sim = np.array(new[key])
        for col, lab in ((1, 'roll'), (2, 'pitch')):
            yi = np.interp(rec[:, 0], sim[:, 0], sim[:, col])
            m = rec[:, 0] > rec[0, 0] + 3.0           # skip the first seconds (filter start-up)
            err = np.abs(yi[m] - rec[m, col])
            print(f'vs robot recording {name:15s} {lab:5s}: max |diff| {err.max():.3f} deg, '
                  f'mean {err.mean():.4f} deg (signal range {np.ptp(rec[m, col]):.1f} deg)')
    assert len(g) > 100


if __name__ == '__main__':
    main()
