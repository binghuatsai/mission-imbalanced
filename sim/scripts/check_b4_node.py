"""Run the REAL-robot node code/b4_node.py in closed loop with the MuJoCo sim, using fake ROS modules.

  uv run python scripts/check_b4_node.py --policy out/rl/b4_v3_np --course ramp15
  uv run python scripts/check_b4_node.py --policy out/rl/b4_v3_np --course flat --blind 3.0   # camera dies at 3 s

The sim plays the robot: IMU at 87 Hz -> node.on_imu, simulated camera -> node.on_ball (/tray/ball),
node's /ros_robot_controller/bus_servo/set_position -> sim servos, node's /controller/cmd_vel -> sim base.
Nothing in b4_node.py / tray_level_node.py / b4_runtime.py is changed for the test.

【中文】沒有 ROS 也能測實車的 b4_node.py：用假的 rclpy、訊息類別，把 node 接到模擬器上跑閉迴路。
檢查的是「實車那份程式」的時序、介面、看門狗（--blind 讓相機在某個時間後看不到球，看門狗應該退回 B3）。
"""
import argparse
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / 'code'))

CLOCK = {'t': 0.0}
PARAMS = {'watchdog': True}   # 節點預設關掉看門狗；這個檢查要測看門狗，所以打開


# ---------------------------------------------------------------- fake ROS
class _Msg:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _vec():
    return _Msg(x=0.0, y=0.0, z=0.0)


def _stamp(t):
    return _Msg(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))


class _Header(_Msg):
    def __init__(self):
        super().__init__(stamp=_stamp(CLOCK['t']), frame_id='')


def _make_msgs():
    geo = types.ModuleType('geometry_msgs.msg')
    geo.Vector3Stamped = lambda: _Msg(header=_Header(), vector=_vec())
    geo.PointStamped = lambda: _Msg(header=_Header(), point=_vec())
    geo.Twist = lambda: _Msg(linear=_vec(), angular=_vec())
    sen = types.ModuleType('sensor_msgs.msg')
    sen.Imu = lambda: _Msg(header=_Header(), linear_acceleration=_vec(), angular_velocity=_vec())
    rrc = types.ModuleType('ros_robot_controller_msgs.msg')
    rrc.ServoPosition = lambda id=0, position=0: _Msg(id=id, position=position)
    rrc.ServosPosition = lambda: _Msg(duration=0.0, position=[])
    return geo, sen, rrc


class _Pub:
    def __init__(self, topic):
        self.topic, self.msgs = topic, []

    def publish(self, m):
        self.msgs.append(m)

    def get_subscription_count(self):
        return 1


class _Logger:
    def __init__(self, quiet):
        self.quiet = quiet

    def info(self, m):
        if not self.quiet:
            print(f'[{CLOCK["t"]:6.2f}] {m}')

    def warn(self, m):
        print(f'[{CLOCK["t"]:6.2f}] WARN {m}')
    warning = warn

    def error(self, m):
        print(f'[{CLOCK["t"]:6.2f}] ERROR {m}')


class _Node:
    def __init__(self, name):
        self.subs, self.pubs, self.timers = {}, {}, []
        self._log = _Logger(PARAMS.get('_quiet', True))

    def declare_parameter(self, name, default):
        return _Msg(value=PARAMS.get(name, default))

    def get_logger(self):
        return self._log

    def create_subscription(self, typ, topic, cb, qos):
        self.subs[topic] = cb

    def create_publisher(self, typ, topic, qos):
        self.pubs[topic] = _Pub(topic)
        return self.pubs[topic]

    def create_timer(self, period, cb):
        self.timers.append([period, cb, CLOCK['t']])

    def get_clock(self):
        t = CLOCK['t']
        return _Msg(now=lambda: _Msg(nanoseconds=int(round(t * 1e9)), to_msg=lambda: _stamp(t)))

    def destroy_node(self):
        pass


def install_fake_ros():
    rclpy = types.ModuleType('rclpy')
    rclpy.init = lambda *a, **k: None
    rclpy.ok = lambda: True
    rclpy.try_shutdown = lambda: None
    node = types.ModuleType('rclpy.node')
    node.Node = _Node
    qos = types.ModuleType('rclpy.qos')
    qos.qos_profile_sensor_data = None
    ex = types.ModuleType('rclpy.executors')
    ex.ExternalShutdownException = type('ExternalShutdownException', (Exception,), {})
    geo, sen, rrc = _make_msgs()
    mods = {'rclpy': rclpy, 'rclpy.node': node, 'rclpy.qos': qos, 'rclpy.executors': ex,
            'geometry_msgs': types.ModuleType('geometry_msgs'), 'geometry_msgs.msg': geo,
            'sensor_msgs': types.ModuleType('sensor_msgs'), 'sensor_msgs.msg': sen,
            'ros_robot_controller_msgs': types.ModuleType('ros_robot_controller_msgs'),
            'ros_robot_controller_msgs.msg': rrc}
    sys.modules.update(mods)
    return geo, sen


# ---------------------------------------------------------------- closed loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policy', required=True, help='out/rl/<name> (exported policy_np.npz inside)')
    ap.add_argument('--course', default='ramp15')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--blind', type=float, default=None, help='camera stops seeing the ball after this many s of driving')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args()
    geo, sen = install_fake_ros()

    from jetauto_sim.courses import COURSES
    from jetauto_sim.episode import IMU_HZ, Episode, TrialConfig
    ep = Episode(TrialConfig(course=args.course, mode='ball', speed=0.3, seed=args.seed))
    sim = ep.sim
    calib_file = Path(tempfile.mkdtemp()) / 'imu_level_calib.json'
    calib_file.write_text(json.dumps(ep.calib))
    PARAMS.update({'policy': str(Path(args.policy) / 'policy_np.npz'), 'calib_file': str(calib_file),
                   'home_pulses': list(ep.home_used), 'home_duration': 0.0, 'settle_s': 0.0,
                   'distance': COURSES[args.course].length, 'ball_rim_x': ep.p.tray.plate_hx,
                   'ball_rim_y': ep.p.tray.plate_hy, '_quiet': not args.verbose,
                   'wait_enter': False, 'ball_steady': 0.0})
    CLOCK['t'] = sim.time
    import b4_node
    node = b4_node.B4Node()

    servo_pub = node.pubs['/ros_robot_controller/bus_servo/set_position']
    cmd_pub = node.pubs['/controller/cmd_vel']
    period, timer_cb = 1.0 / node.cfg.rate_hz, node.on_timer
    status_cb = node.print_status
    next_ctrl = next_imu = next_cam = next_status = sim.time
    cam_q = ep.cam_queue
    lost_t = None
    t_end = sim.time + 120.0
    ball_max = 0.0
    fallback_seen = False
    while sim.time < t_end:
        CLOCK['t'] = sim.time
        if sim.time >= next_imu:
            acc, gyr = sim.imu()
            m = sen.Imu()
            m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, acc)
            m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, gyr)
            node.on_imu(m)
            next_imu += 1 / IMU_HZ
        if sim.time >= next_cam:
            ep._camera_capture()
            next_cam += 1 / ep.cfg.cam_fps
        while cam_q and cam_q[0][0] <= sim.time:
            _, t_cap, bx, by = cam_q.pop(0)
            if args.blind is not None and node.t_start is not None and sim.time - node.t_start > args.blind:
                bx = by = float('nan')
            m = geo.PointStamped()
            m.header.stamp = _stamp(t_cap)
            m.point.x, m.point.y = bx, by
            node.on_ball(m)
        if sim.time >= next_ctrl:
            n0 = len(servo_pub.msgs)
            timer_cb()
            for m in servo_pub.msgs[n0:]:
                sim.set_servos([(p.id, p.position) for p in m.position], m.duration)
            if cmd_pub.msgs:
                v = cmd_pub.msgs[-1].linear.x
                sim.cmd_vel(v, 0.0, ep._pure_pursuit(v))       # the sim still steers along the course path
            next_ctrl += period
            if node.sup.gain < 1:
                fallback_seen = True
        if sim.time >= next_status:
            status_cb()
            next_status += 0.5
        sim.step()
        b = sim.ball_in_tray()
        if node.t_start is not None and np.all(np.isfinite(b)):
            ball_max = max(ball_max, float(np.hypot(b[0], b[1])))
        if lost_t is None and not sim.ball_on_tray():
            lost_t = sim.time
        if node.finished or lost_t is not None:
            break
    t_drive = (sim.time - node.t_start) if node.t_start else 0.0
    print(f'{args.course}: {"LOST at %.1f s" % (lost_t - node.t_start) if lost_t else "kept the ball"}, '
          f'drove {node.s:.2f}/{node.distance:.2f} m in {t_drive:.1f} s, ball max {100 * ball_max:.1f} cm, '
          f'servo msgs {len(servo_pub.msgs)}, fallback {"yes (" + node.sup.reason + ")" if fallback_seen else "no"}, '
          f'final gain {node.sup.gain:.2f}')


if __name__ == '__main__':
    main()
