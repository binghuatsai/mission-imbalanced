#!/usr/bin/env python3
"""Measure how the arm really follows the controller's commands (for the B4 retraining).

  python3 tools/arm_id.py            # about 2.5 min, servo 4 then servo 5; the car does not move
  python3 tools/arm_id.py --ids 4    # one servo only
  python3 tools/arm_id.py --tune     # about 4 min: which way of sending commands does the arm follow best?

【中文】量手臂的真實延遲，給重新訓練 B4 用。手臂會動（最多 ±4°），車子不會動。
每顆伺服做三種動作：
  1. 階梯：一次跳 ±1、±2、±4°，看多久開始動、多久到、最後差多少
  2. 連續正弦：和 B3/B4 一樣每 20 ms 送一次小指令。這才是開車時真正的情況
  3. 很慢的三角波：看齒輪間隙（換方向時有多少角度不會動）
同時記錄：伺服讀回來的位置、IMU、ball_tracker 的球位置。球要用黏土固定在板子左邊 ⑪：伺服 5 轉動時
球在畫面上會跟著動，可以順便量相機的延遲。
結果存成 arm_id_<時間>.npz（在目前的資料夾）。Ctrl+C 隨時可以停，手臂會花 2 秒回 home。
"""
import argparse
import os
import signal
import sys
import threading
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import numpy as np

HOME = [500, 667, 14, 509, 504]
SIGN = {4: -1.0, 5: 1.0}              # pulses per + degree, same as tray_control (pitch_sign, roll_sign)
PULSE_PER_DEG = 1000.0 / 240.0
DT, DURATION = 0.02, 0.03             # exactly what tray_level_node sends
MAX_DEG = 5.0


# ---------------------------------------------------------------- what to command
def plan():
    """[(name, kind, args)]; angles in deg relative to home."""
    steps = []
    for _ in range(2):
        for a in (1, -1, 2, -2, 4, -4):
            steps += [a, 0]
    return [('steps', 'steps', (steps, 1.0)),
            ('sine 2deg 0.5Hz', 'sine', (2.0, 0.5, 4)),
            ('sine 2deg 1.0Hz', 'sine', (2.0, 1.0, 6)),
            ('sine 1deg 0.5Hz', 'sine', (1.0, 0.5, 4)),
            ('sine 4deg 0.5Hz', 'sine', (4.0, 0.5, 4)),
            ('triangle 1.5deg', 'triangle', (1.5, 10.0))]


def wave(kind, args, t):
    """Commanded angle [deg] at time t of a streamed test, or None when it is over."""
    if kind in ('sine', 'tune'):
        amp, f, cycles = args[:3]
        return None if t > cycles / f else amp * np.sin(2 * np.pi * f * t)
    amp, T = args                     # one slow triangle: 0 -> +amp -> -amp -> 0
    return None if t > T else float(np.interp(t, [0, T / 4, 3 * T / 4, T], [0, amp, -amp, 0]))


def tune_plan(sid):
    """The same 2 deg, 0.5 Hz sine, sent in different ways: (amp, f, cycles, dt, duration, dead-zone boost, read back?)

    中文：2026-12-11 量到：一次跳一大步，手臂 0.1 秒就到；但每 20 ms 送一小步時會慢 0.27 秒、只走 7 成，
    最後差 0.6° 就不動了（死區）。這裡比較不同的送法，找反應最快的：
      dt       隔多久送一次
      duration 叫伺服花多久走到
      boost    死區補償：往哪邊走就多送幾度，讓它真的動起來"""
    v = [('now  20ms/30ms', .02, .03, 0.0), ('20ms/20ms', .02, .02, 0.0), ('20ms/10ms', .02, .01, 0.0),
         ('20ms/0ms', .02, 0.0, 0.0), ('40ms/40ms', .04, .04, 0.0), ('40ms/20ms', .04, .02, 0.0),
         ('20ms/30ms boost 0.4', .02, .03, 0.4), ('20ms/30ms boost 0.7', .02, .03, 0.7),
         ('20ms/10ms boost 0.4', .02, .01, 0.4), ('20ms/10ms boost 0.7', .02, .01, 0.7)]
    out = [(n, 'tune', (2.0, 0.5, 4, dt, du, b, True)) for n, dt, du, b in v]
    if sid == 5:                      # no reads on the servo bus: judge from the ball in the camera image
        out.append(('now, no reads', 'tune', (2.0, 0.5, 4, .02, .03, 0.0, False)))
    return out


# ---------------------------------------------------------------- analysis (numpy only)
def fit_sine(t, y, f):
    A = np.column_stack([np.sin(2 * np.pi * f * t), np.cos(2 * np.pi * f * t), np.ones(len(t)), t - t.mean()])
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    return complex(c[0], c[1]), float(np.std(y - A @ c))


def analyse(log, sid):
    """Print the numbers for one servo. log: dict of arrays (cmd, read, seg); returns {name: values}."""
    cmd, read = log['cmd'], log['read']             # cmd: t, deg   read: t, deg
    out = {}
    for name, kind, args, t0, t1 in log['seg']:
        c = cmd[(cmd[:, 0] >= t0) & (cmd[:, 0] < t1)]
        r = read[(read[:, 0] >= t0) & (read[:, 0] < t1 + 0.3)]
        if len(r) < 10:
            print(f'  {name}: too few reads ({len(r)})')
            continue
        if kind == 'steps':
            for size in (1, 2, 4):
                rows = []
                for i in range(len(c)):
                    prev = c[i - 1, 1] if i else 0.0
                    d = c[i, 1] - prev
                    if abs(abs(d) - size) > 1e-6:
                        continue
                    w = r[(r[:, 0] >= c[i, 0]) & (r[:, 0] < c[i, 0] + args[1])]
                    b = r[(r[:, 0] >= c[i, 0] - 0.2) & (r[:, 0] < c[i, 0])]
                    if len(w) < 5:
                        continue
                    y0 = b[:, 1].mean() if len(b) else prev
                    end = w[w[:, 0] > c[i, 0] + 0.6 * args[1], 1].mean()
                    if abs(end - y0) < 0.2:         # did not move at all
                        rows.append((np.nan, np.nan, (end - y0) / d, (end - c[i, 1]) * np.sign(d)))
                        continue
                    fr = (w[:, 1] - y0) / (end - y0)
                    first = lambda q: next((t - c[i, 0] for t, v in zip(w[:, 0], fr) if v >= q), np.nan)
                    rows.append((first(0.2), first(0.63), (end - y0) / d, (end - c[i, 1]) * np.sign(d)))
                if rows:
                    q = np.array(rows)
                    m = np.nanmedian(q, axis=0) if np.isfinite(q[:, 0]).any() else [np.nan, np.nan, *np.median(q[:, 2:], 0)]
                    out[f'step{size}'] = m
                    print(f'  step {size} deg: starts {1000 * m[0]:4.0f} ms, 63% at {1000 * m[1]:4.0f} ms, '
                          f'travels {100 * m[2]:4.0f} % of the command, ends {m[3]:+.2f} deg off '
                          f'({len(q)} steps, {int(np.isnan(q[:, 0]).sum())} did not move)')
        elif kind in ('sine', 'tune'):
            f = args[1]
            k = c[:, 0] > t0 + 1 / f                # skip the first cycle
            k2 = (r[:, 0] > t0 + 1 / f) & (r[:, 0] < t1)
            pc, _ = fit_sine(c[k, 0] - t0, c[k, 1], f)
            pr, res = fit_sine(r[k2, 0] - t0, r[k2, 1], f)
            h = pr / pc
            lag = -np.angle(h) / (2 * np.pi * f)
            out[name] = (abs(h), lag)
            print(f'  {name}: arm moves {100 * abs(h):4.0f} % of the command, {1000 * lag:4.0f} ms late '
                  f'(scatter {res:.2f} deg, {k2.sum() / max(t1 - t0 - 1 / f, 1e-6):.0f} reads/s)')
        else:
            g = np.interp(r[:, 0], c[:, 0], c[:, 1])
            up = np.gradient(np.interp(r[:, 0], c[:, 0], c[:, 1]), r[:, 0]) > 0.1
            dn = np.gradient(np.interp(r[:, 0], c[:, 0], c[:, 1]), r[:, 0]) < -0.1
            mid = np.abs(g) < 1.0
            if (up & mid).any() and (dn & mid).any():
                gap = np.mean((g - r[:, 1])[up & mid]) - np.mean((g - r[:, 1])[dn & mid])
                out[name] = (gap,)
                print(f'  {name}: gap between going up and coming down {gap:.2f} deg (about 0.6 deg/s)')
    return out


# ---------------------------------------------------------------- the robot side
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', type=int, nargs='+', default=[4, 5], choices=[4, 5])
    ap.add_argument('--home', type=int, nargs=5, default=HOME)
    ap.add_argument('--tune', action='store_true', help='compare ways of sending the commands')
    args = ap.parse_args()

    import rclpy
    from geometry_msgs.msg import PointStamped
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from ros_robot_controller_msgs.msg import ServoPosition, ServosPosition
    from ros_robot_controller_msgs.srv import GetBusServoState
    from rosidl_runtime_py.set_message import set_message_fields
    from sensor_msgs.msg import Imu

    def interrupt(*_):
        raise KeyboardInterrupt
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)   # 收尾時 ROS 還要能送 home 指令
    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, interrupt)
    node = Node('arm_id')
    stamp = lambda h: h.stamp.sec + h.stamp.nanosec * 1e-9
    imu, ball, px = [], [], []
    node.create_subscription(Imu, '/imu_corrected', lambda m: imu.append(
        (time.time(), stamp(m.header), m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z,
         m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z)), qos_profile_sensor_data)
    pt = lambda store: (lambda m: store.append((time.time(), stamp(m.header), m.point.x, m.point.y, m.point.z)))
    node.create_subscription(PointStamped, '/tray/ball', pt(ball), 10)
    node.create_subscription(PointStamped, '/tray/ball_px', pt(px), 10)
    pub = node.create_publisher(ServosPosition, '/ros_robot_controller/bus_servo/set_position', 1)
    cli = node.create_client(GetBusServoState, '/ros_robot_controller/bus_servo/get_state')
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()

    def send(pairs, duration):
        m = ServosPosition()
        m.duration = float(duration)
        m.position = [ServoPosition(id=int(i), position=int(p)) for i, p in pairs]
        pub.publish(m)

    home = dict(zip([1, 2, 3, 4, 5], args.home))
    moved = False
    try:
        t0 = time.time()
        while pub.get_subscription_count() == 0 or not cli.service_is_ready():
            if time.time() - t0 > 8:
                sys.exit('ros_robot_controller is not answering: is controller.launch.py running?')
            time.sleep(0.1)
        time.sleep(1.5)
        others = [n for n in node.get_node_names() if n in ('tray_level', 'b4', 'servo_step')]
        if others:
            sys.exit(f'{others} is also commanding the arm: stop it first (Ctrl+C)')
        if not ball:
            print('NOTE: no /tray/ball: start ball_tracker.py if you also want the camera delay')
        input('手離開手臂，按 Enter 開始（Ctrl+C 隨時停止）...')
        print('going home (4 s) ...')
        moved = True
        send(home.items(), 4.0)
        time.sleep(5.0)

        stop, cur = threading.Event(), {'sid': None}
        reads = []

        def reader():                                    # 一直讀伺服位置；指令照樣每 20 ms 送
            while not stop.is_set():
                sid = cur['sid']
                if sid is None:
                    time.sleep(0.02)
                    continue
                req = GetBusServoState.Request()
                set_message_fields(req, {'cmd': [{'id': sid, 'get_position': 1}]})
                done = threading.Event()
                a = time.time()
                fut = cli.call_async(req)
                fut.add_done_callback(lambda _: done.set())
                if done.wait(0.5) and fut.result() is not None:
                    st = fut.result().state
                    if st and len(st[0].position):
                        reads.append((sid, a, time.time(), int(st[0].position[0])))
                time.sleep(0.02)                         # leave room on the servo bus for the commands
        threading.Thread(target=reader, daemon=True).start()

        save = {}
        for sid in args.ids:
            print(f'--- servo {sid} ({"pitch" if sid == 4 else "roll"})')
            to_pulse = lambda deg: int(round(home[sid] + SIGN[sid] * float(np.clip(deg, -MAX_DEG, MAX_DEG)) * PULSE_PER_DEG))
            cur['sid'] = sid
            time.sleep(0.5)
            n0, cmd, seg = len(reads), [], []
            for name, kind, a in (tune_plan(sid) if args.tune else plan()):
                print(f'  {name} ...', flush=True)
                dt, dur, boost = a[3:6] if kind == 'tune' else (DT, DURATION, 0.0)
                cur['sid'] = None if kind == 'tune' and not a[6] else sid
                ts = time.time()
                if kind == 'steps':
                    for deg in a[0]:
                        cmd.append((time.time(), float(deg)))
                        send([(sid, to_pulse(deg))], DURATION)
                        time.sleep(a[1])
                else:
                    nxt = ts
                    while True:
                        deg = wave(kind, a, time.time() - ts)
                        if deg is None:
                            break
                        cmd.append((time.time(), float(deg)))          # what we want (without the boost)
                        if boost:
                            ahead = wave(kind, a, time.time() - ts + 0.02)
                            speed = 0.0 if ahead is None else (ahead - deg) / 0.02          # deg/s
                            deg += boost * float(np.tanh(speed / 1.0))
                        send([(sid, to_pulse(deg))], dur)
                        nxt += dt
                        time.sleep(max(0.0, nxt - time.time()))
                seg.append((name, kind, a, ts, time.time()))
                send([(sid, home[sid])], 0.5)
                time.sleep(1.0)
            cur['sid'] = None
            r = [(0.5 * (a + b), SIGN[sid] * (p - home[sid]) / PULSE_PER_DEG, b - a) for i, a, b, p in reads[n0:] if i == sid]
            log = {'cmd': np.array(cmd), 'read': np.array(r).reshape(-1, 3), 'seg': seg}
            print(f'  {len(r)} reads, each takes {1000 * np.median(log["read"][:, 2]) if len(r) else float("nan"):.0f} ms')
            save[f'cmd{sid}'], save[f'read{sid}'] = log['cmd'], log['read']
            save[f'seg{sid}'] = np.array([f'{n}|{t0:.6f}|{t1:.6f}' for n, _, _, t0, t1 in seg])
            try:
                analyse(log, sid)
            except Exception as e:                       # 分析出錯也要把資料存下來
                print('  analysis failed:', repr(e))
        stop.set()
        fn = time.strftime('arm_tune_%H%M%S.npz' if args.tune else 'arm_id_%H%M%S.npz')
        np.savez_compressed(fn, home=np.array(args.home), imu=np.array(imu), ball=np.array(ball), ball_px=np.array(px), **save)
        print('saved', os.path.abspath(fn))
    except KeyboardInterrupt:
        print('\nstopped')
    finally:
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, signal.SIG_IGN)
        if moved:
            send(home.items(), 2.0)
            time.sleep(0.5)
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
