#!/usr/bin/env python3
"""B4 on the real robot: B3 (tray_control.py, mode 'ball') + the exported RL policy + speed + watchdog.

  python3 b4_node.py --ros-args -p distance:=2.0                       # drive 2 m straight with B4
  python3 b4_node.py --ros-args -p drive:=false                        # hand test: arm only, wheels still
  python3 b4_node.py --ros-args -p distance:=2.0 -p residual_scale:=0.7 -p speed_cap:=0.8

Needs, in this folder: policy_np.npz (sim/scripts/export_policy.py), imu_level_calib.json,
and ball_tracker.py running (publishes /tray/ball). Everything tray_level_node.py takes works too
(-p ball_wn:=..., -p max_tilt_deg:=...), because this node IS tray_level_node in mode 'ball' plus B4.

【中文導讀】
這個 node = tray_level_node.py（mode 'ball'，也就是 B3）+ 三樣東西，全部在 b4_runtime.py（和模擬共用）：
  1. 策略（NumpyPolicy）：每 40 ms 讀一次觀測，輸出殘差傾角和速度比例。觀測、歷史、濾波和訓練時完全一樣。
  2. 速度（Governor）：直線開 distance 公尺，速度 = v_max × 比例，加減速有上限，終點前會停好。
     這個 node 自己發 /controller/cmd_vel，所以**不要**同時跑 drive_profile.py。
  3. 看門狗（Supervisor）：IMU 斷了、太久沒看到球、輸出 NaN → 0.2 s 內殘差降到 0、速度改成 fallback_scale
     （預設 0.6 = 退回 B3 繼續開；設 0 就停車）。
目前只支援「不用地形預覽」的策略（b4_v3_np）：有預覽的版本要場地地圖 + 定位，還沒做。
路線是直線（曲率 0）；離起點多遠用指令速度積分（odom_topic:='' ），或用 /odom（odom_topic:=/odom）。

時序（和模擬 episode.py 一樣）：每 20 ms 一次
  (每 2 次) 觀測 → 策略 → 殘差、速度比例 → 看門狗
  governor 算速度 → 發 cmd_vel → 把「剛決定的加速度」當成規劃加速度給 B3 → B3 算伺服角度 → 送伺服
"""
import os
# 中文：要在 import numpy 之前設定。numpy 的矩陣運算預設會開 4 個執行緒忙等，B4 的小網路在 Jetson 上
# 因此吃掉 2.2 個核心、IMU 掉到 34 Hz；只用一個執行緒反而快 14 倍、只要 1.6 %（2026-12-11 實測）。
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import math
import sys
import threading
import time

import numpy as np
from geometry_msgs.msg import Twist, Vector3Stamped

from b4_runtime import DECISION_TICKS, V_MAX, B4Core, Governor, NumpyPolicy, Supervisor, drive_features, obs_core
from ros_util import run_node
from tray_level_node import TrayLevelNode

HERE = os.path.dirname(os.path.abspath(__file__))


class B4Node(TrayLevelNode):
    def __init__(self):
        super().__init__('b4', default_mode='ball')
        if self.mode != 'ball':
            raise RuntimeError('B4 runs on top of B3: use mode:=ball (the default)')
        p = self.declare_parameter
        self.policy_file = p('policy', os.path.join(HERE, 'policy_np.npz')).value
        self.distance = float(p('distance', 1.0).value)        # m, straight ahead
        self.v_max = float(p('v_max', V_MAX).value)              # m/s; the policy was trained with 0.3
        self.a_max = float(p('a_max', 0.5).value)                # m/s^2; trained with 0.5
        self.drive = bool(p('drive', True).value)                # False: never publish cmd_vel (hand test)
        self.require_ball = bool(p('require_ball', True).value)  # wait until the ball is seen to start
        self.start_delay = float(p('start_delay', 1.0).value)    # s after the stillness window
        self.ball_steady = float(p('ball_steady', 2.0).value)    # s the ball must be seen without a gap
        # 中文：開車前一定要人按 Enter（開車中再按一次 = 停車）。不然相機一看到橘色的東西車子就會自己出發。
        self.wait_enter = bool(p('wait_enter', True).value) and self.drive
        cmd_topic = p('cmd_vel_topic', '/controller/cmd_vel').value
        self.odom_topic = p('odom_topic', '').value              # '' = integrate the commanded speed
        self.sup = Supervisor(
            imu_timeout=float(p('imu_timeout_b4', 0.12).value),
            ball_timeout=float(p('ball_timeout_b4', 0.4).value),
            fallback_scale=float(p('fallback_scale', 0.6).value),
            latch=bool(p('latch', False).value),
            residual_scale=float(p('residual_scale', 1.0).value),
            speed_cap=float(p('speed_cap', 1.0).value),
            # 中文：看門狗開關。預設關（2026-12-18：實車上它會誤判掉球而停車）；要開就 -p watchdog:=true
            enabled=bool(p('watchdog', False).value))

        self.policy = NumpyPolicy(self.policy_file)
        if self.policy.use_preview:
            raise RuntimeError(f'{self.policy_file} needs the terrain preview (course map + localisation), '
                               'which is not implemented on the robot yet: use the no-preview policy (b4_v3_np)')
        if abs(self.v_max - V_MAX) > 1e-6:
            self.get_logger().warn(f'v_max {self.v_max} != {V_MAX} used in training: the observation scaling differs')
        self.core = B4Core(self.policy.version, use_preview=False)
        assert self.core.obs_dim == self.policy.obs_dim, 'policy file and b4_runtime disagree on the observation'
        self.gov = Governor()

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 1) if self.drive else None
        self.dbg_pub = self.create_publisher(Vector3Stamped, '/b4/residual', 10)
        if self.odom_topic:
            from nav_msgs.msg import Odometry
            self.create_subscription(Odometry, self.odom_topic, self.on_odom, 10)
        self.odom_xy = None
        self.odom_start = None          # (x, y, yaw) at the start of the run

        self.last_imu = (np.array([0.0, 0.0, 9.81]), np.zeros(3))
        self.t0 = self.now()
        self.t_start = None             # when driving starts
        self.s = 0.0                    # m driven along the straight line
        self.tick = 0
        self.scale = 0.6
        self.finished = False
        self.armed = self.go = self.stop = False
        self.ball_since = None          # since when the ball has been seen without a gap
        if self.wait_enter:
            threading.Thread(target=self.read_enter, daemon=True).start()
        self.get_logger().info(f'B4: policy {self.policy_file} (v{self.policy.version}, {self.policy.obs_dim} obs), '
                               f'distance {self.distance} m, v_max {self.v_max}, drive={self.drive}')

    # ---------- inputs ----------
    def on_imu(self, msg):
        super().on_imu(msg)
        self.last_imu = (np.array([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z]),
                         np.array([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z]))

    def on_odom(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)

    def read_enter(self):
        """Enter = go (only once everything is ready); Enter again, or stdin closed, = stop."""
        for _ in sys.stdin:
            if self.t_start is not None:
                self.stop = True
            elif self.armed:
                self.go = True
            else:
                self.get_logger().warn('B4: not ready yet, Enter ignored')
        self.stop = True

    # ---------- main loop ----------
    def ready_to_start(self, t):
        c = self.cfg
        if t < self.t0 + c.settle_s + c.still_s + self.start_delay:
            return False
        if self.ctrl.last_imu_t is None:
            return False
        if self.require_ball:
            seen = self.ctrl.ball.last_meas_t
            if seen is None or t - seen > c.ball_timeout:
                self.ball_since = None
                return False
            if self.ball_since is None:
                self.ball_since = t
            if t - self.ball_since < self.ball_steady:
                return False
        return True

    def distance_driven(self, dt):
        if self.odom_topic and self.odom_xy is not None:
            if self.odom_start is None:
                self.odom_start = self.odom_xy
            x0, y0, yaw0 = self.odom_start
            x, y, _ = self.odom_xy
            return (x - x0) * math.cos(yaw0) + (y - y0) * math.sin(yaw0)
        return self.s + self.gov.v * dt

    def on_timer(self):
        t = self.now()
        dt = 1.0 / self.cfg.rate_hz
        if self.t_start is None and not self.finished:
            self.armed = self.ready_to_start(t)
            if self.armed and (self.go or not self.wait_enter):
                self.t_start = t
                self.get_logger().info('B4: start')
            self.go = False
        if self.stop and not self.finished:
            self.finished = True
            self.ctrl.residual[:] = 0.0
            self.gov.reset()
            self.publish_cmd(0.0)
            self.get_logger().warn(f'B4: STOPPED by Enter at {self.s:.2f} m. B3 keeps holding the tray; Ctrl+C to quit')
        if self.t_start is not None and not self.finished:
            rem = self.distance - self.s
            if self.tick % DECISION_TICKS == 0:
                self.decide(t, rem)
            self.tick += 1
            v = self.gov.step(dt, self.scale, rem, self.v_max, self.a_max)
            self.publish_cmd(v)
            self.ctrl.on_plan(t, [self.gov.a, 0.0, 0.0])        # what the sim does in governor mode
            self.s = self.distance_driven(dt)
            if rem <= 0.03 and v <= 1e-6:
                self.finished = True
                self.ctrl.residual[:] = 0.0
                self.publish_cmd(0.0)
                self.get_logger().info(f'B4: arrived ({self.s:.2f} m). B3 keeps holding the tray; Ctrl+C to stop')
        super().on_timer()                                        # B3 + residual -> servos

    def decide(self, t, rem):
        drive = drive_features(self.gov.v, self.gov.a, 0.0, rem, self.v_max, self.a_max)
        core = obs_core(self.ctrl, self.last_out, t, self.last_imu, drive, self.core.prev_a)
        o = self.core.observe(core, None)
        a = self.policy(o)
        a, res, scale = self.core.apply(a)
        self.core.prev_a = a
        res, self.scale = self.sup.step(t, res, scale, self.ctrl.last_imu_t, self.ctrl.ball.last_meas_t, o, a)
        self.ctrl.residual[:] = res
        m = Vector3Stamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.vector.x, m.vector.y = math.degrees(res[1]), math.degrees(res[0])     # roll, pitch [deg]
        m.vector.z = self.scale * self.v_max                                     # target speed [m/s]
        self.dbg_pub.publish(m)

    def publish_cmd(self, v):
        if self.cmd_pub is None:
            return
        m = Twist()
        m.linear.x = float(v)
        self.cmd_pub.publish(m)

    def print_status(self):
        super().print_status()
        if self.t_start is None:
            if self.require_ball and self.ball_since is None:
                why = 'waiting for the ball (or still settling)'
            elif self.armed and self.wait_enter:
                why = 'press ENTER to drive, ENTER again to stop'
            else:
                why = 'settling'
            self.get_logger().info(f'B4: {why}')
        else:
            r = np.degrees(self.ctrl.residual)
            self.get_logger().info(f'B4: s {self.s:5.2f}/{self.distance:.2f} m  v {self.gov.v:4.2f}  '
                                   f'res pitch {r[0]:+5.2f} roll {r[1]:+5.2f} deg  gain {self.sup.gain:4.2f}'
                                   + (f'  FALLBACK ({self.sup.reason})' if self.sup.gain < 1 else ''))

    def go_home(self):
        for _ in range(5):                             # stop the wheels first
            self.publish_cmd(0.0)
            time.sleep(0.02)
        super().go_home()


def main():
    run_node(B4Node, cleanup=B4Node.go_home)


if __name__ == '__main__':
    main()
