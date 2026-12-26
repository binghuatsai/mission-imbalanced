#!/usr/bin/env python3
"""Tray leveling node for JetAuto Pro (ROS 2, rclpy).

The tray is mounted on the gripper and the arm holds a pose in which the
gripper points straight forward and horizontally. In that pose:
  * servo 4 (wrist pitch) tilts the tray about the base's lateral (y) axis -> tray pitch
  * servo 5 (wrist rotate) tilts the tray about the base's forward (x) axis -> tray roll

All computation lives in tray_control.py (no ROS), which the MuJoCo simulation in sim/
imports too, so the robot and the simulation run the same code. This file only connects
it to ROS topics.

【中文】這個檔案只負責「接線」：
  /imu_corrected（IMU）     → ctrl.on_imu()
  /tray/planned_accel       → ctrl.on_plan()
  /tray/ball                → ctrl.on_ball()（B3：相機量到的球位置，時間用拍照的時間）
  50 Hz timer               → ctrl.on_timer() → 發布 /tray/tilt_* 並送伺服指令
計算全部在 tray_control.py。部署時兩個檔案要放在同一個資料夾（deploy.sh 會一起複製）。

Modes (param `mode`):
  monitor    No servo commands. Prints tilt estimates. Use it to calibrate axes/signs.
  fixed      B0: hold the home pose, no compensation.
  gravity    B1: tray normal follows gravity (gyro + accel complementary filter).
  waiter     B2a: tray normal follows the measured specific force (low-pass accel),
             i.e. the "waiter trick": align with g - a instead of g.
  waiter_ff  B2b: gravity estimate + PLANNED base acceleration published by
             drive_profile.py (feedforward, can be sent ahead of time to hide servo lag).
  ball       B3: B2b + ball-position PD. Needs /tray/ball (geometry_msgs/PointStamped:
             x, y = ball in the tray frame [m] from the dish centre, header.stamp = IMAGE
             capture time, NaN when not found), e.g. from ball_tracker.py (not written yet).

Level calibration: the IMU is not mounted perfectly level (~6 deg pitch measured on a
flat floor). Once, with the robot on a FLAT floor and still, run
  python3 tray_level_node.py --ros-args -p mode:=monitor -p calibrate:=true
This saves imu_level_calib.json next to the script; later runs load it, so trials may
start on a ramp. Every start also averages 2 s of stillness to remove gyro bias, so
keep the robot still for the first 2 s.

Run (on the robot; tray_control.py must be in the same folder):
  python3 tray_level_node.py --ros-args -p mode:=monitor
  python3 tray_level_node.py --ros-args -p mode:=gravity
Default home pose [500, 667, 14, 500, 500] = arm tucked over the body, fingers left/right,
tray tied ON TOP of the two fingers; the user found this the most level pose on the robot
(2026-12-04). Old mount (tray edge clamped between fingers up/down): [500, 667, 14, 444, 875].
"""
import os
# 中文：要在 import numpy 之前設定。numpy 的矩陣運算預設會開 4 個執行緒忙等，B4 的小網路在 Jetson 上
# 因此吃掉 2.2 個核心、IMU 掉到 34 Hz；只用一個執行緒反而快 14 倍、只要 1.6 %（2026-12-11 實測）。
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json
import math
from dataclasses import fields

from geometry_msgs.msg import PointStamped, Vector3Stamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from ros_util import run_node, wait_for_subscriber
from tray_control import TrayControlConfig, TrayController

try:
    # Verified on the robot (2026-11-27): float64 duration [s], position[]{uint16 id, uint16 position}
    from ros_robot_controller_msgs.msg import ServoPosition, ServosPosition
    HAVE_SERVO_MSGS = True
except ImportError:
    HAVE_SERVO_MSGS = False


# What differs on the robot from TrayControlConfig's defaults; same values as the simulation's trials.
# 中文：實車的預設值，和模擬（也就是 B4 訓練時）一致。板子前後 20 cm、左右 31 cm，所以 rim_x 是 0.10、
# rim_y 是 0.155（tray_control.py 裡的預設是舊的橢圓盤）。
ROBOT_DEFAULTS = {'ball_rim_x': 0.10, 'ball_rim_y': 0.155, 'max_tilt_deg': 25.0, 'max_rate_deg_s': 120.0,
                  # 2026-12-21 現場調平（原本 12/11 是 509, 504）
                  'home_pulses': [500, 667, 14, 492, 506],
                  # 2026-12-11 用 tools/arm_id.py 量的：0.03 比送指令的間隔（20 ms）長，手臂會慢 0.27 s；
                  # 0.01 → 0.14 s。ball_act_delay 是「指令送出到板子真的傾斜」的時間，要跟著實際的手臂改
                  'servo_duration': 0.01, 'ball_act_delay': 0.12,
                  # 球停在中央前方 2.5 cm（相機視野中間），看不到球時再推 0.8 s；B3 這樣連續留住球 92 s
                  'ball_wn': 2.5, 'ball_timeout': 0.8, 'ball_target_x': 0.025, 'ball_target_y': 0.005}


class TrayLevelNode(Node):
    def __init__(self, node_name='tray_level', default_mode=None):
        # 中文：b4_node.py 繼承這個類別（node 名稱 'b4'、預設 mode 'ball'），所以名稱和預設 mode 可以改
        super().__init__(node_name)
        p = self.declare_parameter
        imu_topic = p('imu_topic', '/imu_corrected').value   # calibrated, ~87 Hz
        servo_topic = p('servo_topic', '/ros_robot_controller/bus_servo/set_position').value
        accel_topic = p('planned_accel_topic', '/tray/planned_accel').value
        ball_topic = p('ball_topic', '/tray/ball').value
        self.calib_file = p('calib_file', os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'imu_level_calib.json')).value
        # Every TrayControlConfig field is a ROS parameter with the same name and default.
        # 中文：把 TrayControlConfig 的每個欄位都宣告成同名的 ROS 參數，預設值也一樣，
        # 所以參數名稱和以前完全相同（例如 -p mode:=gravity -p max_tilt_deg:=25.0）。
        defaults = TrayControlConfig(**ROBOT_DEFAULTS)
        if default_mode is not None:
            defaults.mode = default_mode
        kw = {}
        for fl in fields(TrayControlConfig):
            default = getattr(defaults, fl.name)
            if fl.name == 'settle_s':
                continue                         # depends on home_duration, handled below
            kw[fl.name] = p(fl.name, default).value
        kw['home_ids'] = list(kw['home_ids'])
        kw['home_pulses'] = list(kw['home_pulses'])
        kw['settle_s'] = p('settle_s', kw['home_duration'] + 1.0).value
        self.cfg = TrayControlConfig(**kw)
        self.mode = self.cfg.mode

        calib = None
        if not self.cfg.calibrate:
            if os.path.exists(self.calib_file):
                with open(self.calib_file) as fh:
                    calib = json.load(fh)
            else:
                self.get_logger().warn(f'calibration file not found: {self.calib_file}')
        self.ctrl = TrayController(self.cfg, calib=calib, t0=self.now(), log=self.get_logger())
        self.calib_saved = False
        self.imu_count = 0
        self.last_out = None

        self.create_subscription(Imu, imu_topic, self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Vector3Stamped, accel_topic, self.on_plan, 10)
        self.create_subscription(PointStamped, ball_topic, self.on_ball, 10)
        self.pub_g = self.create_publisher(Vector3Stamped, '/tray/tilt_gravity', 10)
        self.pub_f = self.create_publisher(Vector3Stamped, '/tray/tilt_specific_force', 10)
        self.pub_cmd = self.create_publisher(Vector3Stamped, '/tray/tilt_cmd', 10)

        self.servo_pub = None
        if self.mode != 'monitor':
            if not HAVE_SERVO_MSGS:
                raise RuntimeError('ros_robot_controller_msgs not found: source ~/ros2_ws/install/setup.bash')
            self.servo_pub = self.create_publisher(ServosPosition, servo_topic, 1)
            wait_for_subscriber(self, self.servo_pub, servo_topic)
            self.ctrl.t0 = self.now()            # settle_s counts from when the home command is really sent
            self.send_servos(self.ctrl.home.items(), duration=self.cfg.home_duration)

        self.create_timer(1.0 / self.cfg.rate_hz, self.on_timer)
        self.create_timer(0.5, self.print_status)
        self.get_logger().info(f'mode={self.mode}, imu={imu_topic}, servo={servo_topic}')

    # ---------- helpers ----------
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def send_servos(self, id_pulse_pairs, duration):
        """The ONLY place that talks to the arm."""
        msg = ServosPosition()
        msg.duration = float(duration)
        msg.position = [ServoPosition(id=int(i), position=int(round(pu))) for i, pu in id_pulse_pairs]
        self.servo_pub.publish(msg)

    def publish_tilt(self, pub, pitch, roll):
        m = Vector3Stamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.vector.x = math.degrees(roll)
        m.vector.y = math.degrees(pitch)
        pub.publish(m)

    def save_calib_if_new(self):
        # calibrate:=true 時，控制器算完水平校正後，由這裡寫成 imu_level_calib.json
        if self.ctrl.new_calib is not None and not self.calib_saved:
            with open(self.calib_file, 'w') as fh:
                json.dump(self.ctrl.new_calib, fh, indent=2)
            self.calib_saved = True
            self.get_logger().info(f'saved level calibration to {self.calib_file}')

    # ---------- callbacks ----------
    def on_plan(self, msg: Vector3Stamped):
        self.ctrl.on_plan(self.now(), [msg.vector.x, msg.vector.y, msg.vector.z])

    def on_ball(self, msg: PointStamped):
        t_capture = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.ctrl.on_ball(t_capture, msg.point.x, msg.point.y)

    def on_imu(self, msg: Imu):
        self.imu_count += 1
        self.ctrl.on_imu(self.now(),
                         [msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z],
                         [msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        self.save_calib_if_new()

    def on_timer(self):
        out = self.ctrl.on_timer(self.now())
        if out is None:
            return
        self.last_out = out
        self.publish_tilt(self.pub_g, *out.gravity)
        self.publish_tilt(self.pub_f, *out.specific_force)
        self.publish_tilt(self.pub_cmd, *out.cmd)
        if self.servo_pub is not None and out.pulses:
            self.send_servos(out.pulses.items(), self.cfg.servo_duration)

    def print_status(self):
        if self.ctrl.last_imu_t is None or self.last_out is None:
            if self.imu_count == 0:
                self.get_logger().warn('no IMU messages yet')
            self.imu_count = 0
            return
        gp, gr = (math.degrees(a) for a in self.last_out.gravity)
        fp, fr = (math.degrees(a) for a in self.last_out.specific_force)
        cp, cr = (math.degrees(a) for a in self.last_out.cmd)
        hz = self.imu_count / 0.5
        self.imu_count = 0
        self.get_logger().info(
            f'imu {hz:5.1f} Hz | gravity pitch {gp:+6.2f} roll {gr:+6.2f} | '
            f'specific-force pitch {fp:+6.2f} roll {fr:+6.2f} | '
            f'cmd pitch {cp:+6.2f} roll {cr:+6.2f} deg')

    def go_home(self):
        if self.servo_pub is not None:
            try:
                self.send_servos(self.ctrl.home.items(), duration=2.0)
            except Exception:   # context may already be shut down by Ctrl-C
                pass


def main():
    run_node(TrayLevelNode, cleanup=TrayLevelNode.go_home)


if __name__ == '__main__':
    main()
