#!/usr/bin/env python3
"""Tray leveling node for JetAuto Pro (ROS 2, rclpy).

The tray is mounted on the gripper and the arm holds a pose in which the
gripper points straight forward and horizontally. In that pose:
  * servo 4 (wrist pitch) tilts the tray about the base's lateral (y) axis -> tray pitch
  * servo 5 (wrist rotate) tilts the tray about the base's forward (x) axis -> tray roll

Modes (param `mode`):
  monitor    No servo commands. Prints tilt estimates. Use it to calibrate axes/signs.
  fixed      B0: hold the home pose, no compensation.
  gravity    B1: tray normal follows gravity (gyro + accel complementary filter).
  waiter     B2a: tray normal follows the measured specific force (low-pass accel),
             i.e. the "waiter trick": align with g - a instead of g.
  waiter_ff  B2b: gravity estimate + PLANNED base acceleration published by
             drive_profile.py (feedforward, can be sent ahead of time to hide servo lag).

Key fact: an accelerometer measures specific force f = a - g_vec. At rest it reads
"up" with magnitude 9.81. So B2a is simply "point the tray normal along the low-pass
filtered accelerometer vector", while B1 must REMOVE the acceleration, which needs
the gyro.

Level calibration: the IMU is not mounted perfectly level (~6 deg pitch measured on a
flat floor). Once, with the robot on a FLAT floor and still, run
  python3 tray_level_node.py --ros-args -p mode:=monitor -p calibrate:=true
This saves imu_level_calib.json next to the script; later runs load it, so trials may
start on a ramp. Every start also averages 2 s of stillness to remove gyro bias, so
keep the robot still for the first 2 s.

Run (on the robot):
  python3 tray_level_node.py --ros-args -p mode:=monitor
  python3 tray_level_node.py --ros-args -p mode:=gravity
Default home pose [500, 667, 14, 444, 875] = arm tucked over the body, gripper pointing
straight forward, fingers up/down to clamp the flat tray edge (servo 5 = 500 gives
fingers left/right instead, for a handle under the tray). Verified 2026-11-27.
"""
import json
import math
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Vector3Stamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

try:
    # Verified on the robot (2026-11-27): float64 duration [s], position[]{uint16 id, uint16 position}
    from ros_robot_controller_msgs.msg import ServoPosition, ServosPosition
    HAVE_SERVO_MSGS = True
except ImportError:
    HAVE_SERVO_MSGS = False

G = 9.81
PULSE_PER_DEG = 1000.0 / 240.0   # bus servo: 0-1000 pulses = 0-240 deg
PULSE_MIN, PULSE_MAX = 0, 1000


def axis_vec(spec: str) -> np.ndarray:
    """'x', '-y', 'z' ... -> unit row vector picking that IMU axis."""
    sign = -1.0 if spec.startswith('-') else 1.0
    v = np.zeros(3)
    v['xyz'.index(spec[-1])] = sign
    return v


def tilt_from_up(u: np.ndarray):
    """Return (pitch, roll) in rad so that Ry(pitch) @ Rx(roll) @ z_hat is parallel to u.

    Matches the serial chain: wrist pitch (about base y) then wrist rotate (about the
    rotated x axis). u is in base frame: x forward, y left, z up.
    """
    pitch = math.atan2(u[0], u[2])
    roll = math.atan2(-u[1], math.hypot(u[0], u[2]))
    return pitch, roll


def level_rotation(u: np.ndarray) -> np.ndarray:
    """Minimal rotation R with R @ u_hat = +z (keeps heading)."""
    u = u / np.linalg.norm(u)
    v, c = np.cross(u, np.array([0.0, 0.0, 1.0])), float(u[2])
    s2 = float(v @ v)
    if s2 < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 - c) / s2


class TrayLevelNode(Node):
    def __init__(self):
        super().__init__('tray_level')
        p = self.declare_parameter
        self.mode = p('mode', 'monitor').value
        imu_topic = p('imu_topic', '/imu_corrected').value   # calibrated, ~87 Hz
        servo_topic = p('servo_topic', '/ros_robot_controller/bus_servo/set_position').value
        accel_topic = p('planned_accel_topic', '/tray/planned_accel').value
        self.rate_hz = p('rate_hz', 50.0).value
        # URDF imu_joint has yaw -90 deg: base forward = IMU +y, base left = IMU -x.
        # Verified 2026-11-27 by lifting the nose / right side in monitor mode.
        fwd = p('imu_forward_axis', 'y').value
        left = p('imu_left_axis', '-x').value
        self.home_ids = list(p('home_ids', [1, 2, 3, 4, 5]).value)
        self.home_pulses = list(p('home_pulses', [500, 667, 14, 444, 875]).value)  # servo 5 = 875: fingers up/down to clamp the tray edge
        self.pitch_id = p('pitch_servo_id', 4).value
        self.roll_id = p('roll_servo_id', 5).value
        # angle = (500 - pulse) * 0.24 deg, positive = tilt forward (URDF joint axis +y).
        # Verified 2026-11-27: servo 4 pulse 398 -> 348 moved the gripper tip DOWN (front lower),
        # i.e. tilting the tray normal toward +x needs a SMALLER pulse -> pitch_sign = -1.
        self.pitch_sign = p('pitch_sign', -1.0).value
        # joint5 axis is -z of link5 (= -x of base in home pose) -> +roll needs pulse UP.
        # Verified 2026-11-27: pulse 500 -> 580 rotated the gripper clockwise seen from behind
        # (left finger up), matching the model -> roll_sign = +1.
        self.roll_sign = p('roll_sign', 1.0).value
        self.max_tilt = math.radians(p('max_tilt_deg', 20.0).value)
        self.max_rate = math.radians(p('max_rate_deg_s', 150.0).value)
        self.cf_tau = p('cf_tau', 1.0).value          # s, complementary filter
        self.lpf_hz = p('lpf_hz', 4.0).value          # Hz, waiter low-pass
        self.servo_duration = p('servo_duration', 0.03).value
        self.accel_timeout = p('planned_accel_timeout', 0.2).value
        # Others share this robot and may leave the arm anywhere: go home SLOWLY.
        self.home_duration = p('home_duration', 4.0).value
        self.settle_s = p('settle_s', self.home_duration + 1.0).value
        # Watchdog: stop commanding the arm if the IMU goes silent (happened 2026-11-27:
        # ros_robot_controller died mid-test and the node kept sending stale commands).
        self.imu_timeout = p('imu_timeout', 0.2).value
        self.last_imu_wall = None
        self.imu_lost = False
        self.calibrate = p('calibrate', False).value     # True: robot on FLAT floor -> save level ref
        self.calib_file = p('calib_file', os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 'imu_level_calib.json')).value
        self.still_s = p('still_s', 2.0).value           # s of stillness at startup

        # IMU frame -> nominal base frame (x fwd, y left, z up)
        x, y = axis_vec(fwd), axis_vec(left)
        self.M_nom = np.vstack([x, y, np.cross(x, y)])
        # Level correction: rotation taking the flat-floor accel direction to +z.
        self.R0 = np.eye(3)
        if not self.calibrate:
            self.load_level_calib()
        self.M = self.R0 @ self.M_nom
        # Startup stillness window: estimate gyro bias (and level ref if calibrate:=true)
        self.ready = False
        self.gyro_bias = np.zeros(3)
        self._reset_still()

        self.g_up = np.array([0.0, 0.0, 1.0])     # unit "up", base frame (B1 estimate)
        self.f_lpf = np.array([0.0, 0.0, G])      # low-pass specific force (B2a)
        self.a_plan = np.zeros(3)                 # planned base accel (B2b)
        self.a_plan_t = None
        self.last_imu_t = None
        self.cmd = np.zeros(2)                    # commanded (pitch, roll), rad
        self.imu_count = 0

        self.create_subscription(Imu, imu_topic, self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Vector3Stamped, accel_topic, self.on_plan, 10)
        self.pub_g = self.create_publisher(Vector3Stamped, '/tray/tilt_gravity', 10)
        self.pub_f = self.create_publisher(Vector3Stamped, '/tray/tilt_specific_force', 10)
        self.pub_cmd = self.create_publisher(Vector3Stamped, '/tray/tilt_cmd', 10)

        self.servo_pub = None
        if self.mode != 'monitor':
            if not HAVE_SERVO_MSGS:
                raise RuntimeError('ros_robot_controller_msgs not found: source ~/ros2_ws/install/setup.bash')
            if len(self.home_pulses) != len(self.home_ids):
                raise RuntimeError('Set home_pulses (one per home_ids) before moving the arm.')
            self.servo_pub = self.create_publisher(ServosPosition, servo_topic, 1)
            self.home = dict(zip(self.home_ids, self.home_pulses))
            self.send_servos(self.home.items(), duration=self.home_duration)

        self.t0 = self.now()
        self.create_timer(1.0 / self.rate_hz, self.on_timer)
        self.create_timer(0.5, self.print_status)
        self.get_logger().info(f'mode={self.mode}, imu={imu_topic}, servo={servo_topic}')

    # ---------- helpers ----------
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def load_level_calib(self):
        if not os.path.exists(self.calib_file):
            self.get_logger().warn(
                f'no level calibration ({self.calib_file}); tilt is relative to the raw IMU. '
                'Put the robot on a flat floor and run once with -p calibrate:=true')
            return
        with open(self.calib_file) as fh:
            data = json.load(fh)
        # Stored in the RAW IMU frame so it stays valid if the axis mapping changes.
        # Legacy files only have f_nom, which was recorded with the identity mapping (= raw IMU).
        a_hat = np.array(data.get('a_imu_hat', data.get('f_nom')))
        u = self.M_nom @ a_hat
        self.R0 = level_rotation(u)
        pitch, roll = (math.degrees(a) for a in tilt_from_up(u))
        self.get_logger().info(
            f"loaded level calibration from {data.get('time', '?')}: offset pitch "
            f"{pitch:+.2f} roll {roll:+.2f} deg")

    def _reset_still(self):
        self.still_t0 = None
        self.acc_sum = np.zeros(3)
        self.acc_sq = np.zeros(3)
        self.gyr_sum = np.zeros(3)
        self.still_n = 0

    def collect_still(self, t, a_imu, w_imu):
        """Average IMU while the robot sits still. Returns True when done."""
        if self.still_t0 is None:
            self.still_t0 = t
            self.get_logger().info(f'keep the robot STILL for {self.still_s:.1f} s ...')
        self.acc_sum += a_imu
        self.acc_sq += a_imu ** 2
        self.gyr_sum += w_imu
        self.still_n += 1
        if t - self.still_t0 < self.still_s:
            return False
        n = self.still_n
        a_mean = self.acc_sum / n
        a_std = np.sqrt(np.maximum(self.acc_sq / n - a_mean ** 2, 0.0))
        w_mean = self.gyr_sum / n
        if a_std.max() > 0.15 or abs(np.linalg.norm(a_mean) - G) > 1.0:
            self.get_logger().warn(f'robot moved (accel std {a_std.max():.3f} m/s^2), restarting')
            self._reset_still()
            return False
        self.gyro_bias = w_mean
        if self.calibrate:
            self.save_level_calib(a_mean)
            self.M = self.R0 @ self.M_nom
        self.get_logger().info(f'gyro bias {np.round(w_mean, 4)} rad/s, accel std {a_std.max():.3f}')
        return True

    def save_level_calib(self, a_imu):
        """Save the flat-floor accel direction (raw IMU frame) and set R0."""
        a_hat = a_imu / np.linalg.norm(a_imu)
        u = self.M_nom @ a_hat
        self.R0 = level_rotation(u)
        pitch, roll = (math.degrees(a) for a in tilt_from_up(u))
        with open(self.calib_file, 'w') as fh:
            json.dump({'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'a_imu_hat': a_hat.tolist(),
                       'pitch_deg': pitch, 'roll_deg': roll}, fh, indent=2)
        self.get_logger().info(
            f'saved level calibration to {self.calib_file}: offset pitch {pitch:+.2f} roll {roll:+.2f} deg')

    def send_servos(self, id_pulse_pairs, duration):
        """The ONLY place that talks to the arm."""
        msg = ServosPosition()
        msg.duration = float(duration)
        msg.position = [ServoPosition(id=int(i), position=int(round(pu))) for i, pu in id_pulse_pairs]
        self.servo_pub.publish(msg)

    def plan_fresh(self) -> bool:
        return self.a_plan_t is not None and self.now() - self.a_plan_t < self.accel_timeout

    def publish_tilt(self, pub, pitch, roll):
        m = Vector3Stamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.vector.x = math.degrees(roll)
        m.vector.y = math.degrees(pitch)
        pub.publish(m)

    # ---------- callbacks ----------
    def on_plan(self, msg: Vector3Stamped):
        self.a_plan = np.array([msg.vector.x, msg.vector.y, msg.vector.z])
        self.a_plan_t = self.now()

    def on_imu(self, msg: Imu):
        t = self.now()
        a_imu = np.array([msg.linear_acceleration.x, msg.linear_acceleration.y,
                          msg.linear_acceleration.z])
        w_imu = np.array([msg.angular_velocity.x, msg.angular_velocity.y,
                          msg.angular_velocity.z])
        self.imu_count += 1
        self.last_imu_wall = t
        if self.imu_lost:
            self.imu_lost = False
            self.get_logger().warn('IMU back')
        if not self.ready:
            self.ready = self.collect_still(t, a_imu, w_imu)
            return
        f = self.M @ a_imu
        w = self.M @ (w_imu - self.gyro_bias)
        if self.last_imu_t is None:
            self.last_imu_t = t
            self.g_up = f / np.linalg.norm(f)
            self.f_lpf = f.copy()
            return
        dt = min(max(t - self.last_imu_t, 1e-4), 0.1)
        self.last_imu_t = t

        # B1: gravity direction. Gyro propagation (vector fixed in world: dg/dt = -w x g),
        # slow correction toward accel with known planned acceleration removed.
        self.g_up = self.g_up - np.cross(w, self.g_up) * dt
        g_meas = f - (self.a_plan if self.plan_fresh() else 0.0)
        n = np.linalg.norm(g_meas)
        if 0.5 * G < n < 1.5 * G:            # ignore samples during hard jolts
            k = dt / (self.cf_tau + dt)
            self.g_up = (1 - k) * self.g_up + k * g_meas / n
        self.g_up /= np.linalg.norm(self.g_up)

        # B2a: first-order low-pass of the specific force
        alpha = 1.0 - math.exp(-2 * math.pi * self.lpf_hz * dt)
        self.f_lpf += alpha * (f - self.f_lpf)

    def on_timer(self):
        if self.last_imu_t is None:
            return
        if self.now() - self.last_imu_wall > self.imu_timeout:
            if not self.imu_lost:
                self.imu_lost = True
                self.get_logger().error(
                    f'IMU silent for > {self.imu_timeout:.2f} s: NOT sending servo commands '
                    '(is ros_robot_controller still running?)')
            return
        gp, gr = tilt_from_up(self.g_up)
        fp, fr = tilt_from_up(self.f_lpf)
        self.publish_tilt(self.pub_g, gp, gr)
        self.publish_tilt(self.pub_f, fp, fr)

        if self.mode == 'fixed' or self.mode == 'monitor':
            target = np.zeros(2)
        elif self.mode == 'gravity':
            target = np.array([gp, gr])
        elif self.mode == 'waiter':
            target = np.array([fp, fr])
        elif self.mode == 'waiter_ff':
            u = G * self.g_up + (self.a_plan if self.plan_fresh() else 0.0)
            target = np.array(tilt_from_up(u))
        else:
            raise ValueError(f'unknown mode {self.mode}')

        # Tray must tilt by the base tilt relative to the target "up":
        # target is expressed in base frame, so the tray rotates by exactly that angle.
        target = np.clip(target, -self.max_tilt, self.max_tilt)
        step = self.max_rate / self.rate_hz
        self.cmd += np.clip(target - self.cmd, -step, step)
        self.publish_tilt(self.pub_cmd, self.cmd[0], self.cmd[1])

        if self.servo_pub is None or self.now() - self.t0 < self.settle_s:
            return
        p4 = self.home[self.pitch_id] + self.pitch_sign * math.degrees(self.cmd[0]) * PULSE_PER_DEG
        p5 = self.home[self.roll_id] + self.roll_sign * math.degrees(self.cmd[1]) * PULSE_PER_DEG
        p4 = int(round(min(max(p4, PULSE_MIN), PULSE_MAX)))
        p5 = int(round(min(max(p5, PULSE_MIN), PULSE_MAX)))
        self.send_servos([(self.pitch_id, p4), (self.roll_id, p5)], self.servo_duration)

    def print_status(self):
        if self.last_imu_t is None:
            if self.imu_count == 0:
                self.get_logger().warn('no IMU messages yet')
            self.imu_count = 0
            return
        gp, gr = (math.degrees(a) for a in tilt_from_up(self.g_up))
        fp, fr = (math.degrees(a) for a in tilt_from_up(self.f_lpf))
        hz = self.imu_count / 0.5
        self.imu_count = 0
        self.get_logger().info(
            f'imu {hz:5.1f} Hz | gravity pitch {gp:+6.2f} roll {gr:+6.2f} | '
            f'specific-force pitch {fp:+6.2f} roll {fr:+6.2f} | '
            f'cmd pitch {math.degrees(self.cmd[0]):+6.2f} roll {math.degrees(self.cmd[1]):+6.2f} deg')

    def go_home(self):
        if self.servo_pub is not None:
            try:
                self.send_servos(self.home.items(), duration=2.0)
            except Exception:   # context may already be shut down by Ctrl-C
                pass


def main():
    rclpy.init()
    node = TrayLevelNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():      # a real error, not a SIGTERM-triggered shutdown
            raise
    finally:
        node.go_home()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
