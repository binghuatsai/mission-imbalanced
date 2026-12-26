"""All tunable numbers of the simulation in one place.

Values marked GUESS have not been measured on the real robot yet.

【中文】模擬的所有參數都在這裡，標 GUESS 的還沒量過，量到之後改這裡就好。
  TrayParams   托盤（橢圓盤）的尺寸和重量
  BallParams   球
  ServoParams  伺服模型（剛性、阻尼、扭力上限、延遲、最快轉速）
  BaseParams   底盤的速度控制器
  SimParams    以上全部 + 時間步長、IMU 雜訊、IMU 安裝偏差
"""
from dataclasses import dataclass, field

# bus servo: 0..1000 pulses = 0..240 deg, angle = (500 - pulse) * 0.24 deg for joints 2..5
# (positive = tilt forward / URDF joint direction). Verified on the robot 2026-11-27.
DEG_PER_PULSE = 0.24
# 2026-12-04: tray tied ON TOP of the two fingers (servo 5 = 500: fingers left/right); the most level
# pose found on the real robot. Old mount (tray edge clamped, fingers up/down): (500, 667, 14, 444, 875).
HOME_PULSES = (500, 667, 14, 500, 500)
HOME_PULSES_EDGE = (500, 667, 14, 444, 875)   # old mount ('edge')


@dataclass
class TrayParams:
    # 托盤座標：x 沿著夾爪往前、y 往左、z 是托盤法向量。a、b 是橢圓的兩個半軸。
    # White oval dish clamped at its edge by the gripper (see results/usb_cam.png).
    # kind = 'dish'（橢圓盤，有斜邊）或 'plate'（平的壓克力板，沒有邊，球滾出邊緣就掉）
    kind: str = 'plate'          # 2026-12-04: the robot currently carries the flat acrylic plate
    # mount = 'top'（綁在兩根手指上面，2026-12-04 起）或 'edge'（舊的：夾指上下夾住托盤邊緣）
    mount: str = 'top'
    mount_home: tuple = (500, 667, 14, 500, 500)   # 'top': the tray is level at this pose (no sag)
    mount_forward: float = 0.03  # 'top': tray centre this far ahead of the fingertips, m (user, 2026-12-04)
    mount_gap: float = 0.0       # 'top': nothing between fingertips and tray (user, 2026-12-04)
    # 2026-12-05: on the real robot the LONG side (31 cm) runs left/right, the short side (20 cm) forward
    # 中文：實體車上板子的長邊（31 cm）是左右方向、短邊（20 cm）是前後方向；相機剛好在板子後緣。
    plate_hx: float = 0.10     # plate half-length along the gripper (forward), m (measured: 20 cm)
    plate_hy: float = 0.155    # plate half-width (left/right), m (measured: 31 cm)
    plate_thickness: float = 0.003   # GUESS acrylic thickness, m
    plate_mass: float = 0.22   # GUESS: 31 x 20 cm x 3 mm acrylic (1.19 g/cm^3)
    a: float = 0.13            # GUESS semi-axis along the gripper (forward), m
    b: float = 0.10            # GUESS semi-axis lateral, m
    rim_width: float = 0.035   # GUESS width of the sloped rim (along the slope), m
    rim_angle_deg: float = 35  # GUESS rim slope
    thickness: float = 0.004
    mass: float = 0.12         # GUESS kg
    clamp_depth: float = 0.015  # how far the tray edge sits inside the fingers, m
    friction: float = 0.6

    @property
    def centre_x(self):
        """Dish / plate centre along tray x, measured from the clamp point."""
        return (self.plate_hx if self.kind == 'plate' else self.a) - self.clamp_depth


@dataclass
class BallParams:
    # 2026-12-05: a 40 mm ping-pong ball (user confirmed). 中文：40 mm 乒乓球，2.7 g，薄殼空心。
    radius: float = 0.02       # m (ITTF: 40 mm)
    mass: float = 0.0027       # kg (ITTF: 2.7 g)
    hollow: bool = True        # thin shell: I = 2/3 m r^2 (solid: 2/5 m r^2)
    rolling_friction: float = 5e-5   # m, rolling resistance (GUESS: celluloid/ABS on acrylic)
    # 中文：彈跳。restitution = 反彈速度 / 撞擊速度。乒乓球掉在球桌上約 0.87（ITTF：30.5 cm 落下彈到 23 cm）；
    # 綁在伺服上的 3 mm 壓克力板會吸收一些，所以先猜 0.8，之後用「從固定高度丟到板子上」量。
    restitution: float = 0.8   # GUESS on the acrylic plate (measure: drop height vs bounce height)
    # 中文：接觸的時間常數。2.7 g 的球配上很小的阻尼，時間常數太短（< 0.01 s）會數值不穩、球被彈飛；
    # 0.02 s 時實際量到的反彈係數和設定值一致（0.6→0.63、0.8→0.82、0.9→0.89，從 10 cm 落下測）。
    contact_timeconst: float = 0.02  # s; < 0.01 s is unstable with this light ball and low damping
    # (the ball-tray friction is TrayParams.friction: the ball geom has priority, see model.ball_xml)
    enabled: bool = True


@dataclass
class ServoParams:
    # 伺服 = 「指令延遲 + 依 duration 線性移動的參考角度」+「PD 力矩（kp, kv）」+ 扭力上限。
    # kp 用實體車 home pose 的下垂量（2.6°）對過；kv 還是猜的，要用階梯響應來對。
    # Position servo = interpolated reference + stiff PD actuator + gearbox armature.
    kp: float = 40.0           # N m / rad; gives 2.6 deg home-pose sag like the real arm (readback [497,662,12,440])
    kv: float = 1.0            # N m s / rad; GUESS: ~25 % overshoot on a 5 deg step (measure the real step!)
    armature: float = 0.003    # kg m^2 reflected rotor inertia (GUESS)
    damping: float = 0.05      # joint viscous friction
    frictionloss: float = 0.02  # N m Coulomb friction (GUESS, see BAM paper)
    torque_big: float = 3.4    # N m, 35 kg cm servos (joints 1-4)
    torque_wrist: float = 1.5  # N m, joint 5 (GUESS)
    latency: float = 0.010     # s, bus + servo firmware (GUESS: measure with a step)
    max_speed_deg_s: float = 300.0   # GUESS no-load speed (HTD-35H spec: 0.18 s / 60 deg = 333 deg/s at 11.1 V)
    # 2026-12-09 (B4 v3 DR). 中文：每個指令再多 0–latency_jitter 秒的隨機延遲（Python/ROS/USB 的時間抖動）；
    # backlash_deg = 死區寬度：目標和實際角度差在 ±backlash/2 以內時不出力（齒輪背隙 + 伺服本身的死區）。
    latency_jitter: float = 0.0  # s, extra random delay per command (GUESS)
    backlash_deg: float = 0.0    # deg, total dead band (GUESS; cheap bus servos ~0.5-1 deg)


@dataclass
class BaseParams:
    # 底盤不模擬麥克納姆輪，而是用 PI 控制器直接推車身去追 cmd_vel（見 robot.py 的 _drive）。
    extra_mass: float = 0.0    # kg added to the chassis (battery etc. if URDF is light)
    # 中文：2026-12-05 改硬：實車是有編碼器的減速馬達，速度環很硬。舊值 (10, 30) 在凸起前會卡住、
    # 過了之後暴衝到指令的 4–10 倍。現在 ωn = √ki = 25 rad/s、ζ = kp / (2√ki) = 1（臨界阻尼），加 anti-windup。
    drive_kp: float = 50.0     # 1/s, velocity loop gain (force = mass * gain * error)
    drive_ki: float = 625.0    # 1/s^2 -> wn 25 rad/s, zeta 1
    yaw_kp: float = 10.0      # 1/s (torque = Izz * gain * error)
    yaw_ki: float = 30.0
    max_force: float = 25.0    # N, ~ mu * m * g
    max_torque: float = 3.0    # N m
    max_accel: float = 1.0     # m/s^2 limit on the velocity reference (GUESS)
    wheel_solref: tuple = (0.01, 0.8)   # soft tyre contact (time const, damping ratio)
    # 2026-12-09. 中文：輪子離地時推力跟著變小（最大推力 × 著地輪數 / 4）：扭轉、斜角上坡時兩輪懸空，
    # 以前還是照吃滿推力。lat_force_frac：側向最大推力的比例（< 1 = 麥克納姆輪在側傾坡上會往下滑）。
    traction_by_contact: bool = True
    lat_force_frac: float = 1.0


@dataclass
class SimParams:
    tray: TrayParams = field(default_factory=TrayParams)
    ball: BallParams = field(default_factory=BallParams)
    servo: ServoParams = field(default_factory=ServoParams)
    base: BaseParams = field(default_factory=BaseParams)
    terrain: object = None             # a terrain.Course, or None = flat plane
    timestep: float = 0.001
    imu_mount_pitch_deg: float = 0.0   # real robot: ~6.1 deg (see imu_level_calib.json)
    imu_accel_noise: float = 0.05      # m/s^2 std
    imu_gyro_noise: float = 0.003      # rad/s std
