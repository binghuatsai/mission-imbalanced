"""JetAuto Pro simulation with the SAME interface as the real robot:

  set_servos([(id, pulse), ...], duration)   ~ /ros_robot_controller/bus_servo/set_position
  cmd_vel(vx, vy, wz)                         ~ /controller/cmd_vel
  imu() -> (accel, gyro) in the IMU frame     ~ /imu_corrected

plus ground truth that the real robot does not have (tray tilt, ball position).

【中文導讀】
JetAutoSim 把 MuJoCo 包成「跟實體車一樣的介面」：
  set_servos([(id, pulse)], duration)  → 和 ROS 的 set_position 一樣用 pulse 和 duration
  cmd_vel(vx, vy, wz)                  → 和 /controller/cmd_vel 一樣
  imu()                                → 和 /imu_corrected 一樣，在 IMU 自己的座標，有雜訊
另外提供實體車量不到的「真實值」，拿來評分：
  tray_tilt()            托盤相對重力的真實傾角
  tray_specific_force()  托盤上的東西感受到的比力（推球的力）
  ball_in_tray()         球在托盤上的位置
step(duration) 讓時間往前走；每 1 ms 的物理步會更新伺服參考角度和底盤推力。
"""
import math
from collections import deque

import mujoco
import numpy as np

from .model import WHEELS, WHEEL_RADIUS, build_xml, quat_mul
from .terrain import HF_DEPTH
from .params import DEG_PER_PULSE, HOME_PULSES, SimParams

SERVO_IDS = (1, 2, 3, 4, 5)


def pulse_to_rad(pulse: float) -> float:
    return math.radians((500.0 - pulse) * DEG_PER_PULSE)


def rad_to_pulse(q: float) -> float:
    return 500.0 - math.degrees(q) / DEG_PER_PULSE


def tilt_from_up(u):
    """Same convention as code/tray_level_node.py: (pitch, roll) with Ry(pitch) Rx(roll) z || u."""
    return math.atan2(u[0], u[2]), math.atan2(-u[1], math.hypot(u[0], u[2]))


class _Servo:
    # 中文：一顆匯流排伺服的行為模型。
    #   1. 指令經過 latency 秒才生效（匯流排 + 韌體延遲）
    #   2. 生效後，參考角度在 duration 秒內從目前位置線性移到目標
    #   3. 參考角度的變化速度不超過 max_speed
    #   4. 目標只能是整數 pulse（解析度 0.24°）
    # 算出來的參考角度 ref 交給 MuJoCo 的 position 致動器（PD + 扭力上限）去追。
    """Bus servo: command arrives after `latency`, then the servo moves linearly to the
    target over `duration`, never faster than `max_speed`; positions are whole pulses."""

    def __init__(self, q0, latency, max_speed, jitter=0.0, rng=None):
        self.ref = q0
        self.start, self.target, self.t_start, self.duration = q0, q0, 0.0, 0.0
        self.queue = deque()
        self.latency, self.max_speed = latency, max_speed
        self.jitter, self.rng = jitter, rng
        self.t_last = -1.0

    def command(self, t, pulse, duration):
        pulse = int(round(min(max(pulse, 0), 1000)))
        t_eff = t + self.latency
        if self.jitter > 0:
            # 中文：隨機多延遲一點，但不會比前一個指令早到（匯流排上指令的順序不會亂）
            t_eff = max(t_eff + self.rng.uniform(0.0, self.jitter), self.t_last)
        self.t_last = t_eff
        self.queue.append((t_eff, pulse_to_rad(pulse), max(duration, 0.0)))

    def update(self, t, dt):
        while self.queue and self.queue[0][0] <= t:
            _, self.target, self.duration = self.queue.popleft()
            self.start, self.t_start = self.ref, t
        s = 1.0 if self.duration <= 0 else min(1.0, (t - self.t_start) / self.duration)
        want = self.start + (self.target - self.start) * s
        step = self.max_speed * dt
        self.ref += min(max(want - self.ref, -step), step)
        return self.ref


class JetAutoSim:
    def __init__(self, params: SimParams | None = None, seed: int = 0):
        self.p = params or SimParams()
        self.spin_wheels = True          # turn the wheel meshes (looks only); RL training sets False
        # 地形高度（隨機起伏地形依 seed 產生，所以每個 seed 的地面都不一樣）
        self.hf = self.p.terrain.heightfield(seed) if self.p.terrain is not None else None
        self.xml = build_xml(self.p, self.hf)
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        # 中文：平行光的陰影只算光源周圍 ±shadowclip × extent；extent 是整個模型（含路線）的大小，
        # 所以設成「約 ±1.5 m」：陰影每格約 0.7 mm，不會一格一格（燈跟著車走，見 model.py）。
        self.model.vis.map.shadowclip = 1.5 / max(self.model.stat.extent, 1e-3)
        self._load_heightfield()
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(seed)
        m = self.model
        self.jnt_q = [m.jnt_qposadr[m.joint(f'joint{i}').id] for i in SERVO_IDS]
        self.act_servo = [m.actuator(f'servo{i}').id for i in SERVO_IDS]
        self.act_drive = [m.actuator(n).id for n in ('drive_x', 'drive_y', 'drive_yaw')]
        self.base_id = m.body('base').id
        self.tray_id = m.body('tray').id
        self.tray_center_sid = m.site('tray_center').id
        self.has_ball = self.p.ball.enabled
        if self.has_ball:
            self.ball_q = m.jnt_qposadr[m.joint('ball').id]
            self.ball_v = m.jnt_dofadr[m.joint('ball').id]
        self.mass = float(m.body_subtreemass[self.base_id])
        self._terrain_group = np.array([0, 0, 1, 0, 0, 0], np.uint8)
        # 輪子外觀（只有外觀會轉，見 model.py）：body id、初始朝向、各輪的位置
        self.wheel_vis = [(m.body(f'wheelvis_{n}').id, m.body_quat[m.body(f'wheelvis_{n}').id].copy(),
                           xyz[0], xyz[1]) for n, (_, xyz) in WHEELS.items()]
        self.wheel_angle = np.zeros(len(self.wheel_vis))
        self._sens = {n: (m.sensor(n).adr[0], m.sensor(n).dim[0])
                      for n in ('imu_acc', 'imu_gyro', 'base_vel', 'tray_acc')}
        self.wheel_geoms = np.array([m.geom(f'wheel_{n}').id for n in WHEELS])
        self.is_wheel = np.zeros(m.ngeom, bool)
        self.is_wheel[self.wheel_geoms] = True
        self.servo_rng = np.random.default_rng(seed + 777)
        self.n_wheels_down = len(WHEELS)
        self.reset()

    # ------------------------------------------------------------ setup
    def _load_heightfield(self):
        """Write the terrain heights into the compiled model (MuJoCo wants 0..1 of the range)."""
        if self.hf is None:
            return
        H = self.hf[0]
        m = self.model
        hid = m.hfield('terrain').id
        rng = m.hfield_size[hid, 2]                        # HF_DEPTH + HF_TOP
        data = np.clip((H + HF_DEPTH) / rng, 0.0, 1.0)     # row = y, column = x
        adr, n = m.hfield_adr[hid], m.hfield_nrow[hid] * m.hfield_ncol[hid]
        m.hfield_data[adr:adr + n] = data.ravel()

    def ground_height(self, x, y):
        """Terrain height under (x, y) by casting a ray down (terrain geoms = group 2 only,
        so the tray, ball and robot are ignored)."""
        geomid = np.zeros(1, np.int32)
        d = mujoco.mj_ray(self.model, self.data, np.array([x, y, 1.0]), np.array([0, 0, -1.0]),
                          self._terrain_group, 1, -1, geomid)
        return 1.0 - d if d >= 0 else float('nan')

    def reset(self, pulses=HOME_PULSES, base_xy=(0.0, 0.0), yaw=0.0, ball_offset=(0.0, 0.0)):
        # 回到起點：手臂直接擺到 pulses 的姿勢，球放在盤子中心
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self.wheel_angle[:] = 0.0
        for bid, q0, _, _ in self.wheel_vis:
            m.body_quat[bid] = q0
        d.qpos[0:2] = base_xy
        d.qpos[3:7] = (math.cos(yaw / 2), 0, 0, math.sin(yaw / 2))
        sp = self.p.servo
        self.servos = {}
        for i, adr, a in zip(SERVO_IDS, self.jnt_q, self.act_servo):
            q = pulse_to_rad(pulses[i - 1])
            d.qpos[adr] = q
            d.ctrl[a] = q
            self.servos[i] = _Servo(q, sp.latency, math.radians(sp.max_speed_deg_s),
                                    sp.latency_jitter, self.servo_rng)
        mujoco.mj_forward(m, d)
        if self.has_ball:
            self.place_ball(ball_offset)
        self.v_cmd = np.zeros(3)      # vx, vy, wz requested
        self.v_ref = np.zeros(3)      # acceleration-limited reference
        self.v_int = np.zeros(3)
        mujoco.mj_forward(m, d)

    def place_ball(self, offset=(0.0, 0.0)):
        """Put the ball on the tray bottom, `offset` (x, y) m from the dish centre (tray frame)."""
        d = self.data
        R = d.xmat[self.tray_id].reshape(3, 3)
        c = d.site_xpos[self.tray_center_sid]
        pos = c + R @ np.array([offset[0], offset[1], self.p.ball.radius + 1e-4])
        d.qpos[self.ball_q:self.ball_q + 3] = pos
        d.qpos[self.ball_q + 3:self.ball_q + 7] = (1, 0, 0, 0)
        d.qvel[self.ball_v:self.ball_v + 6] = 0

    # ------------------------------------------------------------ robot-like API
    @property
    def time(self):
        return self.data.time

    def set_servos(self, id_pulse_pairs, duration):
        for i, pulse in id_pulse_pairs:
            self.servos[int(i)].command(self.data.time, pulse, duration)

    def servo_pulses(self):
        """Read-back like bus_servo/get_state (whole pulses)."""
        return {i: int(round(rad_to_pulse(self.data.qpos[a]))) for i, a in zip(SERVO_IDS, self.jnt_q)}

    def cmd_vel(self, vx=0.0, vy=0.0, wz=0.0):
        self.v_cmd[:] = (vx, vy, wz)

    def imu(self, noise=True):
        """(specific force m/s^2, angular rate rad/s) in the IMU frame, like /imu_corrected."""
        a0, n = self._sens['imu_acc']
        g0, _ = self._sens['imu_gyro']
        acc = self.data.sensordata[a0:a0 + n].copy()
        gyr = self.data.sensordata[g0:g0 + n].copy()
        if noise:
            acc += self.rng.normal(0, self.p.imu_accel_noise, 3)
            gyr += self.rng.normal(0, self.p.imu_gyro_noise, 3)
        return acc, gyr

    # ------------------------------------------------------------ ground truth
    def tray_tilt(self):
        # 托盤法向量先轉到「跟著車頭方向」的水平座標，再用和控制器相同的 tilt_from_up 算角度
        """True tray (pitch, roll) w.r.t. gravity, rad, in the tray_level_node convention
        (pitch about the lateral axis, + = front edge down; roll about the forward axis)."""
        n = self.data.xmat[self.tray_id].reshape(3, 3)[:, 2]      # tray normal, world
        yaw = self.base_pose()[1][2]
        c, s = math.cos(yaw), math.sin(yaw)
        n_h = np.array([c * n[0] + s * n[1], -s * n[0] + c * n[1], n[2]])   # heading frame
        return tilt_from_up(n_h)

    def tray_tilt_deg(self):
        return np.degrees(self.tray_tilt())

    def tray_specific_force(self):
        """Specific force at the tray centre in the tray frame (z = normal), m/s^2.
        An object on the tray 'feels' gravity along -f; the tray is ideal when f || normal."""
        a0, n = self._sens['tray_acc']
        return self.data.sensordata[a0:a0 + n].copy()

    def cam_in_tray(self):
        """Arm USB camera lens position in the tray frame (x fwd, y left, z up, from the plate centre), m.
        中文：手臂相機鏡頭在托盤座標的位置。模擬裡約 (−0.134, 0, 0.02)：在板子後緣再往後 3.4 cm、高 2 cm。"""
        R = self.data.xmat[self.tray_id].reshape(3, 3)
        c = self.data.site_xpos[self.tray_center_sid]
        return R.T @ (self.data.cam_xpos[self.model.camera('usb_cam').id] - c)

    def ball_in_tray(self):
        """Ball centre in the tray frame relative to the dish centre (x fwd, y left, z up), m."""
        if not self.has_ball:
            return np.full(3, np.nan)
        R = self.data.xmat[self.tray_id].reshape(3, 3)
        c = self.data.site_xpos[self.tray_center_sid]
        return R.T @ (self.data.qpos[self.ball_q:self.ball_q + 3] - c)

    def ball_on_tray(self, margin=0.02):
        b = self.ball_in_tray()
        t = self.p.tray
        if t.kind == 'plate':        # flat plate: off as soon as the centre passes an edge
            return bool(abs(b[2]) < 0.2 and abs(b[0]) < t.plate_hx + 0.005 and abs(b[1]) < t.plate_hy + 0.005)
        return bool(abs(b[2]) < 0.2 and np.hypot(b[0] / t.a, b[1] / t.b) < 1.0 + margin / t.b)

    def base_pose(self):
        """(x, y, z), (roll, pitch, yaw) of the chassis, world frame."""
        q = self.data.qpos[3:7]
        w, x, y, z = q
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return self.data.qpos[0:3].copy(), np.array([roll, pitch, yaw])

    # ------------------------------------------------------------ stepping
    def _drive(self, dt):
        # 中文：底盤速度控制（代替麥克納姆輪）。
        #   1. 指令速度先經過加速度限制，得到參考速度 v_ref
        #   2. 量車身自己座標的速度（velocimeter），算誤差
        #   3. PI 控制：推力 = 質量 × (kp·誤差 + ki·誤差積分)；積分項讓車子在斜坡上也能維持速度
        bp = self.p.base
        dv = bp.max_accel * dt
        self.v_ref[:2] += np.clip(self.v_cmd[:2] - self.v_ref[:2], -dv, dv)
        self.v_ref[2] += np.clip(self.v_cmd[2] - self.v_ref[2], -4 * dv, 4 * dv)
        v0, _ = self._sens['base_vel']
        v_body = self.data.sensordata[v0:v0 + 3]
        wz = self.data.qvel[5]                          # world yaw rate ~ chassis yaw rate
        err = np.array([self.v_ref[0] - v_body[0], self.v_ref[1] - v_body[1], self.v_ref[2] - wz])
        izz = 0.03
        # 中文：anti-windup（2026-12-05）。以前積分項在車子卡住時一直累積，壓過凸起後全部放出來，
        # 車子會從 0.1 m/s 暴衝到 0.5–0.6 m/s。實車是有編碼器的減速馬達，不會這樣。現在：
        #   1. 推力已經頂到上限、誤差又同方向時，積分停止累積（conditional integration）
        #   2. 積分項本身最多只能貢獻 max_force
        f_lim = self.p.base.max_force
        if bp.traction_by_contact:
            # 中文：著地的輪子越少，能推的力越小（扭轉、斜角上坡時會有輪子懸空）
            c = self.data.contact
            g = np.concatenate((c.geom1, c.geom2))
            self.n_wheels_down = len(set(g[self.is_wheel[g]].tolist())) if g.size else 0
            f_lim = f_lim * self.n_wheels_down / len(self.wheel_geoms)
        f_try = self.mass * (bp.drive_kp * err[:2] + bp.drive_ki * (self.v_int[:2] + err[:2] * dt))
        for k in range(2):
            if abs(f_try[k]) < f_lim or np.sign(err[k]) != np.sign(self.v_int[k] + 1e-12 * err[k]):
                self.v_int[k] += err[k] * dt
        i_max = f_lim / (self.mass * bp.drive_ki)
        self.v_int[:2] = np.clip(self.v_int[:2], -i_max, i_max)
        self.v_int[2] = np.clip(self.v_int[2] + err[2] * dt, -0.5, 0.5)
        fx, fy = np.clip(self.mass * (bp.drive_kp * err[:2] + bp.drive_ki * self.v_int[:2]), -f_lim, f_lim)
        if bp.lat_force_frac < 1.0:      # mecanum rollers slip sideways (e.g. down a bank)
            fy = float(np.clip(fy, -bp.lat_force_frac * f_lim, bp.lat_force_frac * f_lim))
        tz = izz * (bp.yaw_kp * err[2] + bp.yaw_ki * self.v_int[2])
        self.data.ctrl[self.act_drive] = (fx, fy, tz)

    def step(self, duration=None):
        """Advance by `duration` seconds (default: one physics step)."""
        m, d = self.model, self.data
        dt = m.opt.timestep
        n = 1 if duration is None else max(1, int(round(duration / dt)))
        half_bl = 0.5 * math.radians(self.p.servo.backlash_deg)
        for _ in range(n):
            for i, a, adr in zip(SERVO_IDS, self.act_servo, self.jnt_q):
                ref = self.servos[i].update(d.time, dt)
                if half_bl > 0:
                    # 中文：死區（背隙）：誤差在 ±half_bl 以內不出力，超過的部分才用 kp 推
                    q = d.qpos[adr]
                    e = ref - q
                    ref = q + math.copysign(max(abs(e) - half_bl, 0.0), e)
                d.ctrl[a] = ref
            self._drive(dt)
            mujoco.mj_step(m, d)
        if self.spin_wheels:                     # visual only; RL training turns it off (~15 % faster)
            self._spin_wheels(n * dt)

    def _spin_wheels(self, dt):
        """Turn the wheel meshes by mecanum inverse kinematics of the chassis velocity (looks only).

        中文：麥克納姆輪的逆運動學：輪子轉速 = (vx ∓ vy ∓ (lx+ly)·wz) / r。
        往前開（vx > 0）時，輪子繞車身的 +y 軸轉。只改外觀，不影響物理。"""
        v0, _ = self._sens['base_vel']
        vx, vy = self.data.sensordata[v0:v0 + 2]
        wz = self.data.qvel[5]
        for k, (bid, q0, x, y) in enumerate(self.wheel_vis):
            sx, sy = (1 if x > 0 else -1), (1 if y > 0 else -1)
            # X-pattern rollers: lf/rb get vx - vy, rf/lb get vx + vy (sign of vy only matters when strafing)
            w = (vx - sx * sy * vy - sy * (abs(x) + abs(y)) * wz) / WHEEL_RADIUS
            self.wheel_angle[k] += w * dt
            h = 0.5 * self.wheel_angle[k]
            self.model.body_quat[bid] = quat_mul((math.cos(h), 0.0, math.sin(h), 0.0), q0)
