"""Tray leveling logic WITHOUT ROS: shared by tray_level_node.py (robot) and sim/ (MuJoCo).

Moved out of tray_level_node.py on 2026-12-03; the algorithm is unchanged. Only numpy needed.

【中文導讀】
這個檔案是「托盤要轉幾度」的全部計算，不依賴 ROS，所以：
  * 實體車：tray_level_node.py 收到 ROS 的 IMU 訊息後呼叫這裡，再把結果送給伺服。
  * 模擬器：sim/jetauto_sim/episode.py 把 MuJoCo 的 IMU 讀值餵進來，結果送給模擬的伺服。
兩邊跑的是同一份程式，所以模擬裡比較出來的結果可以直接對應到實體車。
（2026-12-03 用 tray_test1 的真實 IMU 紀錄重播驗證過：拆出來之前和之後的輸出完全相同。）

資料流（每個函式在做什麼）：
  on_imu()   每收到一筆 IMU（約 87 Hz）：更新兩個估計
               g_up  = 「重力的上方向」在車身座標的單位向量（B1 用）
               f_lpf = 低通後的比力（加速度計讀值）（B2a 用）
  on_plan()  收到 drive_profile.py 規劃的車身加速度（B2b 前饋用）
  on_ball()  收到相機量到的球位置（B3 用；托盤座標，附上拍照的時間）
  on_timer() 每 20 ms（50 Hz）：依模式選出目標傾角 → 限制角度和轉速 → 換算成伺服 pulse

座標：車身座標 x 朝前、y 朝左、z 朝上。傾角用 (pitch, roll) 表示，單位 rad。

Usage:
    ctrl = TrayController(TrayControlConfig(mode='gravity'), calib=json.load(...), t0=now)
    ctrl.on_imu(t, accel_imu, gyro_imu)         # every IMU sample (raw IMU frame)
    ctrl.on_plan(t, accel_base)                 # optional, planned base accel (waiter_ff)
    out = ctrl.on_timer(t)                      # at rate_hz -> TimerOutput or None
    if out and out.pulses: send_servos(out.pulses.items(), cfg.servo_duration)

Modes:
  monitor    no servo commands, only tilt estimates
  fixed      B0: hold the home pose
  gravity    B1: tray normal follows gravity (gyro + accel complementary filter)
  waiter     B2a: tray normal follows the low-pass specific force ("waiter trick")
  waiter_ff  B2b: gravity estimate + PLANNED base acceleration (feedforward)
  ball       B3: B2b (or ball_base_mode) + ball-position PD from the camera (on_ball)

An accelerometer measures specific force f = a - g_vec (reads "up", 9.81 at rest).
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np

G = 9.81
PULSE_PER_DEG = 1000.0 / 240.0   # bus servo: 0-1000 pulses = 0-240 deg

PULSE_MIN, PULSE_MAX = 0, 1000
MODES = ('monitor', 'fixed', 'gravity', 'waiter', 'waiter_ff', 'ball')


# ---------------------------------------------------------------------------
# 小工具：座標軸、傾角、水平校正
# ---------------------------------------------------------------------------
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

    中文：給一個方向 u（例如「上」），算出托盤要先繞車身 y 軸轉 pitch、再繞 x 軸轉 roll，
    托盤的法向量才會和 u 平行。順序和手臂一樣：伺服 4 是 pitch，伺服 5 是 roll。
    pitch > 0：法向量往前倒 = 托盤前緣往下。
    """
    pitch = math.atan2(u[0], u[2])
    roll = math.atan2(-u[1], math.hypot(u[0], u[2]))
    return pitch, roll


def level_rotation(u: np.ndarray) -> np.ndarray:
    """Minimal rotation R with R @ u_hat = +z (keeps heading).

    中文：IMU 裝歪了約 6°。在平地上量到的加速度方向 u 本來應該是正上方 (0,0,1)，
    這個旋轉 R 把 u 轉回正上方（Rodrigues 公式，轉軸 = u × z）。之後每筆 IMU 都先乘上 R。
    """
    u = u / np.linalg.norm(u)
    v, c = np.cross(u, np.array([0.0, 0.0, 1.0])), float(u[2])
    s2 = float(v @ v)
    if s2 < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 - c) / s2


class _PrintLogger:
    """沒有 ROS logger 時（例如模擬）用 print 代替。"""
    def info(self, msg):
        print(f'[INFO] {msg}')

    def warn(self, msg):
        print(f'[WARN] {msg}')

    warning = warn

    def error(self, msg):
        print(f'[ERROR] {msg}')


@dataclass
class TrayControlConfig:
    """Same names and defaults as the ROS parameters of tray_level_node.py.

    中文：所有參數集中在這裡。tray_level_node.py 會把每一個欄位都宣告成同名的 ROS 參數，
    所以在車上用 `-p max_tilt_deg:=25.0` 改的就是這裡的值；模擬則直接建這個物件。
    """
    mode: str = 'monitor'
    rate_hz: float = 50.0
    # URDF imu_joint has yaw -90 deg: base forward = IMU +y, base left = IMU -x.
    # Verified 2026-11-27 by lifting the nose / right side in monitor mode.
    imu_forward_axis: str = 'y'
    imu_left_axis: str = '-x'
    home_ids: list = field(default_factory=lambda: [1, 2, 3, 4, 5])
    # 2026-12-04: tray tied on top of the two fingers (servo 5 = 500: fingers left/right);
    # the most level pose found on the robot. Old edge clamp: [500, 667, 14, 444, 875].
    home_pulses: list = field(default_factory=lambda: [500, 667, 14, 500, 500])
    pitch_servo_id: int = 4
    roll_servo_id: int = 5
    # angle = (500 - pulse) * 0.24 deg, positive = tilt forward (URDF joint axis +y).
    # Verified 2026-11-27: servo 4 pulse 398 -> 348 moved the gripper tip DOWN (front lower),
    # i.e. tilting the tray normal toward +x needs a SMALLER pulse -> pitch_sign = -1.
    pitch_sign: float = -1.0
    # joint5 axis is -z of link5 (= -x of base in home pose) -> +roll needs pulse UP.
    # Verified 2026-11-27: pulse 500 -> 580 rotated the gripper clockwise seen from behind
    # (left finger up), matching the model -> roll_sign = +1.
    roll_sign: float = 1.0
    max_tilt_deg: float = 20.0
    max_rate_deg_s: float = 150.0
    cf_tau: float = 1.0           # s, complementary filter
    lpf_hz: float = 4.0           # Hz, waiter low-pass
    # Keep this SHORTER than the command period (20 ms), or every move is replaced before it finishes.
    # 中文：叫伺服花多久走到（秒）。一定要比送指令的間隔（20 ms）短，不然每一步都還沒走完就被下一個指令蓋掉：
    # 2026-12-11 實測 0.03 → 手臂慢 0.27 s、只走 6 成；0.01 → 慢 0.14 s、走 9 成（ROBOT_DEFAULTS 用 0.01）。
    servo_duration: float = 0.03
    planned_accel_timeout: float = 0.2
    # Others share this robot and may leave the arm anywhere: go home SLOWLY.
    home_duration: float = 4.0
    settle_s: float = None        # default home_duration + 1
    # Watchdog: stop commanding the arm if the IMU goes silent (happened 2026-11-27:
    # ros_robot_controller died mid-test and the node kept sending stale commands).
    imu_timeout: float = 0.2
    calibrate: bool = False       # True: robot on FLAT floor -> compute level reference
    still_s: float = 2.0          # s of stillness at startup
    # ---- B3 (mode 'ball'): ball-position feedback from the arm camera ----
    # 中文：球位置回授的參數。增益由 ball_wn（閉迴路自然頻率）和 ball_zeta（阻尼比）決定，
    # 比直接調 kp、kd 直觀：kp = wn^2 / b、kd = 2 zeta wn / b，b = ball_k * g。
    ball_base_mode: str = 'waiter_ff'   # leveling underneath the ball loop
    ball_wn: float = 2.0          # rad/s, closed-loop natural frequency (GUESS, tuned in sim)
    ball_zeta: float = 0.8
    ball_k: float = 0.6           # ball accel = ball_k * g * tilt (hollow ball 3/5, solid 5/7)
    ball_max_tilt_deg: float = 8.0
    ball_act_delay: float = 0.08  # s, tilt command -> tray actually tilted (sim: 0.06-0.10)
    ball_meas_std: float = 0.004  # m, camera position noise (Kalman R)
    ball_accel_std: float = 0.1   # m/s^2, unmodelled ball accel normally (Kalman Q)
    ball_rim_x: float = 0.095     # m, half-length of the flat dish bottom along x (GUESS: tray a - rim)
    ball_rim_y: float = 0.065     # m, half-width along y (GUESS: tray b - rim)
    ball_timeout: float = 0.3     # s without a detection -> drop the ball term
    # Where B3 holds the ball, tray frame. 中文：B3 要讓球停在哪裡。相機看不到板子後面（x < -4.5 cm），
    # 目標往前移，球的前後左右才都看得到（2026-12-11 實測：球都是滾到看不到的地方才掉的）。
    # 預設 0 = 正中央，B4 訓練時也是 0。
    ball_target_x: float = 0.0    # m, + = forward
    ball_target_y: float = 0.0    # m, + = left

    def __post_init__(self):
        if self.settle_s is None:
            self.settle_s = self.home_duration + 1.0
        if self.mode not in MODES:
            raise ValueError(f'unknown mode {self.mode}')


class BallEstimator:
    """Ball position / velocity on the tray, with camera latency compensated.

    中文：相機量到的是「拍照當下」的球位置，送到控制器時已經晚了約 60 ms。
    這裡用卡爾曼濾波器（狀態 = 位置、速度，x 和 y 各一組）：
      * 量測進來時，先把濾波器推進到拍照的時間，再用量測修正
      * 要用的時候，再推進到「現在」
    推進時用「托盤相對比力方向的傾角」算球的加速度：a = b × (送出的托盤角度 − 比力的傾角)。
      * 送出的角度要晚 act_delay（伺服延遲）才生效
      * 比力的傾角包含斜坡、車子加減速，所以這些推球的力也被算進去
    控制時再多預測 act_delay，因為現在送的指令要那時才會生效（Smith predictor 的想法）。
    """

    def __init__(self, b, act_delay, meas_std, accel_std, rim=(0.095, 0.065)):
        self.b, self.act_delay = b, act_delay
        self.R = meas_std ** 2
        self.q = accel_std ** 2
        self.rim = np.array(rim, float)
        self.reset()

    def reset(self):
        self.t_f = None                 # time of the filter state
        self.X = np.zeros((2, 2))       # rows: position, velocity; columns: tray x, tray y
        self.P = np.eye(2)
        self.inputs = []                # [(t_effective, accel[2])], piecewise constant
        self.last_meas_t = None

    def add_input(self, t, tilt_pitch, tilt_roll):
        """Tray tilt relative to the specific-force direction, commanded at time t
        (acts act_delay later). + pitch = front down -> ball rolls +x;
        + roll = left side up -> ball rolls -y."""
        self.inputs.append((t + self.act_delay, np.array([self.b * tilt_pitch, -self.b * tilt_roll])))
        # keep ~1.5 s of history (detections arrive < ball_timeout + latency late)
        while len(self.inputs) > 2 and self.inputs[1][0] < t - 1.5:
            self.inputs.pop(0)

    def _accel_segments(self, t0, t1):
        """Split [t0, t1] where the (delayed) input changes: [(duration, accel)]."""
        segs, t, a = [], t0, np.zeros(2)
        for te, ae in self.inputs:
            if te <= t0:
                a = ae
            elif te < t1:
                segs.append((te - t, a))
                t, a = te, ae
        segs.append((t1 - t, a))
        return segs

    def _clip_rim(self, X):
        """The ball cannot roll past the rim: keep the position inside the flat bottom
        (ellipse) and drop the outward velocity.

        中文：球碰到盤緣會被推回來，但模型裡沒有盤緣。不加這個限制的話，
        估測會「穿過」盤緣跑到 10 cm 外，控制器就往錯的方向推。"""
        p = X[0] / self.rim
        r = math.hypot(p[0], p[1])
        if r > 1.0:
            X[0] = X[0] / r
            n = p / self.rim
            n = n / (np.linalg.norm(n) + 1e-12)     # outward normal of the ellipse
            vn = float(X[1] @ n)
            if vn > 0:
                X[1] = X[1] - vn * n
        return X

    def _propagate(self, X, P, t0, t1):
        X = X.copy()
        P = None if P is None else P.copy()          # P = None: state only (estimate)
        for h, a in self._accel_segments(t0, t1):
            if h <= 0:
                continue
            X[0] += X[1] * h + 0.5 * a * h * h
            X[1] += a * h
            if P is not None:
                F = np.array([[1.0, h], [0.0, 1.0]])
                Q = self.q * np.array([[h ** 3 / 3, h ** 2 / 2], [h ** 2 / 2, h]])
                P = F @ P @ F.T + Q
        return self._clip_rim(X), P

    def on_meas(self, t_capture, xy):
        z = np.asarray(xy, float)
        if self.t_f is None:
            self.t_f = t_capture
            self.X = np.vstack([z, np.zeros(2)])
            self.P = np.diag([self.R, 0.1 ** 2])
        elif t_capture < self.t_f:
            return                      # older than what we already used
        else:
            self.X, self.P = self._propagate(self.X, self.P, self.t_f, t_capture)
            self.t_f = t_capture
            K = self.P[:, 0] / (self.P[0, 0] + self.R)        # gain for H = [1, 0]
            self.X += np.outer(K, z - self.X[0])
            self.P = self.P - np.outer(K, self.P[0, :])
            self.X = self._clip_rim(self.X)
        self.last_meas_t = t_capture

    def estimate(self, t):
        """(position[2], velocity[2]) at time t, or None before the first detection."""
        if self.t_f is None:
            return None
        X, _ = self._propagate(self.X, None, self.t_f, max(t, self.t_f))
        return X[0], X[1]


@dataclass
class TimerOutput:
    """on_timer() 的回傳值：兩種估計、目前的指令，以及這次要送的伺服 pulse。"""
    gravity: tuple                # (pitch, roll) rad, B1 estimate
    specific_force: tuple         # (pitch, roll) rad, B2a estimate
    cmd: tuple                    # (pitch, roll) rad, rate-limited command
    pulses: dict = None           # {servo_id: pulse} to send now, or None
    ball_est: tuple = None        # B3: estimated ball (x, y, vx, vy) now, tray frame, or None
    ball_tilt: tuple = (0.0, 0.0)  # B3: (pitch, roll) rad added by the ball loop


class TrayController:
    """托盤水平控制器本體（沒有 ROS）。

    t0：啟動時間。cfg.settle_s 秒之內不送伺服指令（實體車要等手臂慢慢回到 home pose）。
    calib：imu_level_calib.json 的內容（水平校正）；None 表示不校正。
    """

    def __init__(self, cfg: TrayControlConfig, calib: dict = None, t0: float = 0.0, log=None):
        self.cfg = cfg
        self.log = log or _PrintLogger()
        # IMU 座標 → 車身座標，分兩步：
        #   M_nom：IMU 板子轉了 −90°，所以車頭 = IMU +y、車子左邊 = IMU −x（三列分別挑出 x、y、z）
        #   R0   ：水平校正，抵消 IMU 裝歪的約 6°
        #   M = R0 @ M_nom，之後每筆 IMU 讀值都乘上 M
        x, y = axis_vec(cfg.imu_forward_axis), axis_vec(cfg.imu_left_axis)
        self.M_nom = np.vstack([x, y, np.cross(x, y)])      # IMU frame -> nominal base frame
        self.R0 = np.eye(3)                                  # level correction
        self.new_calib = None                                # filled when calibrate=True finishes
        if not cfg.calibrate:
            self.set_level_calib(calib)
        self.M = self.R0 @ self.M_nom
        self.ready = False
        self.gyro_bias = np.zeros(3)
        self._reset_still()

        self.g_up = np.array([0.0, 0.0, 1.0])     # unit "up", base frame (B1 estimate)
        self.f_lpf = np.array([0.0, 0.0, G])      # low-pass specific force (B2a)
        self.a_plan = np.zeros(3)                 # planned base accel (B2b)
        self.a_plan_t = None
        self.last_imu_t = None
        self.last_imu_wall = None
        self.imu_lost = False
        self.cmd = np.zeros(2)                    # commanded (pitch, roll), rad
        # 中文：額外加在目標上的傾角（B4 residual RL 用；預設 0，不影響其他方法）
        self.residual = np.zeros(2)               # extra (pitch, roll) target, rad
        self.ball = BallEstimator(cfg.ball_k * G, cfg.ball_act_delay, cfg.ball_meas_std,
                                  cfg.ball_accel_std, (cfg.ball_rim_x, cfg.ball_rim_y)) if cfg.mode == 'ball' else None
        self.t0 = t0
        self.home = dict(zip(cfg.home_ids, cfg.home_pulses))
        if len(cfg.home_pulses) != len(cfg.home_ids):
            raise ValueError('Set home_pulses (one per home_ids) before moving the arm.')

    # ---------- calibration ----------
    def set_level_calib(self, data):
        if not data:
            self.log.warn('no level calibration; tilt is relative to the raw IMU. '
                          'Put the robot on a flat floor and run once with calibrate=true')
            return
        # Stored in the RAW IMU frame so it stays valid if the axis mapping changes.
        # Legacy files only have f_nom, which was recorded with the identity mapping (= raw IMU).
        a_hat = np.array(data.get('a_imu_hat', data.get('f_nom')))
        u = self.M_nom @ a_hat
        self.R0 = level_rotation(u)
        self.M = self.R0 @ self.M_nom
        pitch, roll = (math.degrees(a) for a in tilt_from_up(u))
        self.log.info(f"loaded level calibration from {data.get('time', '?')}: offset pitch "
                      f"{pitch:+.2f} roll {roll:+.2f} deg")

    def _make_level_calib(self, a_imu):
        """Flat-floor accel direction (raw IMU frame) -> R0 and a dict to save."""
        a_hat = a_imu / np.linalg.norm(a_imu)
        u = self.M_nom @ a_hat
        self.R0 = level_rotation(u)
        pitch, roll = (math.degrees(a) for a in tilt_from_up(u))
        self.new_calib = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'a_imu_hat': a_hat.tolist(),
                          'pitch_deg': pitch, 'roll_deg': roll}
        self.log.info(f'level calibration: offset pitch {pitch:+.2f} roll {roll:+.2f} deg')

    # ---------- startup stillness ----------
    # 啟動後的前 still_s 秒車子要靜止：平均陀螺儀讀值當作 bias（陀螺儀靜止時不是 0），
    # 如果 calibrate=True，也用平均的加速度方向做水平校正。中途車子動了就重來。
    def _reset_still(self):
        self.still_t0 = None
        self.acc_sum = np.zeros(3)
        self.acc_sq = np.zeros(3)
        self.gyr_sum = np.zeros(3)
        self.still_n = 0

    def _collect_still(self, t, a_imu, w_imu):
        """Average IMU while the robot sits still. Returns True when done."""
        if self.still_t0 is None:
            self.still_t0 = t
            self.log.info(f'keep the robot STILL for {self.cfg.still_s:.1f} s ...')
        self.acc_sum += a_imu
        self.acc_sq += a_imu ** 2
        self.gyr_sum += w_imu
        self.still_n += 1
        if t - self.still_t0 < self.cfg.still_s:
            return False
        n = self.still_n
        a_mean = self.acc_sum / n
        a_std = np.sqrt(np.maximum(self.acc_sq / n - a_mean ** 2, 0.0))
        w_mean = self.gyr_sum / n
        if a_std.max() > 0.15 or abs(np.linalg.norm(a_mean) - G) > 1.0:
            self.log.warn(f'robot moved (accel std {a_std.max():.3f} m/s^2), restarting')
            self._reset_still()
            return False
        self.gyro_bias = w_mean
        if self.cfg.calibrate:
            self._make_level_calib(a_mean)
            self.M = self.R0 @ self.M_nom
        self.log.info(f'gyro bias {np.round(w_mean, 4)} rad/s, accel std {a_std.max():.3f}')
        return True

    # ---------- inputs ----------
    def on_ball(self, t_capture, x, y):
        """Ball position from the camera, tray frame relative to the dish centre (m),
        with the IMAGE CAPTURE time. NaN = ball not found in this image."""
        if self.ball is None or not (math.isfinite(x) and math.isfinite(y)):
            return
        self.ball.on_meas(t_capture, (x, y))

    def on_plan(self, t, a_base):
        self.a_plan = np.asarray(a_base, float).copy()
        self.a_plan_t = t

    def plan_fresh(self, t) -> bool:
        return self.a_plan_t is not None and t - self.a_plan_t < self.cfg.planned_accel_timeout

    def on_imu(self, t, a_imu, w_imu):
        """每筆 IMU 呼叫一次。a_imu = 加速度計（比力，m/s^2），w_imu = 陀螺儀（rad/s），都是 IMU 原始座標。"""
        a_imu = np.asarray(a_imu, float)
        w_imu = np.asarray(w_imu, float)
        self.last_imu_wall = t
        if self.imu_lost:
            self.imu_lost = False
            self.log.warn('IMU back')
        if not self.ready:
            self.ready = self._collect_still(t, a_imu, w_imu)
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
        # 中文（互補濾波器）：
        #   1. 陀螺儀積分：車身轉了 w·dt，「上」在車身座標裡就反方向轉，g_up -= (w × g_up)·dt。
        #      反應快，但 bias 會讓它慢慢漂移。
        #   2. 加速度計修正：靜止時加速度計量到的就是「上」，但車子在加速時會被加速度污染。
        #      所以每次只往加速度計的方向拉一點點（時間常數 cf_tau = 1 s），
        #      短時間信陀螺儀，長時間信加速度計。
        #   3. 如果知道規劃的加速度（B2b），先從加速度計讀值扣掉，修正會更準。
        #   4. 讀值大小離 1 g 太遠（撞到凸起）就不用它修正。
        self.g_up = self.g_up - np.cross(w, self.g_up) * dt
        g_meas = f - (self.a_plan if self.plan_fresh(t) else 0.0)
        n = np.linalg.norm(g_meas)
        if 0.5 * G < n < 1.5 * G:            # ignore samples during hard jolts
            k = dt / (self.cfg.cf_tau + dt)
            self.g_up = (1 - k) * self.g_up + k * g_meas / n
        self.g_up /= np.linalg.norm(self.g_up)

        # B2a: first-order low-pass of the specific force
        # 中文：waiter trick。托盤上的東西感受到的「重力」其實是 −f（重力加上慣性力），
        # 所以讓托盤法向量對齊 f 本身就好。只做一階低通（lpf_hz = 4 Hz）去掉雜訊，
        # 缺點是地面震動也會被照單全收（模擬裡在搓衣板上看得到）。
        alpha = 1.0 - math.exp(-2 * math.pi * self.cfg.lpf_hz * dt)
        self.f_lpf += alpha * (f - self.f_lpf)

    # ---------- output ----------
    def on_timer(self, t, now_wall=None):
        """Call at rate_hz. Returns None until the IMU is running or when it went silent.

        中文：每 20 ms 呼叫一次。步驟：
          1. watchdog：IMU 超過 imu_timeout 沒資料就停止送指令（11/27 斷電那次學到的）
          2. 依模式選目標傾角 target = (pitch, roll)
          3. 限制最大角度（max_tilt_deg，伺服 5 的行程只夠 ±25°）和最大轉速（max_rate_deg_s）
          4. 換算成伺服 pulse：home + 方向 × 角度 × (1000/240)
        """
        c = self.cfg
        if self.last_imu_t is None:
            return None
        now_wall = t if now_wall is None else now_wall
        if now_wall - self.last_imu_wall > c.imu_timeout:
            if not self.imu_lost:
                self.imu_lost = True
                self.log.error(f'IMU silent for > {c.imu_timeout:.2f} s: NOT sending servo commands '
                               '(is ros_robot_controller still running?)')
            return None
        gp, gr = tilt_from_up(self.g_up)
        fp, fr = tilt_from_up(self.f_lpf)

        # 各模式的目標（都是「托盤法向量要對齊哪個方向」，在車身座標表示）：
        #   fixed     B0：不轉，維持 home pose
        #   gravity   B1：對齊重力的上方向 g_up
        #   waiter    B2a：對齊量到的比力 f_lpf（重力 + 慣性力）
        #   waiter_ff B2b：對齊 G·g_up + 規劃加速度（不用等量到，所以沒有低通的延遲）
        #   ball      B3：上面其中一種（ball_base_mode，預設 B2b）+ 球位置 PD 的額外傾角
        level_mode = c.ball_base_mode if c.mode == 'ball' else c.mode
        if level_mode in ('fixed', 'monitor'):
            target = np.zeros(2)
        elif level_mode == 'gravity':
            target = np.array([gp, gr])
        elif level_mode == 'waiter':
            target = np.array([fp, fr])
        else:  # waiter_ff
            u = G * self.g_up + (self.a_plan if self.plan_fresh(t) else 0.0)
            target = np.array(tilt_from_up(u))

        ball_est, ball_tilt = None, np.zeros(2)
        if self.ball is not None:
            ball_est, ball_tilt = self._ball_loop(t)
            target = target + ball_tilt
        target = target + self.residual

        # Tray must tilt by the base tilt relative to the target "up":
        # target is expressed in base frame, so the tray rotates by exactly that angle.
        max_tilt = math.radians(c.max_tilt_deg)
        target = np.clip(target, -max_tilt, max_tilt)
        step = math.radians(c.max_rate_deg_s) / c.rate_hz
        self.cmd += np.clip(target - self.cmd, -step, step)
        if self.ball is not None:
            # 中文：記下「托盤相對比力方向的傾角」= 推球的力，給估測器預測球怎麼滾。
            self.ball.add_input(t, self.cmd[0] - fp, self.cmd[1] - fr)

        # 角度 → pulse：伺服 0–1000 對應 0–240°，所以 1° = 1000/240 ≈ 4.17 pulse。
        # pitch_sign = −1：托盤前緣往下（pitch > 0）要讓伺服 4 的 pulse 變小（已在車上驗證）。
        pulses = None
        if c.mode != 'monitor' and t - self.t0 >= c.settle_s:
            p4 = self.home[c.pitch_servo_id] + c.pitch_sign * math.degrees(self.cmd[0]) * PULSE_PER_DEG
            p5 = self.home[c.roll_servo_id] + c.roll_sign * math.degrees(self.cmd[1]) * PULSE_PER_DEG
            pulses = {c.pitch_servo_id: int(round(min(max(p4, PULSE_MIN), PULSE_MAX))),
                      c.roll_servo_id: int(round(min(max(p5, PULSE_MIN), PULSE_MAX)))}
        return TimerOutput((gp, gr), (fp, fr), (float(self.cmd[0]), float(self.cmd[1])), pulses,
                           ball_est, (float(ball_tilt[0]), float(ball_tilt[1])))

    def _ball_loop(self, t):
        """B3: PD on the estimated ball state -> extra tray tilt (pitch, roll), rad.

        中文：球在 +x（前面）就把托盤前緣抬起來（pitch 變負），讓球往回滾；
        速度項（kd）讓球在回到中心前先減速，不會來回晃。
        roll 的方向相反：roll 正 = 左邊往上 = 球往右（−y）滾，所以球在 +y 時 roll 要變正。
        超過 ball_timeout 沒看到球，就不加這一項（球掉了或被擋住）。
        """
        c, est = self.cfg, self.ball
        if est.last_meas_t is None or t - est.last_meas_t > c.ball_timeout:
            if est.t_f is not None:
                est.reset()
            return None, np.zeros(2)
        # 預測到 t + act_delay：現在算出來的指令要那時才會讓托盤真的轉過去
        pos, vel = est.estimate(t + c.ball_act_delay)
        b = c.ball_k * G
        kp, kd = c.ball_wn ** 2 / b, 2 * c.ball_zeta * c.ball_wn / b
        lim = math.radians(c.ball_max_tilt_deg)
        ex, ey = pos[0] - c.ball_target_x, pos[1] - c.ball_target_y
        pitch = float(np.clip(-(kp * ex + kd * vel[0]), -lim, lim))
        roll = float(np.clip(kp * ey + kd * vel[1], -lim, lim))
        now_pos, now_vel = est.estimate(t)          # for the log: the estimate for NOW
        return (float(now_pos[0]), float(now_pos[1]), float(now_vel[0]), float(now_vel[1])), \
            np.array([pitch, roll])
