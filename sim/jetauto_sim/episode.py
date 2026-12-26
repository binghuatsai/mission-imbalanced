"""One trial = the real experiment procedure, in simulation:

  1. robot on the flat start area, arm in home pose; level the home pose under load
     (README Step 2: "if the tray is not level, adjust home_pulses[3]")
  2. startup stillness (gyro bias, level calibration of the 6 deg IMU mount offset)
  3. drive_profile.py-style trapezoid over the course while code/tray_control.py
     (the SAME code as tray_level_node.py) runs with the robot's timing:
     IMU 87 Hz, controller 50 Hz, servo duration 0.03 s.

【中文導讀】一次 trial 完全照實體車的實驗流程：
  1. 把 home pose 調到「托盤載重後是水平的」（伺服 4、5 各調幾個 pulse，對應 README Step 2）
  2. 靜止：先做一次水平校正（模擬 IMU 也裝歪 6.1°），再讓控制器估 gyro bias
  3. 照 drive_profile.py 的梯形速度沿著路徑開（pure pursuit 追路徑，可以轉彎），同時跑 code/tray_control.py
     （和實體車同一份程式；IMU 87 Hz、控制 50 Hz、伺服 duration 0.03 s 都和實體車一樣）
  4. 每 20 ms 記錄一筆：車身位置、托盤真實傾角、有效傾角、球的位置、控制器指令
  5. result() 算評分指標
"""

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .courses import COURSES
from .terrain import Course
from .params import DEG_PER_PULSE, HOME_PULSES, HOME_PULSES_EDGE, SimParams
from .robot import JetAutoSim

CODE_DIR = Path(__file__).resolve().parents[2] / 'code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
from tray_control import TrayControlConfig, TrayController  # noqa: E402
from b4_runtime import PREVIEW_D, Governor  # noqa: E402  (shared with the robot's b4_node.py)

IMU_HZ = 87.0
LOOKAHEAD = 0.25       # m, pure pursuit look-ahead distance
MODES = ('fixed', 'gravity', 'waiter', 'waiter_ff', 'ball', 'ball_slow')
MODE_LABEL = {'fixed': 'B0 fixed', 'gravity': 'B1 gravity', 'waiter': 'B2a waiter',
              'waiter_ff': 'B2b waiter+ff', 'ball': 'B3 ball PD', 'ball_slow': 'B3s ball+slow',
              'rl': 'B4 residual RL'}
# 中文：「方法」→ tray_control.py 的 mode。B3s、B4 的托盤部分都是 B3（ball），差別在速度和額外傾角。
CTRL_MODE = {'ball_slow': 'ball', 'rl': 'ball'}
# B3s 的規則：前方（或車底下）的地面高低差超過 dh，就把速度降到 v_slow
SLOW_RULE = {'v_slow': 0.15, 'dh': 0.004, 'horizon': 0.4}
# terrain preview: distances along the path from the FRONT axle (rear axle is ~0.195 m behind)
TRACK_Y = 0.086         # m, half the distance between left and right wheels
FRONT_AXLE = 0.097      # m, front axle ahead of the chassis centre


def trapezoid(distance, v_max, a_max):
    """Same as code/drive_profile.py: (t_acc, t_cruise, v_peak) for a rest-to-rest move."""
    if distance <= v_max ** 2 / a_max:
        v_peak = math.sqrt(distance * a_max)
        return v_peak / a_max, 0.0, v_peak
    t_acc = v_max / a_max
    return t_acc, (distance - v_max * t_acc) / v_max, v_max


FAST_HOLD_S = 0.3         # s of the startup hold that fast_start still simulates


class Profile:
    # 梯形速度曲線：等加速 → 等速 → 等減速。__call__(t) 回傳 (速度, 加速度)。
    def __init__(self, distance, v_max, a_max, start):
        self.t_acc, self.t_cruise, self.v_peak = trapezoid(distance, v_max, a_max)
        self.t_move = 2 * self.t_acc + self.t_cruise
        self.a_max, self.start = a_max, start

    def __call__(self, t):
        """(velocity, acceleration) at sim time t."""
        tau = t - self.start
        if 0.0 <= tau < self.t_move:
            if tau < self.t_acc:
                return self.a_max * tau, self.a_max
            if tau < self.t_acc + self.t_cruise:
                return self.v_peak, 0.0
            return self.a_max * (self.t_move - tau), -self.a_max
        return 0.0, 0.0

    @property
    def end(self):
        return self.start + self.t_move


@dataclass
class TrialConfig:
    # 一次 trial 的設定：哪個地形、哪個方法、多快。預設值和 COMMANDS.md 的實驗設定一樣。
    course: object = 'grand'      # a name in COURSES, or a terrain.Course (random courses for RL)
    mode: str = 'gravity'
    tray: str = 'plate'           # 'plate' (flat acrylic 31 x 20 cm, on the robot now) or 'dish' (oval, with a rim)
    # 'top' = tray tied on top of the fingers (now); 'edge' = the OLD setup before 2026-12-04
    # (edge clamped, home 444/875, plate 24 x 18 cm), to replay policies trained on it (b4_v1)
    mount: str = 'top'
    speed: float = 0.2            # m/s, v_max of the trapezoid
    a_max: float = 0.5            # m/s^2, like drive_profile.py
    preview: float = 0.1          # s, planned accel sent early (waiter_ff)
    max_tilt_deg: float = 25.0    # COMMANDS.md test settings
    max_rate_deg_s: float = 120.0
    level_home: bool = True       # trim servo 4/5 home pulses so the loaded tray is level
    imu_mount_pitch_deg: float = 6.1
    # simulated arm camera -> ball position (B3). GUESSES until ball_tracker.py is measured.
    # 中文：模擬相機的量測：每秒 cam_fps 張，延遲 cam_latency 秒，誤差 cam_noise 公尺，
    # 每張有 cam_dropout 的機率找不到球。
    cam_fps: float = 25.0
    cam_latency: float = 0.06
    cam_noise: float = 0.003
    cam_dropout: float = 0.05
    # 中文：相機幾乎從側面看球時，前後方向（托盤 x）比左右方向難判斷，誤差要乘上這個倍數
    cam_noise_x_factor: float = 1.0
    # 2026-12-05 camera geometry (GUESS until ball_calib.py runs on the robot). The camera sits at the
    # plate's back edge, ~ball height, looking forward: ball depth comes from its apparent size,
    # so the error grows ~ distance^2; lateral error ~ distance. Balls too far to the side of the
    # camera's horizontal field of view (near the back corners) are not seen.
    # 中文：相機在板子後緣、差不多和球一樣高、往前看。前後距離 d 靠球的視覺大小估，誤差 ∝ d²；
    # 左右誤差 ∝ d；球在相機視野（水平 64°，fovy 50° × 4:3）外面（靠近後面兩個角落）就看不到。
    cam_depth_model: bool = True
    cam_hfov_deg: float = 64.0
    # 2026-12-09: distances are now measured from the real lens position (sim.cam_in_tray(), ~3.4 cm
    # behind the plate's back edge, 2 cm up), not from the back edge. 0.134 m = the plate centre, so the
    # error at the centre is unchanged. 中文：距離改成從鏡頭量（鏡頭在後緣再往後 3.4 cm）。
    cam_ref_dist: float = 0.134   # m: cam_noise is the error at this distance from the lens
    # 中文：近距離盲區。相機略朝上（約 8°），球中心離鏡頭不到約 6.7 cm 時，球的下緣就被畫面底部切掉，
    # 半徑量不準（ball_tracker.py 這時送 NaN）。另外球要「整顆」在水平視野內才算看得到。
    cam_min_dist: float = 0.067   # m, lens -> ball centre (GUESS from the sim geometry; measure with ball_calib.py)
    cam_jitter: float = 0.0       # s, extra random delay per frame
    # 中文：IMU 延遲。原廠 ros_robot_controller 用 sleep(0.01) 的迴圈發布 IMU、時間戳是發布時間 → 0–10 ms
    imu_delay: float = 0.0        # s, each IMU sample reaches the controller 0..imu_delay late
    # 中文：home 調水平的誤差（pulse）。實車是用肉眼調的，加上 B3 沒有積分項，固定的傾斜會讓球停在偏的位置。
    home_trim: tuple = (0, 0)     # pulses added to servo 4 / 5 after leveling
    # speed: 'profile' = time-based trapezoid like drive_profile.py (B0-B3);
    #        'governor' = distance-based, speed = speed * scale (scale from the B3s rule or the RL policy),
    #        limited by a_max and by the distance left to stop at the end of the course
    # 中文：快速開局（只給 RL 訓練用，TrayBallEnv 會打開）。省掉「車子靜止不動」的模擬時間，見 Episode.reset()。
    # compare.py、run.py、check_*.py 都用預設的 False，所以評估結果不受影響。
    fast_start: bool = False
    speed_ctrl: str = 'profile'
    slow_rule: dict | None = None
    policy: str | None = None     # B4 ('rl'): folder with model.zip + vecnormalize.pkl
    policy_numpy: bool = False    # B4: run the exported policy_np.npz (what the robot runs) instead of SB3
    seed: int = 0
    ctrl_overrides: dict = field(default_factory=dict)


class Episode:
    def __init__(self, cfg: TrialConfig, params: SimParams | None = None, quiet=True):
        self.cfg = cfg
        p = params or SimParams()
        self.course = cfg.course if isinstance(cfg.course, Course) else COURSES[cfg.course]
        self.path = self.course.path
        p.terrain = self.course
        p.imu_mount_pitch_deg = cfg.imu_mount_pitch_deg
        p.tray.kind = cfg.tray
        if cfg.mount == 'edge':
            p.tray.mount = 'edge'
            p.tray.plate_hx, p.tray.plate_hy = 0.12, 0.09
            p.tray.plate_mass, p.tray.plate_thickness = 0.12, 0.004
        p.base.max_accel = max(p.base.max_accel, 3.0)   # the trapezoid sets the accel, not the base
        self.p = p
        self.quiet = quiet
        self.sim = JetAutoSim(p, seed=cfg.seed)
        self.hmap = None                             # fine height map for the terrain preview (lazy)
        self.home = list(HOME_PULSES_EDGE if p.tray.mount == 'edge' else HOME_PULSES)
        self.reset()
        if cfg.mode == 'rl' and cfg.policy:
            from .rl_env import PolicyAgent           # (import here: rl_env imports this module)
            self.agent = PolicyAgent(cfg.policy, use_numpy=cfg.policy_numpy)

    # ------------------------------------------------------------ setup
    def _log(self, msg):
        if not self.quiet:
            print(msg)

    def _level_home(self):
        # 中文：裝上托盤後手臂會下垂（模擬約 2.4°）。真車的做法是微調 home_pulses，
        # 這裡自動做：量托盤傾角 → 換算成 pulse → 調伺服 4（pitch）和 5（roll），重複到水平為止。
        """Adjust servo 4 / 5 home pulses until the loaded tray is level (integer pulses)."""
        sim, fast = self.sim, self.cfg.fast_start
        for _ in range(1 if fast else 3):
            sim.reset(self.home)
            sim.step(0.6 if fast else 0.8)
            pitch, roll = sim.tray_tilt_deg()
            d4 = round(pitch / DEG_PER_PULSE)      # front down (+pitch) -> larger pulse lifts it
            d5 = round(-roll / DEG_PER_PULSE)
            if d4 == 0 and d5 == 0:
                break
            self.home[3] += d4
            self.home[4] += d5
        self._log(f'level home pose: {self.home} (tray pitch {pitch:+.2f} roll {roll:+.2f} deg)')

    def reset(self):
        c = self.cfg
        if c.level_home:
            self._level_home()
        home = list(self.home)                       # self.home stays the level pose
        home[3] += int(c.home_trim[0])
        home[4] += int(c.home_trim[1])
        self.home_used = home
        sim = self.sim
        sim.reset(home)
        sim.step(0.6 if c.fast_start else 0.5)       # arm sag + ball settle
        self.cam_lens = sim.cam_in_tray()
        quiet_log = _QuietLog(self.quiet)
        # level calibration on the flat start area (the real robot does this once, saved to json)
        cal = TrayController(TrayControlConfig(mode='monitor', calibrate=True, still_s=1.0),
                             t0=sim.time, log=quiet_log)
        if c.fast_start:
            self._still_imu(cal, sim.time - 1.2, sim.time)
        else:
            t_end = sim.time + 1.2
            next_imu = sim.time
            while sim.time < t_end:
                if sim.time >= next_imu:
                    cal.on_imu(sim.time, *sim.imu())
                    next_imu += 1 / IMU_HZ
                sim.step()
        self.calib = cal.new_calib
        ov = dict(c.ctrl_overrides)
        if self.p.tray.kind == 'plate':              # B3 estimator: the "rim" is the plate edge
            ov.setdefault('ball_rim_x', self.p.tray.plate_hx)
            ov.setdefault('ball_rim_y', self.p.tray.plate_hy)
        cc = TrayControlConfig(mode=CTRL_MODE.get(c.mode, c.mode), home_pulses=list(home), max_tilt_deg=c.max_tilt_deg,
                               max_rate_deg_s=c.max_rate_deg_s, home_duration=0.0, settle_s=0.0, **ov)
        # 中文：快速開局：假裝已經靜止了 still_s − FAST_HOLD_S 秒，最後 FAST_HOLD_S 秒照常模擬
        # （讓相機延遲、IMU 延遲的佇列和卡爾曼濾波器有時間進入正常狀態）。
        skip = cc.still_s - FAST_HOLD_S if c.fast_start else 0.0
        self.t0 = sim.time - skip
        self.ctrl = TrayController(cc, calib=self.calib, t0=self.t0, log=quiet_log)
        if skip > 0:
            self._still_imu(self.ctrl, self.t0, sim.time)
        # stillness window (still_s) + margin, then drive
        self.profile = Profile(self.course.length, c.speed, c.a_max,
                               start=self.t0 + cc.still_s + 0.5)
        self.s_proj = 0.0                            # where the robot is along the path
        self.t_stop = self.profile.end + 1.5
        # speed governor (B3s / B4)
        self.slow_rule = c.slow_rule or (SLOW_RULE if c.mode == 'ball_slow' else None)
        self.governed = c.speed_ctrl == 'governor' or self.slow_rule is not None or c.mode == 'rl'
        self.speed_scale = 1.0                       # set by the RL env before each step
        self.preview_ds = 0.0                        # m, map/odometry error of the terrain preview
        self.preview_drift = 0.0                     # + this fraction of the distance driven (odometry drift)
        self.gov = Governor()
        self.v_gov, self.a_gov = 0.0, 0.0
        self.t_arrive = None
        if self.governed:
            self.t_stop = self.profile.start + 4 * self.course.length / c.speed + 5.0   # time-out
        self.next_imu = sim.time
        self.next_ctrl = sim.time
        self.ctrl_dt = 1.0 / cc.rate_hz
        self.cam_rng = np.random.default_rng(c.seed + 4242)
        self.next_cam = sim.time
        self.cam_queue = []                          # [(deliver_time, capture_time, x, y)]
        self.last_imu = (np.array([0.0, 0.0, 9.81]), np.zeros(3))
        self.imu_rng = np.random.default_rng(c.seed + 4343)
        self.imu_queue = []                          # [(deliver_time, (acc, gyro))]
        # B4: agent(ep) is called every agent_every control ticks once driving has started;
        # it sets ep.speed_scale and ep.ctrl.residual (see rl_env.py)
        self.agent = None
        self.agent_every = 2
        self.tick = 0
        self.ball_lost_t = None
        # 中文：控制器開始動伺服之前（水平校正 + 靜止估 gyro bias，約 2 s），球固定在板子中心，之後才放開。
        # 實車也是等 B3 開始作用才把球放上去；不然 home 只要歪 1°，球在這 2 s 就滾下去了。
        self.t_release = self.t0 + cc.still_s
        self.ball_held = True
        self.last_out = None
        self.f_tray = None
        self.rows = []
        self.done = False

    def _still_imu(self, ctrl, t_from, t_to):
        """Feed `ctrl` the IMU stream of a robot standing still from t_from to t_to without stepping
        the physics (fast_start). 中文：車子靜止時，每筆 IMU 只差在雜訊，所以不必跑物理，
        直接用現在的姿勢重複取樣（雜訊每次不同），統計上和真的等那幾秒一樣。"""
        w0 = self.sim.imu(noise=False)[1]            # leftover chassis wobble: a still gyro reads only noise
        for t in np.arange(t_from, t_to + 1e-9, 1 / IMU_HZ):
            acc, gyr = self.sim.imu()
            ctrl.on_imu(float(t), acc, gyr - w0)

    # ------------------------------------------------------------ run
    def step_control(self):
        # 中文：往前走一個控制週期（20 ms）。中間每 1 ms 一步物理，每 1/87 s 餵一筆 IMU 給控制器；
        # 走完後：送 cmd_vel、送規劃加速度（提前 preview 秒，和 drive_profile.py 一樣）、
        # 呼叫 on_timer() 拿伺服指令、記錄一筆資料。
        """Advance one controller period (20 ms) with IMU at 87 Hz in between."""
        sim, ctrl, c = self.sim, self.ctrl, self.cfg
        t_target = self.next_ctrl + self.ctrl_dt
        if self.ball_held and sim.has_ball:
            if sim.time < self.t_release:
                sim.place_ball((0.0, 0.0))               # hold the ball until the controller is active
            else:
                self.ball_held = False
        while sim.time < t_target - 1e-9:
            if sim.time >= self.next_imu:
                sample = sim.imu()
                delay = self.imu_rng.uniform(0.0, c.imu_delay) if c.imu_delay > 0 else 0.0
                t_del = max(sim.time + delay, self.imu_queue[-1][0] if self.imu_queue else 0.0)
                self.imu_queue.append((t_del, sample))
                self.next_imu += 1 / IMU_HZ
            while self.imu_queue and self.imu_queue[0][0] <= sim.time + 1e-12:
                # 中文：IMU 讀值晚 delay 秒才送到控制器（時間戳是送到的時間，和實車一樣）
                self.last_imu = self.imu_queue.pop(0)[1]
                ctrl.on_imu(sim.time, *self.last_imu)
            if sim.time >= self.next_cam:
                self._camera_capture()
                self.next_cam += 1 / c.cam_fps
            while self.cam_queue and self.cam_queue[0][0] <= sim.time:
                _, t_cap, bx, by = self.cam_queue.pop(0)
                ctrl.on_ball(t_cap, bx, by)              # what ball_tracker.py will publish
            sim.step()
        self.next_ctrl = t_target
        t = sim.time
        if self.agent is not None and t >= self.profile.start and self.tick % self.agent_every == 0:
            self.agent(self)
        self.tick += 1
        if self.governed:
            v = self._governor(t)
            wz = self._pure_pursuit(v)
            sim.cmd_vel(v, 0.0, wz)
            # the speed is decided now, so the "plan" is the acceleration just chosen (no preview)
            ctrl.on_plan(t, [self.a_gov, v ** 2 * self.path.curvature(self.s_proj), 0.0])
        else:
            v, _ = self.profile(t)
            wz = self._pure_pursuit(v)
            sim.cmd_vel(v, 0.0, wz)
            # planned acceleration in the base frame, `preview` s ahead (what drive_profile.py publishes):
            #   x: along the path (trapezoid), y: centripetal v^2 * curvature (+ = left turn)
            # 中文：B2b 的前饋。轉彎時多了一個向心加速度 v²κ，指向彎道內側（左轉 = +y）。
            v_a, a_ahead = self.profile(t + c.preview)
            kappa = self.path.curvature(self.s_proj + v * c.preview)
            ctrl.on_plan(t, [a_ahead, v_a ** 2 * kappa, 0.0])
        out = ctrl.on_timer(t)
        if out is not None:
            self.last_out = out
            if out.pulses:
                sim.set_servos(out.pulses.items(), ctrl.cfg.servo_duration)
        self._record(t, v)
        if t >= self.t_stop:
            self.done = True

    def _governor(self, t):
        """Distance-based speed command (B3s / B4).

        中文：速度 = 最高速 × scale（B3s 由規則決定、B4 由 RL 決定），再加兩個限制：
          * 加減速不超過 a_max
          * 不能快到在終點前停不下來：v ≤ sqrt(2 a_max × 剩下的距離)
        到終點停好之後再等 1.5 s 結束（和 profile 模式一樣）。"""
        c = self.cfg
        if t < self.profile.start:
            self.a_gov = 0.0
            return 0.0
        rem = self.course.length - self.s_proj
        scale = self._slow_rule_scale() if self.slow_rule else self.speed_scale
        self.v_gov = self.gov.step(self.ctrl_dt, scale, rem, c.speed, c.a_max)
        self.a_gov = self.gov.a
        if self.t_arrive is None and rem <= 0.03 and self.v_gov <= 1e-6:
            self.t_arrive = t
            self.t_stop = t + 1.5
        return self.v_gov

    def _height(self, x, y):
        H, lo, res = self.hmap
        i = np.clip(np.rint((np.asarray(y) - lo[1]) / res).astype(int), 0, H.shape[0] - 1)
        j = np.clip(np.rint((np.asarray(x) - lo[0]) / res).astype(int), 0, H.shape[1] - 1)
        return H[i, j]

    def terrain_preview(self, exact=False):
        """Ground height (m) along the left / right wheel tracks around PREVIEW_D from the front axle,
        relative to the ground under the chassis centre. Shape (2, len(PREVIEW_D)): [left, right].
        Each value is the sample with the largest |height| in its 5 cm cell (1 cm sampling),
        so a 2 cm wide cable is never missed.

        中文：地形預覽。沿著路徑，在左右輪的軌跡上，從後輪後面一點到前輪前方 0.6 m，
        每 5 cm 一格，每格取 5 個點（間隔 1 cm）裡高低差最大的那個（減掉車子中心底下的地面高度）。
        實體車上要從已知的場地地圖或深度相機得到；模擬裡直接查 1 cm 的高度圖。"""
        if self.hmap is None:
            self.hmap = self.course.height_map(self.cfg.seed)
        x0, y0, _ = self.path.pose(self.s_proj)
        h0 = float(self._height(x0, y0))
        sub = np.arange(-0.02, 0.021, 0.01)
        ds = (PREVIEW_D[:, None] + sub[None, :]).ravel()
        # preview_ds: localisation error along the path (B4 training randomises it: on the real robot
        # the preview comes from the course map + odometry). 中文：定位誤差，地圖查表的位置會偏一點。
        s_look = self.s_proj if exact else self.s_proj + self.preview_ds + self.preview_drift * self.s_proj
        poses = np.array([self.path.pose(s_look + FRONT_AXLE + d) for d in ds])
        nx, ny = -np.sin(poses[:, 2]), np.cos(poses[:, 2])          # left normal
        out = np.empty((2, len(PREVIEW_D)))
        for j, side in enumerate((1, -1)):
            h = self._height(poses[:, 0] + side * TRACK_Y * nx, poses[:, 1] + side * TRACK_Y * ny) - h0
            h = h.reshape(len(PREVIEW_D), len(sub))
            out[j] = h[np.arange(len(PREVIEW_D)), np.argmax(np.abs(h), axis=1)]
        return out

    def _slow_rule_scale(self):
        """B3s: slow down to v_slow while the ground under or just ahead of the wheels is uneven."""
        r = self.slow_rule
        h = self.terrain_preview()[:, PREVIEW_D <= r['horizon']]
        uneven = np.any(h.max(axis=1) - h.min(axis=1) > r['dh'])
        return r['v_slow'] / self.cfg.speed if uneven else 1.0

    def cam_visible(self, b):
        """Can the arm camera see the ball at b (tray frame)? The whole ball must be inside the
        horizontal field of view, and the ball must not be closer than cam_min_dist to the lens
        (its bottom is cut off by the image border there).

        中文：相機看不看得到球：球要整顆在水平視野內，而且離鏡頭不能太近（太近球的下緣被畫面切掉）。"""
        c = self.cfg
        if not (c.cam_depth_model and self.p.tray.kind == 'plate'):
            return True
        d = b[0] - self.cam_lens[0]                        # lens -> ball centre, forward
        if d < c.cam_min_dist:
            return False
        half = math.atan2(abs(b[1] - self.cam_lens[1]), d) + math.atan2(self.p.ball.radius, d)
        return math.degrees(half) <= c.cam_hfov_deg / 2

    def _camera_capture(self):
        """Simulated arm camera + ball tracker: true ball position (tray frame) at capture time,
        plus noise; delivered cam_latency (+ jitter) s later; NaN when the ball is not found."""
        c, sim = self.cfg, self.sim
        t = sim.time
        x = y = float('nan')
        if sim.ball_on_tray() and self.cam_rng.random() >= c.cam_dropout:
            b = sim.ball_in_tray()
            sx, sy = c.cam_noise * c.cam_noise_x_factor, c.cam_noise
            if c.cam_depth_model and self.p.tray.kind == 'plate':
                k = max(b[0] - self.cam_lens[0], 0.01) / c.cam_ref_dist   # distance from the lens
                sx, sy = sx * k * k, sy * k
            if self.cam_visible(b):
                x, y = b[:2] + self.cam_rng.normal(0, 1, 2) * np.array([sx, sy])
        t_del = t + c.cam_latency
        if c.cam_jitter > 0:
            t_del += self.cam_rng.uniform(0.0, c.cam_jitter)
        self.cam_queue.append((t_del, t, float(x), float(y)))

    def _pure_pursuit(self, v):
        """Steering for path following: aim at the path point LOOKAHEAD m ahead.

        中文：pure pursuit。找路徑上離車子最近的點（s_proj），往前 LOOKAHEAD 公尺取一個目標點，
        算它在車身座標的方位角 alpha；走一段圓弧剛好經過目標點需要的角速度 = 2 v sin(alpha) / L。
        """
        pos, rpy = self.sim.base_pose()
        self.s_proj = self.path.project(pos[0], pos[1], s_hint=self.s_proj)
        tx, ty, _ = self.path.pose(self.s_proj + LOOKAHEAD)
        yaw = rpy[2]
        dx, dy = tx - pos[0], ty - pos[1]
        alpha = math.atan2(-math.sin(yaw) * dx + math.cos(yaw) * dy, math.cos(yaw) * dx + math.sin(yaw) * dy)
        return float(np.clip(2.0 * v * math.sin(alpha) / LOOKAHEAD, -1.5, 1.5))

    def _record(self, t, v_cmd):
        sim = self.sim
        pos, rpy = sim.base_pose()
        tp, tr = sim.tray_tilt_deg()
        # low-pass the specific-force VECTOR (5 Hz) before taking angles: during bump jolts
        # the raw vector can point anywhere (even downward), which made angles meaningless
        f_raw = sim.tray_specific_force()
        if self.f_tray is None:
            self.f_tray = f_raw.copy()
        self.f_tray += (1 - math.exp(-2 * math.pi * 5.0 * self.ctrl_dt)) * (f_raw - self.f_tray)
        f = self.f_tray
        # "effective tilt": the in-plane part of the specific force is what rolls the ball.
        # Express it as the static tilt that would give the same push: atan(f_xy / g).
        # (Using f_z instead of g breaks during jolts, when f_z can even become negative.)
        eff_p = math.degrees(math.atan2(f[0], 9.81))
        eff_r = math.degrees(math.atan2(-f[1], 9.81))
        b = sim.ball_in_tray()
        on = sim.ball_on_tray()
        if not on and self.ball_lost_t is None and t > self.profile.start:
            self.ball_lost_t = t - self.profile.start
            self._log(f'ball fell off at {self.ball_lost_t:.2f} s after start, s = {self.s_proj:.2f} m')
        out = self.last_out
        cmd = np.degrees(out.cmd) if out else (np.nan, np.nan)
        est = np.degrees(out.gravity) if out else (np.nan, np.nan)
        best = out.ball_est if (out and out.ball_est) else (np.nan,) * 4
        btilt = np.degrees(out.ball_tilt) if out else (0.0, 0.0)
        px, py, _ = self.path.pose(self.s_proj)
        path_err = math.hypot(pos[0] - px, pos[1] - py)
        self.rows.append((t - self.profile.start, self.s_proj, pos[0], pos[1], path_err, v_cmd,
                          *np.degrees(rpy[:2]), tp, tr, eff_p, eff_r, b[0], b[1], float(on),
                          cmd[0], cmd[1], est[0], est[1], best[0], best[1], btilt[0], btilt[1]))

    def run(self):
        while not self.done:
            self.step_control()
        return self.result()

    # ------------------------------------------------------------ results
    # 每 20 ms 記錄的欄位：t 從開始開車算起、s 沿路徑的距離、path_err 偏離路徑多遠
    COLS = ('t', 's', 'x', 'y', 'path_err', 'v_cmd', 'base_roll', 'base_pitch', 'tray_pitch', 'tray_roll',
            'eff_pitch', 'eff_roll', 'ball_x', 'ball_y', 'ball_on', 'cmd_pitch', 'cmd_roll',
            'est_pitch', 'est_roll', 'ball_est_x', 'ball_est_y', 'ball_tilt_pitch', 'ball_tilt_roll')

    def log(self):
        a = np.array(self.rows)
        return {k: a[:, i] for i, k in enumerate(self.COLS)}

    def result(self):
        # 評分指標（都只算開始開車之後）：
        #   tilt_rms / tilt_max  托盤相對重力的傾角（B1 想讓它變小）
        #   eff_rms / eff_max    有效傾角 = 推球的力換算成的角度（B2 真正想讓它變小）
        #   ball_lost            球有沒有掉下托盤、什麼時候掉
        #   ball_max_cm          球離盤子中心最遠多少
        L = self.log()
        m = L['t'] >= 0                        # from drive start
        on = m & (L['ball_on'] > 0.5)
        eff = np.hypot(L['eff_pitch'], L['eff_roll'])
        tilt = np.hypot(L['tray_pitch'], L['tray_roll'])
        bxy = np.hypot(L['ball_x'], L['ball_y']) * 100
        return {
            'course': self.course.name, 'mode': self.cfg.mode, 'speed': self.cfg.speed,
            'tilt_rms': float(np.sqrt(np.mean(tilt[m] ** 2))), 'tilt_max': float(tilt[m].max()),
            'eff_rms': float(np.sqrt(np.mean(eff[m] ** 2))), 'eff_max': float(eff[m].max()),
            'ball_lost': self.ball_lost_t is not None,
            'ball_lost_t': self.ball_lost_t if self.ball_lost_t is not None else float('nan'),
            'ball_max_cm': float(bxy[on].max()) if on.any() else float('nan'),
            'ball_lost_s': float(L['s'][np.argmax(L['ball_on'][m] < 0.5) + np.argmax(m)])
            if self.ball_lost_t is not None else float('nan'),
            'path_err_max': float(L['path_err'][m].max()),
            # time from drive start until stopped at the end (governor) or the trapezoid end (profile)
            'finish_t': (self.t_arrive - self.profile.start if self.t_arrive is not None else float('nan'))
            if self.governed else self.profile.t_move,
            'home': list(self.home),
        }

    def status_text(self):
        r = dict(zip(self.COLS, self.rows[-1]))
        ball = ('LOST' if self.ball_lost_t is not None
                else f"({r['ball_x'] * 100:+.1f}, {r['ball_y'] * 100:+.1f}) cm")
        return (f'{MODE_LABEL[self.cfg.mode]} | course {self.cfg.course}\n'
                f"t {r['t']:5.1f} s   s {r['s']:4.2f} / {self.course.length:.1f} m   v {r['v_cmd']:.2f} m/s\n"
                f"tray pitch {r['tray_pitch']:+5.1f}  roll {r['tray_roll']:+5.1f} deg\nball {ball}"
                + (f"\nB3 estimate ({r['ball_est_x'] * 100:+.1f}, {r['ball_est_y'] * 100:+.1f}) cm, "
                   f"extra tilt ({r['ball_tilt_pitch']:+.1f}, {r['ball_tilt_roll']:+.1f}) deg"
                   if (self.cfg.mode in CTRL_MODE or self.cfg.mode == 'ball') and np.isfinite(r['ball_est_x'])
                   else '')
                + (f"\nB4 extra tilt ({math.degrees(self.ctrl.residual[0]):+.1f}, "
                   f"{math.degrees(self.ctrl.residual[1]):+.1f}) deg, speed x{self.speed_scale:.2f}"
                   if self.agent is not None else ''))


class _QuietLog:
    def __init__(self, quiet):
        self.quiet = quiet

    def info(self, m):
        if not self.quiet:
            print('[ctrl]', m)

    def warn(self, m):
        print('[ctrl WARN]', m)

    warning = warn

    def error(self, m):
        print('[ctrl ERROR]', m)
