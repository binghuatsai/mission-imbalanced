"""B4: residual RL on top of B3, controlling tray tilt AND driving speed.

【中文導讀】
B4 = B3（球位置回授，code/tray_control.py）+ 一個 RL 策略，每 40 ms（25 Hz）決定三件事：
  1. 額外的托盤 pitch（±RES_TILT_DEG）
  2. 額外的托盤 roll（±RES_TILT_DEG）
  3. 速度比例：實際速度 = 最高速 × scale（0.2–1.0）。a[2] = 0 對應 0.6 倍，a[2] ≥ 0.67 才是全速。
托盤的部分是「殘差」：RL 輸出 0 時就等於 B3（以 0.6 倍最高速開），所以一開始就不會太差。

策略和控制器之間那一層（觀測、歷史、殘差濾波）在 code/b4_runtime.py，實體車的 b4_node.py 也用同一份。
這個檔案只負責模擬那一側：從 Episode 取出觀測需要的量、獎勵、隨機路線和 domain randomization。

版本（訓練好的模型資料夾裡 run.json 的 env_version 記錄是哪一版，PolicyAgent 會自動照著用）：
  v1（b4_v1、b4_plate_v1）：61 維觀測、殘差直接加上去、舊的獎勵。
  v2（b4_v2，2026-12-05）：
    * 殘差先經過一階低通濾波（約 2.8 Hz）才加到 B3 上 → 平路上不會抖。
    * 觀測 = 最近 HIST 步（0.24 s）的「動態部分」疊在一起 + 目前的地形預覽。
    * 獎勵：球「0.2 s 後的預測位置」，用板子的半長、半寬正規化；懲罰殘差大小。
    * 自動課程：常掉球的地形種類被抽到的機率比較高。地形預覽加定位誤差（±5 cm）。
  v3（2026-12-09）：
    * actor 的觀測和 v2 一樣，但可以不要地形預覽（use_preview=False）：實體車的里程計可能不準，
      不用預覽的版本當保險。
    * asymmetric critic：critic 另外看「特權資訊」（模擬的真實值：真實球位置與速度、球有沒有彈起來、
      相機看不看得到、真實托盤傾角、沒有誤差的地形預覽、這個 episode 的 DR 參數）。
      實體車只跑 actor，所以不需要這些（見 rl_policy.py）。
    * 獎勵：前後、左右用同一個尺度（8 cm）；球在相機看不到的地方要扣分；球太靠後緣（相機前面的盲區）
      要扣分；球彈起來要扣分。v2 學會「把球停在後緣靠相機」和 bank_left 讓球跑出視野，就是這兩點沒罰。
    * DR 加上：IMU 延遲、相機每張的延遲抖動、伺服指令延遲抖動、伺服死區（背隙）、home 調水平的誤差、
      底盤側向打滑、輪子離地時推力變小、較低的底盤速度環頻寬、較低的球摩擦、較大的里程計誤差（隨距離累積），
      以及隨機「踢球」（SteadyTray 的 object push）。

觀測（b4_runtime.obs_core）只用實體車拿得到的東西：
  * 相機 + 卡爾曼濾波器估的球位置、速度，多久沒看到球
  * 控制器的狀態：送出的托盤角度、重力方向估計、比力方向
  * IMU 加速度計和陀螺儀
  * 現在的速度、加速度、前方路徑的彎曲程度、剩下多遠
  * 上一次的動作、濾波後的殘差
  * （可選）地形預覽：左右輪軌跡上前方 0.6 m（含車底下）的地面高度
"""
import json
import math
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np

from .courses import COURSES, RANDOM_KINDS, random_course
from .episode import CODE_DIR, Episode, TrialConfig
from .params import SimParams

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
from b4_runtime import (DECISION_TICKS, DYN_DIM_V1, DYN_DIM_V2, HIST, N_PREVIEW,  # noqa: E402,F401
                        RES_LPF_ALPHA, RES_TILT_DEG, SCALE_MIN, V_MAX, B4Core, NumpyPolicy,
                        action_to_controls, actor_obs_dim, drive_features, obs_core)

ENV_VERSION = 3           # what new trainings use; old policies keep their own version (run.json)
PREVIEW_ERR = 0.05        # +- m, map/odometry error of the terrain preview (per episode)
PREVIEW_DRIFT = 0.03      # v3: +- fraction of the distance driven (odometry drift grows along the course)

# ---- v1 reward (kept to describe the old policies)
W_PROGRESS = 1.0          # per step at full speed
W_TIME = 0.5              # per step: full speed nets +0.5, half speed nets 0
W_BALL = 0.2              # * (distance / 5 cm)^2
W_SMOOTH = 0.05           # * |a_t - a_{t-1}|^2
LOST_PENALTY = 300.0      # bigger than what a run collects, so dropping late never pays
FINISH_BONUS = 100.0
STUCK_S = 3.0             # s without progress -> end the episode (time-out)

# ---- v2 reward. 中文：每一步的量級在 ±1 以內，最後整個乘 REWARD_SCALE（不再用 VecNormalize 正規化獎勵）
V2 = dict(
    w_ball=0.8,           # * ((x_pred / half_length)^2 + (y_pred / half_width)^2)
    t_pred=0.2,           # s, look-ahead of the ball position in the penalty
    w_res=0.1,            # * |residual action|^2 (2 tilt axes, normalised to [-1, 1])
    w_smooth=0.1,         # * |a_t - a_{t-1}|^2
    lost=300.0, finish=100.0,
    scale=0.1,            # REWARD_SCALE
)

# ---- v3 reward. 中文：v2 再加三項。數字都是「每一步」的量級，最後整個乘 scale。
V3 = dict(
    w_ball=0.8, t_pred=0.2,
    ball_len=0.08,        # m: x_pred and y_pred are both divided by this (isotropic, was half length/width)
    w_unseen=0.5,         # per step while the camera cannot see the ball (outside the view / too close)
    back_x=-0.05,         # m: behind this the ball is close to the camera's blind zone ...
    w_back=0.5,           # ... * ((back_x - x) / 3 cm)^2
    bounce_dz=0.0015,     # m: ball centre this far above resting = it is bouncing
    w_bounce=0.3,
    w_res=0.1, w_smooth=0.1,
    lost=300.0, finish=100.0,
    scale=0.1,
)
# v3: random kicks to the ball (like SteadyTray's object pushes): unmodelled bumps, plate vibration
KICK_EVERY = (2.0, 4.0)   # s between kicks
KICK_DV = 0.05            # m/s, +- per tray axis

OBS_DIM = actor_obs_dim(1)          # 61
OBS_DIM_V2 = actor_obs_dim(2)       # 198

# ---- v3 domain randomization: name -> (low, high). The critic sees every value, normalised to [-1, 1].
# 中文：DR 的範圍集中在這裡。新加的項目見檔頭。範圍都是估計值，實車量到之後要改成「量到的值 ± 20–30 %」。
DR3 = {
    # tray and ball
    'plate_hx': (0.095, 0.105), 'plate_hy': (0.15, 0.16), 'plate_mass': (0.15, 0.35),
    'mount_forward': (0.015, 0.045), 'friction': (0.15, 0.45),
    'ball_radius': (0.0195, 0.0205), 'ball_mass': (0.0025, 0.0029),
    'ball_rolling': (2e-5, 2e-4), 'restitution': (0.6, 0.9),
    # servos
    'servo_kv': (0.6, 1.6), 'servo_latency': (0.005, 0.03), 'servo_jitter': (0.0, 0.015),
    'servo_speed': (200.0, 400.0), 'servo_backlash': (0.0, 1.0),
    'trim4': (-4.0, 4.0), 'trim5': (-4.0, 4.0),          # home leveling error, pulses (0.24 deg each)
    # base
    'base_wn': (8.0, 30.0), 'base_zeta': (0.7, 1.3), 'base_force': (20.0, 35.0), 'lat_frac': (0.3, 1.0),
    'wheel_tc': (0.005, 0.02), 'wheel_dr': (0.5, 1.0),
    # IMU
    'imu_acc_noise': (0.03, 0.1), 'imu_gyro_noise': (0.002, 0.006), 'imu_mount': (4.0, 8.0),
    'imu_delay': (0.0, 0.015),
    # camera + ball tracker
    'cam_latency': (0.03, 0.12), 'cam_jitter': (0.0, 0.02), 'cam_noise': (0.002, 0.006),
    'cam_fps': (15.0, 30.0), 'cam_dropout': (0.0, 0.15), 'cam_x_factor': (1.0, 2.0),
    'cam_hfov': (55.0, 70.0), 'cam_min_dist': (0.055, 0.085),
}
DR3_NAMES = list(DR3)
PRIV_DIM = 3 + 2 + 2 + 2 + N_PREVIEW + len(DR3_NAMES)


def ep_drive(ep: Episode):
    c = ep.cfg
    rem = ep.course.length - ep.s_proj
    return drive_features(ep.v_gov, ep.a_gov, ep.path.curvature(ep.s_proj + 0.3), rem, c.speed, c.a_max)


def observe_core(ep: Episode, prev_action):
    """Everything but the terrain preview (from what the real robot has)."""
    return obs_core(ep.ctrl, ep.last_out, ep.sim.time, ep.last_imu, ep_drive(ep), prev_action)


class B4Interface:
    """Sim side of b4_runtime.B4Core: feeds it from an Episode and writes its outputs back.
    Used the same way in training (TrayBallEnv) and when running a policy (PolicyAgent).

    中文：把 Episode 的狀態餵給 b4_runtime.B4Core，再把殘差、速度比例寫回 Episode。"""

    def __init__(self, version=ENV_VERSION, use_preview=True):
        self.core = B4Core(version, use_preview)

    version = property(lambda self: self.core.version)
    use_preview = property(lambda self: self.core.use_preview)
    obs_dim = property(lambda self: self.core.obs_dim)

    @property
    def prev_a(self):
        return self.core.prev_a

    @prev_a.setter
    def prev_a(self, a):
        self.core.prev_a = a

    def reset(self):
        self.core.reset()

    def observe(self, ep):
        pv = ep.terrain_preview() if self.core.use_preview else None
        return self.core.observe(observe_core(ep, self.core.prev_a), pv)

    def apply(self, ep, a):
        """Policy action -> controller residual + speed scale."""
        a, res, scale = self.core.apply(a)
        ep.ctrl.residual[:] = res
        ep.speed_scale = scale
        return a


def randomize_params(rng, tray):
    """v1/v2 domain randomization around the GUESSED values (kept so old runs can be reproduced)."""
    u = rng.uniform
    p = SimParams()
    p.tray.kind = tray
    p.tray.a, p.tray.b = u(0.11, 0.15), u(0.085, 0.115)
    p.tray.rim_angle_deg = u(25, 45)
    p.tray.plate_hx, p.tray.plate_hy = u(0.095, 0.105), u(0.15, 0.16)    # measured 20 (fwd) x 31 cm
    p.tray.plate_mass = u(0.15, 0.35)
    p.tray.mount_forward = u(0.015, 0.045)                               # measured ~3 cm
    p.tray.mass = u(0.08, 0.2)
    p.tray.friction = u(0.3, 0.7)                                         # ball on acrylic
    # 中文：球是 40 mm 乒乓球（2026-12-05 確認），尺寸、重量只有製造誤差；彈性和滾動阻力還沒量，範圍放寬
    p.ball.radius = u(0.0195, 0.0205)
    p.ball.mass = u(0.0025, 0.0029)
    p.ball.hollow = True
    p.ball.rolling_friction = u(2e-5, 2e-4)
    p.ball.restitution = u(0.6, 0.9)
    p.servo.kv = u(0.6, 1.6)
    p.servo.latency = u(0.005, 0.03)
    p.servo.max_speed_deg_s = u(200, 400)
    wn, zeta = u(15, 35), u(0.7, 1.3)          # base velocity loop (stiff geared motors, GUESS)
    p.base.drive_ki = wn ** 2
    p.base.drive_kp = 2 * zeta * wn
    p.base.max_force = u(20, 35)
    p.base.wheel_solref = (u(0.005, 0.02), u(0.5, 1.0))
    p.imu_accel_noise = u(0.03, 0.1)
    p.imu_gyro_noise = u(0.002, 0.006)
    return p


def randomize_v3(rng, tray):
    """v3 domain randomization -> (SimParams, TrialConfig overrides, normalised values for the critic)."""
    v, norm = {}, {}
    for k, (lo, hi) in DR3.items():
        v[k] = float(rng.uniform(lo, hi))
        norm[k] = 2.0 * (v[k] - lo) / (hi - lo) - 1.0
    p = SimParams()
    p.tray.kind = tray
    p.tray.plate_hx, p.tray.plate_hy, p.tray.plate_mass = v['plate_hx'], v['plate_hy'], v['plate_mass']
    p.tray.mount_forward, p.tray.friction = v['mount_forward'], v['friction']
    p.ball.radius, p.ball.mass, p.ball.hollow = v['ball_radius'], v['ball_mass'], True
    p.ball.rolling_friction, p.ball.restitution = v['ball_rolling'], v['restitution']
    p.servo.kv, p.servo.latency, p.servo.latency_jitter = v['servo_kv'], v['servo_latency'], v['servo_jitter']
    p.servo.max_speed_deg_s, p.servo.backlash_deg = v['servo_speed'], v['servo_backlash']
    p.base.drive_ki = v['base_wn'] ** 2
    p.base.drive_kp = 2 * v['base_zeta'] * v['base_wn']
    p.base.max_force, p.base.lat_force_frac = v['base_force'], v['lat_frac']
    p.base.wheel_solref = (v['wheel_tc'], v['wheel_dr'])
    p.imu_accel_noise, p.imu_gyro_noise = v['imu_acc_noise'], v['imu_gyro_noise']
    cfg = dict(imu_mount_pitch_deg=v['imu_mount'], imu_delay=v['imu_delay'],
               cam_latency=v['cam_latency'], cam_jitter=v['cam_jitter'], cam_noise=v['cam_noise'],
               cam_fps=v['cam_fps'], cam_dropout=v['cam_dropout'], cam_noise_x_factor=v['cam_x_factor'],
               cam_hfov_deg=v['cam_hfov'], cam_min_dist=v['cam_min_dist'],
               home_trim=(int(round(v['trim4'])), int(round(v['trim5']))))
    return p, cfg, np.array([norm[k] for k in DR3_NAMES])


def make_trial(course, tray, seed, rng=None, randomize=True, version=2):
    """TrialConfig (+ SimParams, + normalised DR values for v3) for a B4 episode."""
    cam = {}
    params, dr = None, np.zeros(len(DR3_NAMES))
    if randomize and rng is not None:
        if version >= 3:
            params, cam, dr = randomize_v3(rng, tray)
        else:
            params = randomize_params(rng, tray)
            cam = dict(cam_latency=rng.uniform(0.03, 0.12), cam_noise=rng.uniform(0.002, 0.006),
                       cam_fps=rng.uniform(15, 30), cam_dropout=rng.uniform(0.0, 0.15),
                       cam_noise_x_factor=rng.uniform(1.0, 2.0), cam_hfov_deg=rng.uniform(55, 70),
                       imu_mount_pitch_deg=rng.uniform(4, 8))
    # 中文：cam_noise_x_factor 以前是 1–4 倍；2026-12-05 加了「前後誤差 ∝ 距離²」之後，兩個疊在一起太悲觀
    # （B3 在平地上都會掉），所以改成 1–2 倍。實際值等 ball_calib.py 在實車上量。
    cfg = TrialConfig(course=course, mode='rl', speed=V_MAX, tray=tray, seed=seed, **cam)
    return cfg, params, dr


class TrayBallEnv(gym.Env):
    """Gymnasium env: one episode = one course from standstill to the end (or until the ball falls).

    tray: 'dish', 'plate' or 'mixed' (random per episode).
    courses: None = a new random course every episode; or a list of COURSES names.
    version: 1 / 2 = the old envs (b4_v1, b4_plate_v1, b4_v2); 3 = see the module docstring.
    fast_start: skip most of the standstill before each episode (see Episode.reset; training only).
    use_preview: v3 only. False = the actor gets no terrain preview (the critic still does).
    Observation (v3) = [actor part (what the robot has), privileged part (critic only)].
    """
    metadata = {'render_modes': []}

    def __init__(self, tray='plate', courses=None, randomize=True, seed=None, version=ENV_VERSION,
                 use_preview=True, fast_start=True):
        super().__init__()
        self.tray, self.courses, self.randomize = tray, courses, randomize
        self.iface = B4Interface(version, use_preview)
        self.version = version
        self.fast_start = fast_start
        self.priv_dim = PRIV_DIM if version >= 3 else 0
        self.actor_dim = self.iface.obs_dim
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (self.actor_dim + self.priv_dim,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.rng = np.random.default_rng(seed)
        self.ep = None
        # v2 curriculum: running loss rate per terrain kind (starts at 0.5 = "unknown")
        # 中文：自動課程。記每一種地形最近的掉球率，掉得多的下次抽到的機率高。
        self.fail = {k: 0.5 for k in RANDOM_KINDS}

    def _kind_weights(self):
        return {k: v + 0.1 for k, v in self.fail.items()}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        rng = self.rng
        tray = self.tray if self.tray != 'mixed' else ('dish' if rng.random() < 0.5 else 'plate')
        ep_seed = int(rng.integers(1 << 30))
        if self.courses is None:
            if self.version == 1:
                course = random_course(rng, n_features=(2, 4))
            else:
                course = random_course(rng, n_features=(1, 3), weights=self._kind_weights())
        else:
            course = self.courses[int(rng.integers(len(self.courses)))]
        cfg, params, self.dr = make_trial(course, tray, ep_seed, rng, self.randomize, self.version)
        cfg.fast_start = self.fast_start
        self.ep = ep = Episode(cfg, params)
        if self.version >= 2:
            ep.sim.spin_wheels = False
            if self.randomize:
                ep.preview_ds = rng.uniform(-PREVIEW_ERR, PREVIEW_ERR)
                if self.version >= 3:
                    ep.preview_drift = rng.uniform(-PREVIEW_DRIFT, PREVIEW_DRIFT)
        while ep.sim.time < ep.profile.start - 1e-9:      # stand still until the drive starts
            ep.step_control()
        self.iface.reset()
        self.s_prev = ep.s_proj
        self.s_best, self.t_best = ep.s_proj, ep.sim.time
        self.b_prev = ep.sim.ball_in_tray()
        self.vb = np.zeros(2)
        self.next_kick = ep.sim.time + rng.uniform(*KICK_EVERY)
        return self._obs(), {'tray': tray, 'course': ep.course.name}

    # ------------------------------------------------------------ observation
    def _priv(self):
        """Critic-only ground truth (v3). 中文：只有 critic 看得到的真實值，實體車沒有也不需要。"""
        ep, sim = self.ep, self.ep.sim
        b = sim.ball_in_tray()
        on = sim.ball_on_tray()
        if not np.all(np.isfinite(b)):
            b = np.zeros(3)
        z_rel = b[2] - ep.p.ball.radius
        tilt = np.array(sim.tray_tilt()) / math.radians(15)
        pv = np.clip(ep.terrain_preview(exact=True) / 0.03, -3, 3).ravel()
        o = np.concatenate([[b[0] / 0.1, b[1] / 0.1, z_rel / 0.01], self.vb / 0.3,
                            [float(ep.cam_visible(b)), float(on)], tilt, pv, self.dr])
        return np.clip(np.nan_to_num(o), -10, 10)

    def _obs(self):
        o = self.iface.observe(self.ep)
        if self.priv_dim:
            o = np.concatenate([o, self._priv()]).astype(np.float32)
        return o

    def _kick(self):
        """v3: random push to the ball along the tray (in the tray frame). 中文：隨機踢球一下。"""
        ep, sim = self.ep, self.ep.sim
        if not sim.ball_on_tray():
            return
        dv = self.rng.uniform(-KICK_DV, KICK_DV, 2)
        R = sim.data.xmat[sim.tray_id].reshape(3, 3)
        sim.data.qvel[sim.ball_v:sim.ball_v + 3] += R @ np.array([dv[0], dv[1], 0.0])

    def _update_curriculum(self, lost):
        placed = getattr(self.ep.course, 'placed', None)
        if not placed:
            return
        s = self.ep.s_proj
        # the feature the robot was on (or had just passed) when the ball fell gets the blame
        culprit = None
        if lost:
            for k, s0, s1 in placed:
                if s0 - 0.3 <= s <= s1 + 0.5:
                    culprit = (k, s0)
        for k, s0, s1 in placed:
            if culprit is not None and (k, s0) == culprit:
                self.fail[k] = 0.9 * self.fail[k] + 0.1
            elif s > s1 + 0.5:                          # passed it with the ball
                self.fail[k] = 0.9 * self.fail[k]

    # ------------------------------------------------------------ step
    def step(self, action):
        ep = self.ep
        prev_a = self.iface.prev_a
        a = self.iface.apply(ep, action)
        if self.version >= 3 and self.randomize and ep.sim.time >= self.next_kick:
            self._kick()
            self.next_kick = ep.sim.time + self.rng.uniform(*KICK_EVERY)
        for _ in range(DECISION_TICKS):
            ep.step_control()
            if ep.done or ep.ball_lost_t is not None:
                break
        dt = DECISION_TICKS * ep.ctrl_dt
        ds = ep.s_proj - self.s_prev
        self.s_prev = ep.s_proj
        b = ep.sim.ball_in_tray()
        lost = ep.ball_lost_t is not None
        finished = ep.t_arrive is not None
        if self.version == 1:
            r = W_PROGRESS * ds / (V_MAX * dt) - W_TIME
            if np.all(np.isfinite(b[:2])):
                r -= W_BALL * (math.hypot(b[0], b[1]) / 0.05) ** 2
            r -= W_SMOOTH * float(np.sum((a - prev_a) ** 2))
            r += -LOST_PENALTY if lost else (FINISH_BONUS if finished else 0.0)
        elif self.version == 2:
            w = V2
            r = W_PROGRESS * ds / (V_MAX * dt) - W_TIME
            if not lost and np.all(np.isfinite(b[:2])):
                vb = (b[:2] - self.b_prev[:2]) / dt                 # ball velocity on the tray (sim truth)
                pred = b[:2] + w['t_pred'] * vb
                t = ep.p.tray
                hx, hy = (t.plate_hx, t.plate_hy) if t.kind == 'plate' else (t.a, t.b)
                r -= w['w_ball'] * min((pred[0] / hx) ** 2 + (pred[1] / hy) ** 2, 4.0)
            r -= w['w_res'] * float(np.sum(a[:2] ** 2))
            r -= w['w_smooth'] * float(np.sum((a - prev_a) ** 2))
            r += -w['lost'] if lost else (w['finish'] if finished else 0.0)
            r *= w['scale']
        else:
            r = self._reward_v3(a, prev_a, b, ds, dt, lost, finished)
        if np.all(np.isfinite(b[:2])) and np.all(np.isfinite(self.b_prev[:2])):
            self.vb = (b[:2] - self.b_prev[:2]) / dt
        self.b_prev = b
        self.iface.prev_a = a
        terminated = lost or finished
        if ep.s_proj > self.s_best + 0.02:
            self.s_best, self.t_best = ep.s_proj, ep.sim.time
        stuck = ep.sim.time - self.t_best > STUCK_S
        truncated = (not terminated) and (ep.done or stuck)          # time-out / stuck
        if (terminated or truncated) and self.version >= 2 and self.courses is None:
            self._update_curriculum(lost)
        info = {'lost': lost, 'finished': finished, 's': ep.s_proj}
        return self._obs(), float(r), terminated, truncated, info

    def _reward_v3(self, a, prev_a, b, ds, dt, lost, finished):
        """中文：v3 獎勵 = 往前走 − 時間 − 球的預測位置（同尺度）− 看不到球 − 太靠後緣 − 球彈起來
        − 殘差大小 − 動作變化；掉球 −300 並結束，跑完 +100。"""
        ep, w = self.ep, V3
        r = W_PROGRESS * ds / (V_MAX * dt) - W_TIME
        if not lost and np.all(np.isfinite(b)):
            vb = (b[:2] - self.b_prev[:2]) / dt
            pred = b[:2] + w['t_pred'] * vb
            r -= w['w_ball'] * min(float(pred @ pred) / w['ball_len'] ** 2, 4.0)
            if not ep.cam_visible(b):
                r -= w['w_unseen']
            if b[0] < w['back_x']:
                r -= w['w_back'] * min(((w['back_x'] - b[0]) / 0.03) ** 2, 4.0)
            if b[2] - ep.p.ball.radius > w['bounce_dz']:
                r -= w['w_bounce']
        r -= w['w_res'] * float(np.sum(a[:2] ** 2))
        r -= w['w_smooth'] * float(np.sum((a - prev_a) ** 2))
        r += -w['lost'] if lost else (w['finish'] if finished else 0.0)
        return r * w['scale']


# ---------------------------------------------------------------- using a trained policy
def read_run(model_dir):
    """run.json of a trained policy: (env_version, use_preview). Missing = v1 (before 2026-12-05)."""
    p = Path(model_dir) / 'run.json'
    run = json.loads(p.read_text()) if p.exists() else {}
    return int(run.get('env_version', 1)), not bool(run.get('no_preview', False))


class PolicyAgent:
    """Runs a trained policy inside a normal Episode (for compare.py / run.py):
    episode.agent = PolicyAgent(path). Loads SB3 PPO + VecNormalize statistics, or with
    use_numpy=True the exported policy_np.npz (what the robot runs; see scripts/export_policy.py).

    中文：把訓練好的策略接到一般的 Episode 上（compare.py、run.py 用）。版本看 run.json。
    use_numpy=True 時改用匯出的 NumPy 版本（和實體車跑的完全一樣），用來確認匯出沒有出錯。
    """

    def __init__(self, model_dir, use_numpy=False):
        d = Path(model_dir)
        version, use_preview = read_run(d)
        self.iface = B4Interface(version, use_preview)
        self.priv_dim = PRIV_DIM if version >= 3 else 0
        self.np_policy = None
        if use_numpy:
            self.np_policy = NumpyPolicy(d / 'policy_np.npz')
            return
        import pickle
        from stable_baselines3 import PPO
        from . import rl_policy  # noqa: F401  (v3 models reference rl_policy.AsymmetricPolicy)
        self.model = PPO.load(d / 'model.zip', device='cpu')
        with open(d / 'vecnormalize.pkl', 'rb') as fh:
            vn = pickle.load(fh)
        self.mean, self.var = vn.obs_rms.mean, vn.obs_rms.var
        self.clip, self.eps = vn.clip_obs, vn.epsilon

    def act(self, o):
        """Actor observation -> action (deterministic)."""
        if self.np_policy is not None:
            return self.np_policy(o)
        full = np.concatenate([o, np.zeros(self.priv_dim, np.float32)]) if self.priv_dim else o
        full = np.clip((full - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        a, _ = self.model.predict(full.astype(np.float32), deterministic=True)
        return a

    def __call__(self, ep):
        o = self.iface.observe(ep)
        self.iface.prev_a = self.iface.apply(ep, self.act(o))


def eval_courses():
    """Fixed courses used for testing (never used for training)."""
    return list(COURSES)
