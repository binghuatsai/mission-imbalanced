"""B4 (residual RL) runtime WITHOUT ROS and WITHOUT torch: shared by the robot (b4_node.py)
and the simulation (sim/jetauto_sim/rl_env.py), exactly like tray_control.py is for B0-B3.

【中文導讀】
B4 = B3（tray_control.py 的 mode 'ball'）+ 一個 RL 策略。策略和 B3 之間有一層「介面」：
  1. 把控制器的狀態、IMU、車速等組成觀測向量（obs_core）
  2. 疊最近 HIST 步的歷史（B4Core.observe）
  3. 策略輸出 → 殘差傾角（低通濾波後）+ 速度比例（B4Core.apply）
這一層在訓練時和實體車上**必須一模一樣**，差一點策略就會亂動，所以只寫一次、放在這裡，兩邊都 import。

另外三個實體車才需要、但放在這裡就能在模擬裡測的東西：
  * NumpyPolicy：把訓練好的策略（SB3/PyTorch）匯出成 .npz，用 NumPy 推論。車上不用裝 torch，
    256×256 的小網路在 Jetson CPU 上不到 1 ms。匯出：sim/scripts/export_policy.py
  * Governor：「依距離」的速度控制（最高速 × 比例，加速度有上限，保證終點前停得下來）
  * Supervisor：看門狗。IMU 斷了、太久沒看到球、策略輸出 NaN → 0.2 s 內把殘差降到 0、速度降到安全值，
    也就是退回 B3。

版本（訓練好的模型資料夾裡 run.json 的 env_version）：
  v1：61 維，沒有歷史，殘差不濾波（b4_v1、b4_plate_v1，已經不能用）
  v2：6 步歷史 + 地形預覽（b4_v2）
  v3：和 v2 一樣的 actor 觀測，但地形預覽可以不要（use_preview=False）；
      critic 在訓練時另外看「特權資訊」（模擬的真實值），實體車不需要（見 sim/jetauto_sim/rl_env.py）
"""
import math
from collections import deque

import numpy as np

from tray_control import tilt_from_up

RES_TILT_DEG = 5.0        # max residual tilt per axis
SCALE_MIN = 0.2           # slowest allowed speed = SCALE_MIN * v_max
DECISION_TICKS = 2        # controller ticks (20 ms) per RL decision -> 25 Hz
V_MAX = 0.3               # m/s
# 中文：殘差的一階低通。截止頻率 fc = −ln(α)·25 Hz / 2π ≈ 2.8 Hz
RES_LPF_ALPHA = 0.5
HIST = 6                  # decisions of history in the observation (6 x 40 ms = 0.24 s)
# terrain preview: ground height along each wheel track at these distances from the front axle
PREVIEW_D = np.round(np.arange(-0.25, 0.601, 0.05), 3)
N_PREVIEW = 2 * len(PREVIEW_D)                   # 36 (left track, right track)

DYN_DIM_V1 = 4 + 2 + 2 + 2 + 2 + 3 + 3 + 4 + 3   # 25
DYN_DIM_V2 = DYN_DIM_V1 + 2                      # + filtered residual = 27


def actor_obs_dim(version, use_preview=True):
    if version == 1:
        return DYN_DIM_V1 + N_PREVIEW                               # 61
    return HIST * DYN_DIM_V2 + (N_PREVIEW if use_preview else 0)    # 198 (or 162)


def action_to_controls(a):
    """Policy action in [-1, 1]^3 -> (residual pitch rad, residual roll rad, speed scale).
    a = 0 means plain B3 at 0.6 v_max; the policy learns when to go faster or slower."""
    a = np.clip(np.asarray(a, float), -1.0, 1.0)
    r = math.radians(RES_TILT_DEG)
    scale = float(np.clip(0.6 + 0.6 * a[2], SCALE_MIN, 1.0))
    return a[0] * r, a[1] * r, scale


def drive_features(v, a, curvature_ahead, remaining, speed, a_max):
    """中文：和開車有關的 4 個觀測：目前速度、加速度（正規化）、前方 0.3 m 的路徑曲率、剩下的距離。"""
    return np.array([v / speed, a / a_max, curvature_ahead / 2.0, min(remaining / 2.0, 1.0)])


def obs_core(ctrl, last_out, t, imu, drive, prev_action):
    """The per-step observation (everything but the terrain preview), from what the robot has.

    ctrl: tray_control.TrayController (mode 'ball'); last_out: its last TimerOutput (or None);
    t: now [s]; imu: (accel, gyro) last IMU sample, IMU frame (like /imu_corrected);
    drive: drive_features(...); prev_action: the policy's previous action (3).

    中文：每一步的觀測。順序、縮放都不能改（改了就要重訓）：
      球的估測 (x, y, vx, vy)、有沒有估測、多久沒看到球、送出的托盤角度、重力方向、比力方向、
      加速度計、陀螺儀、開車的 4 個量、上一次的動作。"""
    est = last_out.ball_est if (last_out is not None and last_out.ball_est) else None
    if est is not None:
        ball = np.array(est) / np.array([0.1, 0.1, 0.3, 0.3])
        seen = 1.0
    else:
        ball, seen = np.zeros(4), 0.0
    last = ctrl.ball.last_meas_t if ctrl.ball is not None else None
    age = 1.0 if last is None else min((t - last) / 0.3, 1.0)
    r10, r15 = math.radians(10), math.radians(15)
    cmd = ctrl.cmd / r10
    grav = np.array(tilt_from_up(ctrl.g_up)) / r15
    force = np.array(tilt_from_up(ctrl.f_lpf)) / r15
    acc, gyro = imu
    return np.concatenate([ball, [seen, age], cmd, grav, force, np.asarray(acc) / 9.81 - [0, 0, 1],
                           np.asarray(gyro) / 2.0, drive, prev_action])


class B4Core:
    """Observation history + action filter between the policy and the B3 controller.

    中文：策略和控制器之間的那一層。用法（每 40 ms 一次）：
        o = core.observe(obs_core(..., core.prev_a, ...), preview)   # preview: (2, 18) 或 None
        a = policy(o)
        res, scale = core.apply(a)       # res → ctrl.residual；scale → 速度比例
    """

    def __init__(self, version=3, use_preview=True):
        self.version = int(version)
        self.use_preview = bool(use_preview) or self.version < 3
        self.reset()

    @property
    def obs_dim(self):
        return actor_obs_dim(self.version, self.use_preview)

    def reset(self):
        self.prev_a = np.zeros(3, np.float32)
        self.res_f = np.zeros(2)                  # filtered residual, rad
        self.hist = deque(maxlen=HIST)

    def observe(self, core, preview=None):
        """core: obs_core(...) built with self.prev_a; preview: terrain heights (2, 18) [m] or None."""
        pv = None
        if self.use_preview:
            if preview is None:
                raise ValueError('this policy needs the terrain preview')
            pv = np.clip(np.asarray(preview, float) / 0.03, -3, 3).ravel()
        if self.version == 1:
            o = np.concatenate([core, pv])
            return np.clip(np.nan_to_num(o), -10, 10).astype(np.float32)
        dyn = np.concatenate([core, self.res_f / math.radians(RES_TILT_DEG)])
        dyn = np.clip(np.nan_to_num(dyn), -10, 10)
        if not self.hist:
            for _ in range(HIST):                 # start: fill the history with the first frame
                self.hist.append(dyn)
        else:
            self.hist.append(dyn)
        parts = [np.concatenate(self.hist)] + ([pv] if pv is not None else [])
        return np.clip(np.nan_to_num(np.concatenate(parts)), -10, 10).astype(np.float32)

    def apply(self, a):
        """Policy action -> (filtered residual (pitch, roll) rad, speed scale). Returns the clipped
        action too; the caller stores it as prev_a for the next observation."""
        a = np.clip(np.asarray(a, np.float32), -1, 1)
        rp, rr, scale = action_to_controls(a)
        if self.version == 1:
            self.res_f = np.array([rp, rr])
        else:
            self.res_f = RES_LPF_ALPHA * self.res_f + (1 - RES_LPF_ALPHA) * np.array([rp, rr])
        return a, self.res_f.copy(), scale


class NumpyPolicy:
    """The trained actor (deterministic), from the .npz written by sim/scripts/export_policy.py.

    中文：用 NumPy 跑訓練好的策略：觀測正規化（和 VecNormalize 一樣：減平均、除標準差、夾在 ±clip）
    → 兩層 tanh → 線性輸出 → 夾在 [-1, 1]（和 SB3 的 predict(deterministic=True) 一樣）。"""

    def __init__(self, path):
        d = np.load(path, allow_pickle=False)
        self.version = int(d['version'])
        self.use_preview = bool(d['use_preview'])
        self.obs_dim = int(d['actor_dim'])
        self.mean, self.var = d['obs_mean'], d['obs_var']
        self.clip, self.eps = float(d['clip_obs']), float(d['epsilon'])
        n = int(d['n_layers'])
        self.layers = [(d[f'W{i}'], d[f'b{i}']) for i in range(n)]
        assert self.mean.shape == (self.obs_dim,), 'npz does not match its actor_dim'

    def __call__(self, obs):
        o = np.asarray(obs, np.float64)
        o = np.clip((o - self.mean) / np.sqrt(self.var + self.eps), -self.clip, self.clip)
        h = o
        for i, (W, b) in enumerate(self.layers):
            h = W @ h + b
            if i < len(self.layers) - 1:
                h = np.tanh(h)
        return np.clip(h, -1.0, 1.0)


class Governor:
    """Distance-based speed command (B3s / B4), the same math as the simulation.

    中文：速度 = 最高速 × scale，再加兩個限制：
      * 加減速不超過 a_max
      * 不能快到在終點前停不下來：v ≤ sqrt(2 a_max × 剩下的距離)
    剩不到 3 cm 時停車。"""

    def __init__(self):
        self.v, self.a = 0.0, 0.0

    def reset(self):
        self.v, self.a = 0.0, 0.0

    def step(self, dt, scale, remaining, v_max, a_max):
        v_des = v_max * float(np.clip(scale, 0.0, 1.0))
        v_stop = math.sqrt(2 * a_max * max(remaining - 0.02, 0.0))
        v_t = min(v_des, v_stop)
        if remaining > 0.03:
            v_t = max(v_t, min(0.03, v_des))        # creep the last few cm
        else:
            v_t = 0.0
        dv = float(np.clip(v_t - self.v, -a_max * dt, a_max * dt))
        self.a = dv / dt
        self.v += dv
        return self.v


class Supervisor:
    """Watchdog between the policy and the robot: falls back to B3 when something is wrong.

    Faults: IMU older than imu_timeout, no ball detection for ball_timeout, non-finite obs/action.
    On a fault the RL residual fades to 0 within fade_s and the speed scale goes to fallback_scale
    (B3 at 0.6 v_max by default; 0 = stop). With latch=False it recovers after recover_s without faults.

    中文：看門狗。出問題就在 fade_s 秒內把 RL 的殘差降到 0、速度改成 fallback_scale（= 退回 B3）。
    gain 是 RL 殘差目前的權重（1 = 全部、0 = 純 B3）。residual_scale、speed_cap 是現場可調的兩個旋鈕。
    """

    def __init__(self, imu_timeout=0.12, ball_timeout=0.4, fade_s=0.2, recover_s=1.0,
                 fallback_scale=0.6, latch=False, residual_scale=1.0, speed_cap=1.0, enabled=True):
        # enabled=False：關掉看門狗（2026-12-18 實車先取消）。不檢查任何故障，gain 永遠是 1，
        # 只剩 residual_scale / speed_cap 兩個旋鈕；殘差若是 NaN 仍會被換成 0。
        self.enabled = enabled
        self.imu_timeout, self.ball_timeout = imu_timeout, ball_timeout
        self.fade_s, self.recover_s = fade_s, recover_s
        self.fallback_scale, self.latch = fallback_scale, latch
        self.residual_scale, self.speed_cap = residual_scale, speed_cap
        self.reset()

    def reset(self):
        self.gain = 1.0
        self.t_last_fault = None
        self.t_prev = None
        self.reason = ''
        self.n_faults = 0

    def faults(self, t, imu_t, ball_t, obs, action):
        r = []
        if imu_t is None or t - imu_t > self.imu_timeout:
            r.append('imu')
        if ball_t is None or t - ball_t > self.ball_timeout:
            r.append('ball')
        if obs is not None and not np.all(np.isfinite(obs)):
            r.append('obs')
        if action is not None and not np.all(np.isfinite(action)):
            r.append('action')
        return r

    def step(self, t, residual, scale, imu_t, ball_t, obs=None, action=None):
        """-> (residual to apply, speed scale to apply)."""
        dt = 0.0 if self.t_prev is None else max(t - self.t_prev, 0.0)
        self.t_prev = t
        f = self.faults(t, imu_t, ball_t, obs, action) if self.enabled else []
        if f:
            if self.t_last_fault is None or t - self.t_last_fault > self.recover_s:
                self.n_faults += 1
            self.t_last_fault = t
            self.reason = '+'.join(f)
        healthy = self.t_last_fault is None or (not self.latch and t - self.t_last_fault > self.recover_s)
        step = dt / max(self.fade_s, 1e-6)
        self.gain = min(1.0, self.gain + step * 0.5) if healthy else max(0.0, self.gain - step)
        if healthy and self.gain >= 1.0:
            self.reason = ''
        res = np.nan_to_num(np.asarray(residual, float)) * self.gain * self.residual_scale
        sc = scale if np.isfinite(scale) else self.fallback_scale
        sc = self.gain * sc + (1 - self.gain) * self.fallback_scale
        return res, min(sc, self.speed_cap)
