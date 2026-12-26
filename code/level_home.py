#!/usr/bin/env python3
"""JetAuto Pro 托盤 home pose 自動調平腳本（ROS 2 Humble / 離線驗證兩用）。

【中文導讀】
用途：
  托盤重新綁回機械手臂後，home_pulses=[500, 667, 14, p4, p5] 會有些微歪斜，
  導致球自己滾走。本腳本透過「放球 → 觀察滾動加速度 → 反推傾角 → 調整 p4/p5」
  的閉迴路迭代，自動收斂到水平 home pose，並輸出可直接貼回 tray_level_node.py 的設定。

用法（在機器人 docker 容器內，需先啟動 controller.launch.py 與 ball_tracker.py）：
  python3 code/level_home.py
  python3 code/level_home.py --start 509,504 --max-rounds 6 --trials 3 --gain 0.8 --max-step 8
  python3 code/level_home.py --dry-run                       # 不啟動調平節點，只收資料試算

離線驗證（不需 ROS，本機可用 sim/.venv/bin/python -I 執行）：
  python3 code/level_home.py --offline results/measure_2026-12-11/b3_free1.npz
  python3 code/level_home.py --offline results/measure_2026-12-11/level.npz
  python3 code/level_home.py --offline results/measure_2026-12-11/level2.npz

流程：
  1. 每輪用子程序啟動 tray_level_node.py（mode:=gravity，帶入該輪的 home_pulses）。
  2. 等 7 秒讓陀螺儀靜止歸零、手臂走到定位。
  3. 重複 --trials 次：請使用者把球扶在板子中央 → 錄 1.5 秒檢查是否落在 ±1 cm 內 →
     提示「放手」並錄 5 秒 /tray/ball → 以 estimate_tilt() 擬合等加速度運動算傾角。
  4. 若該輪所有有效次都「已水平」（5 秒內位移 < 3 cm）即結束；
     否則依經驗規則更新 p4/p5，送 SIGINT 關閉節點讓手臂回 home，再進下一輪。
  5. 結束時印出最終 home_pulses、ROBOT_DEFAULTS 貼上行與命令列參數，並寫入 level_result.json。

符號約定（與 2026-12-11 實車經驗規則對齊，與 tray_control.py 的 roll 符號相反，請特別注意）：
  * 托盤座標（/tray/ball）：原點在板子中心，+x 往前、+y 往左（單位 m）。
  * pitch_deg > 0：板子前緣偏低 → 球往 +x 加速（ax > 0）→ 需「增加 p4」把前緣抬高。
  * pitch_deg < 0：板子後緣偏低 → 球往 -x 加速（ax < 0）→ 需「減少 p4」把前緣壓低。
  * roll_deg  > 0：板子左側偏低 → 球往 +y 加速（ay > 0）→ 需「增加 p5」把左側抬高。
  * roll_deg  < 0：板子右側偏低 → 球往 -y 加速（ay < 0）→ 需「減少 p5」把左側壓低。
  * 因此兩軸更新式統一為：
      p4 += round(gain * pitch_deg / 0.24)
      p5 += round(gain * roll_deg  / 0.24)
  * 1 個伺服脈衝 = 0.24°，安全範圍限制在 [480, 540]。
"""
import os

# 在 import numpy 之前限制執行緒數，避免在 Jetson 上開多執行緒忙等搶 CPU
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
import collections
import json
import math
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime

import numpy as np

# ---------------------------------------------------------------------------
# 物理與機構常數
# ---------------------------------------------------------------------------
G = 9.81                    # 重力加速度 [m/s^2]
DEFAULT_BALL_K = 0.6        # 空心塑膠球滾動係數：a = k * g * sin(theta)
DEG_PER_PULSE = 0.24        # 匯流排伺服解析度：1 pulse = 0.24 deg
HOME_BASE = [500, 667, 14]  # 伺服 1~3 固定 home 脈衝
PULSE_LO, PULSE_HI = 480, 540

# 托盤可滾動半徑（板子前後 20 cm、左右 31 cm），超出視為掉出板子
RIM_X = 0.10                # [m]
RIM_Y = 0.155               # [m]

# 調平判定與擬合門檻
CONVERGE_DISP_M = 0.03      # 5 秒內總位移 < 3 cm 視為已水平
FIT_MAX_DISP_M = 0.08       # 擬合區間上限：位移 8 cm 內（避開邊緣與手接住）
FIT_MAX_TIME_S = 1.5        # 擬合區間常規上限：1.5 秒內
FIT_SLOW_TIME_S = 3.0       # 極小傾角慢滾時，若 1.5 秒還滾不到 3 cm，放寬到 3.0 秒
MIN_FIT_POINTS = 6          # 二次多項式擬合最少需要點數
MIN_FIT_TIME_S = 0.25       # 最短擬合時長 [s]
MIN_FIT_DISP_M = 0.02       # 有效滾動段最小位移 [m]
MIN_CONVERGE_TIME_S = 1.5   # 判定已水平所需的最短觀測時長 [s]
MAX_FIT_RMS_M = 0.004       # 二次擬合總殘差上限 4 mm（超出代表有手部干擾）

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# 純計算函式（不依賴 ROS，可離線單獨匯入測試）
# ---------------------------------------------------------------------------
def _central_vel(t: np.ndarray, x: np.ndarray, y: np.ndarray, half_win: int):
    """用 ±half_win 點的中央差分估計速度 (vx, vy)，邊界自動縮短視窗。"""
    n = len(t)
    vx = np.zeros(n, dtype=float)
    vy = np.zeros(n, dtype=float)
    for i in range(n):
        j0 = max(0, i - half_win)
        j1 = min(n - 1, i + half_win)
        dt = t[j1] - t[j0]
        if dt > 1e-6:
            vx[i] = (x[j1] - x[j0]) / dt
            vy[i] = (y[j1] - y[j0]) / dt
    return vx, vy


def estimate_tilt(t, x, y, k: float = DEFAULT_BALL_K):
    """從單次放球軌跡 (t, x, y) 估計板子傾角。

    參數：
      t, x, y : 等長序列，時間 [s] 與球在托盤座標的位置 [m]（+x 往前、+y 往左）。
      k       : 滾動慣量係數，空心塑膠球為 0.6（a = k * g * sin(theta)）。

    回傳：
      (pitch_deg, roll_deg, info)
      - 符號：pitch_deg > 0 表示前面偏低（球往 +x 滾，需加 p4）；
              roll_deg  > 0 表示左邊偏低（球往 +y 滾，需加 p5）。
      - 若已水平：回傳 (0.0, 0.0, info)，info['valid']=True, info['converged']=True。
      - 若資料無效：回傳 (nan, nan, info)，info['valid']=False, info['reason']=原因。
    """
    info = {
        'valid': False,
        'converged': False,
        'reason': '',
    }

    t_arr = np.asarray(t, dtype=float).ravel()
    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()
    if len(t_arr) == 0 or not (len(t_arr) == len(x_arr) == len(y_arr)):
        info['reason'] = '輸入長度為空或不一致'
        return float('nan'), float('nan'), info

    # 1. 過濾 NaN/Inf，按時間排序並去除重複時間戳
    finite = np.isfinite(t_arr) & np.isfinite(x_arr) & np.isfinite(y_arr)
    t_arr, x_arr, y_arr = t_arr[finite], x_arr[finite], y_arr[finite]
    if len(t_arr) < MIN_FIT_POINTS:
        info['reason'] = f'有效資料點太少 ({len(t_arr)})'
        return float('nan'), float('nan'), info

    order = np.argsort(t_arr)
    t_arr, x_arr, y_arr = t_arr[order], x_arr[order], y_arr[order]
    uniq = np.concatenate(([True], np.diff(t_arr) > 1e-6))
    t_arr, x_arr, y_arr = t_arr[uniq], x_arr[uniq], y_arr[uniq]
    if len(t_arr) < MIN_FIT_POINTS:
        info['reason'] = f'去重後資料點太少 ({len(t_arr)})'
        return float('nan'), float('nan'), info

    # 2. 截斷球掉出板子後的資料（|x| > 0.10 或 |y| > 0.155）
    oob = (np.abs(x_arr) > RIM_X) | (np.abs(y_arr) > RIM_Y)
    if oob[0]:
        in_board = np.where(~oob)[0]
        if len(in_board) < MIN_FIT_POINTS:
            info['reason'] = '球不在板子範圍內'
            return float('nan'), float('nan'), info
        start_in = int(in_board[0])
        t_arr, x_arr, y_arr = t_arr[start_in:], x_arr[start_in:], y_arr[start_in:]
        oob = (np.abs(x_arr) > RIM_X) | (np.abs(y_arr) > RIM_Y)
    oob_idx = np.where(oob)[0]
    if len(oob_idx) > 0:
        cut = int(oob_idx[0])
        t_arr, x_arr, y_arr = t_arr[:cut], x_arr[:cut], y_arr[:cut]
    if len(t_arr) < MIN_FIT_POINTS:
        info['reason'] = f'板內有效資料點太少 ({len(t_arr)})'
        return float('nan'), float('nan'), info

    # 3. 若單次資料中出現超過 0.5 秒的大缺口（例如球掉出或被遮住後又放回），只保留第一段有效追蹤
    gaps = np.where(np.diff(t_arr) > 0.5)[0]
    if len(gaps) > 0:
        starts = np.concatenate(([0], gaps + 1))
        ends = np.concatenate((gaps + 1, [len(t_arr)]))
        picked = False
        for s, e in zip(starts, ends):
            if e - s >= MIN_FIT_POINTS:
                t_arr, x_arr, y_arr = t_arr[s:e], x_arr[s:e], y_arr[s:e]
                picked = True
                break
        if not picked:
            info['reason'] = '連續追蹤段資料點太少'
            return float('nan'), float('nan'), info

    n = len(t_arr)
    duration = float(t_arr[-1] - t_arr[0])
    info['duration_s'] = duration

    # 4. 檢查是否已水平（總位移 < 3 cm）
    n_init = min(5, max(1, n // 10))
    x0_ref = float(np.median(x_arr[:n_init]))
    y0_ref = float(np.median(y_arr[:n_init]))
    disp_all = np.hypot(x_arr - x0_ref, y_arr - y0_ref)
    max_disp = float(disp_all.max())
    info['max_disp_m'] = max_disp

    if max_disp < CONVERGE_DISP_M:
        if duration < MIN_CONVERGE_TIME_S:
            info['reason'] = f'觀測時間太短 ({duration:.2f} s) 且位移小，無法判定'
            return float('nan'), float('nan'), info
        info['valid'] = True
        info['converged'] = True
        info['reason'] = f'{duration:.1f}s 內位移僅 {max_disp * 100:.2f} cm (< 3 cm)，已水平'
        return 0.0, 0.0, info

    # 5. 自動尋找「放手後開始持續滾動」的起點 i_start
    #    用 ±2 點平滑速度抓出連續運動區間，略過先前「手把球擺好後扶住靜止」的小幅移動；
    #    再用 ±1 點中央差分保留急停/放手瞬間的清晰邊界。
    vx1, vy1 = _central_vel(t_arr, x_arr, y_arr, half_win=1)
    spd1 = np.hypot(vx1, vy1)
    vx2, vy2 = _central_vel(t_arr, x_arr, y_arr, half_win=2)
    spd2 = np.hypot(vx2, vy2)

    v_still = 0.020  # 2 cm/s 以下視為靜止或手扶微動
    moving = spd2 >= v_still
    for i in range(1, n - 1):
        if moving[i - 1] and moving[i + 1]:
            moving[i] = True

    runs = []
    i = 0
    while i < n:
        if moving[i]:
            a = i
            while i < n and moving[i]:
                i += 1
            b = i
            a0 = max(0, a - 1)  # 往前多收一點作為放手起點
            d_run = float(np.hypot(x_arr[a0:b] - x_arr[a0], y_arr[a0:b] - y_arr[a0]).max())
            runs.append((a0, b, d_run))
        else:
            i += 1

    # 取第一個位移達 3 cm 的連續滾動段
    chosen = None
    for a0, b, d_run in runs:
        if d_run >= CONVERGE_DISP_M:
            chosen = (a0, b)
            break

    slow_roll = False
    if chosen is None:
        # 總位移 >= 3 cm，但速度始終低於 2 cm/s（極小傾角的緩慢滾動）
        slow_roll = True
        over = np.where(disp_all >= 0.004)[0]
        a0 = int(over[0]) if len(over) > 0 else 0
        while a0 > 0 and disp_all[a0 - 1] > 0.001:
            a0 -= 1
        chosen = (a0, n)

    i_start, i_run_end = chosen
    # 細修起點：若起點處還在靜止邊緣，推進到剛啟動的前一幀
    if spd1[i_start] < 0.020:
        while i_start + 1 < i_run_end and spd1[i_start] < 0.012:
            i_start += 1
        if i_start > chosen[0]:
            i_start -= 1

    ts = t_arr[i_start:i_run_end] - t_arr[i_start]
    xs = x_arr[i_start:i_run_end]
    ys = y_arr[i_start:i_run_end]
    disp = np.hypot(xs - xs[0], ys - ys[0])
    s1 = spd1[i_start:i_run_end]

    # 6. 截出等加速度擬合終點 i_end：
    #    - 正常限制在位移 <= 8 cm 且時間 <= 1.5 s 內；
    #    - 若屬於極小傾角慢滾（1.5 s 時位移仍 < 3 cm），放寬時長至 3.0 s 仍保持 <= 8 cm；
    #    - 若球中途被人手接住或撞邊減速（位移回縮、或高速下急煞），提前截斷不含減速幀。
    at_1p5 = np.where(ts <= FIT_MAX_TIME_S)[0]
    disp_at_1p5 = float(disp[at_1p5[-1]]) if len(at_1p5) > 0 else 0.0
    max_time_s = FIT_SLOW_TIME_S if (slow_roll or disp_at_1p5 < CONVERGE_DISP_M) else FIT_MAX_TIME_S

    i_end = len(ts)
    peak_spd = 0.0
    for idx in range(1, len(ts)):
        if s1[idx - 1] > peak_spd:
            peak_spd = s1[idx - 1]
        if ts[idx] > max_time_s or disp[idx] > FIT_MAX_DISP_M:
            i_end = idx
            break
        # 偵測位移回縮（手接住拉回或邊緣反彈）
        if idx >= 4 and disp[idx - 1] > 0.02 and disp[idx] < disp[idx - 1] - 0.002:
            i_end = idx - 1
            break
        # 偵測高速急煞（手接住但尚未拉回，速度驟降或加速度 < -0.5 m/s^2）
        if idx >= 4 and disp[idx - 1] > 0.02 and peak_spd > 0.09:
            dv_dt = (s1[idx] - s1[idx - 2]) / max(ts[idx] - ts[idx - 2], 1e-6)
            if s1[idx] < 0.65 * peak_spd or dv_dt < -0.5:
                i_end = max(1, idx - 1)
                break

    ts_fit = ts[:i_end]
    xs_fit = xs[:i_end]
    ys_fit = ys[:i_end]
    fit_dt = float(ts_fit[-1] - ts_fit[0]) if len(ts_fit) >= 2 else 0.0
    fit_disp = float(disp[i_end - 1]) if i_end >= 1 else 0.0

    if len(ts_fit) < MIN_FIT_POINTS or fit_dt < MIN_FIT_TIME_S or fit_disp < MIN_FIT_DISP_M:
        info['reason'] = (
            f'有效滾動段不足 (n={len(ts_fit)}, dt={fit_dt:.2f}s, disp={fit_disp * 100:.1f}cm)'
        )
        return float('nan'), float('nan'), info

    # 7. 二次多項式擬合等加速度運動：p(t) = 0.5 * a * t^2 + v0 * t + p0
    px = np.polyfit(ts_fit, xs_fit, 2)
    py = np.polyfit(ts_fit, ys_fit, 2)
    ax = float(2.0 * px[0])
    ay = float(2.0 * py[0])
    rms_x = float(np.sqrt(np.mean((xs_fit - np.polyval(px, ts_fit)) ** 2)))
    rms_y = float(np.sqrt(np.mean((ys_fit - np.polyval(py, ts_fit)) ** 2)))
    rms_tot = math.hypot(rms_x, rms_y)

    if rms_tot > MAX_FIT_RMS_M:
        info['reason'] = f'二次擬合殘差過大 ({rms_tot * 1000:.1f} mm)，可能有手部干擾'
        info['rms_x_mm'] = rms_x * 1000.0
        info['rms_y_mm'] = rms_y * 1000.0
        return float('nan'), float('nan'), info

    # 8. 由 a = k * g * sin(theta) 換算傾角（度）
    #    ax > 0（往前滾）→ pitch_deg > 0（前面低，需增加 p4）
    #    ay > 0（往左滾）→ roll_deg  > 0（左邊低，需增加 p5）
    g_eff = k * G
    pitch_deg = float(math.degrees(math.asin(max(-1.0, min(1.0, ax / g_eff)))))
    roll_deg = float(math.degrees(math.asin(max(-1.0, min(1.0, ay / g_eff)))))

    info.update({
        'valid': True,
        'converged': False,
        't_release': float(t_arr[i_start]),
        't_end': float(t_arr[i_start + i_end - 1]),
        'fit_n': int(len(ts_fit)),
        'fit_dt': fit_dt,
        'fit_disp_m': fit_disp,
        'ax': ax,
        'ay': ay,
        'rms_x_mm': rms_x * 1000.0,
        'rms_y_mm': rms_y * 1000.0,
        'reason': 'ok',
    })
    return pitch_deg, roll_deg, info


def compute_pulse_update(p4: int, p5: int, pitch_deg: float, roll_deg: float,
                         gain: float, max_step: int):
    """依傾角與經驗規則計算下一輪 (p4, p5)，套用單步上限與 [480, 540] 邊界保護。"""
    raw_dp4 = int(round(gain * pitch_deg / DEG_PER_PULSE))
    raw_dp5 = int(round(gain * roll_deg / DEG_PER_PULSE))
    dp4 = max(-max_step, min(max_step, raw_dp4))
    dp5 = max(-max_step, min(max_step, raw_dp5))
    new_p4 = max(PULSE_LO, min(PULSE_HI, p4 + dp4))
    new_p5 = max(PULSE_LO, min(PULSE_HI, p5 + dp5))
    return new_p4, new_p5, new_p4 - p4, new_p5 - p5


# ---------------------------------------------------------------------------
# 離線驗證模式（--offline FILE.npz，不依賴 ROS）
# ---------------------------------------------------------------------------
def _load_ball_npz(path: str):
    """讀取 .npz 內的球軌跡，以及可選的 *_tray_tilt_cmd（用於排除主動追球段）。"""
    data = np.load(path, allow_pickle=True)
    keys = list(data.keys())

    ball_key = None
    for cand in keys:
        if cand.endswith('tray_ball') or cand == 'ball':
            ball_key = cand
            break

    if ball_key is not None:
        arr = np.asarray(data[ball_key], dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 4:
            raise ValueError(f'{ball_key} 形狀非預期：{arr.shape}')
        # ros2 bag 匯出的 (N, 5) 格式為 [t_recv, t_header, x, y, z]；(N, 4) 則為 [t, x, y, z]
        if arr.shape[1] >= 5:
            t, x, y = arr[:, 1], arr[:, 2], arr[:, 3]
        else:
            t, x, y = arr[:, 0], arr[:, 1], arr[:, 2]
    elif {'t', 'x', 'y'}.issubset(keys):
        ball_key = 't,x,y'
        t = np.asarray(data['t'], dtype=float)
        x = np.asarray(data['x'], dtype=float)
        y = np.asarray(data['y'], dtype=float)
    else:
        raise ValueError(f'找不到球位置欄位（現有欄位：{keys}）')

    cmd_arr = None
    for cand in keys:
        if cand.endswith('tray_tilt_cmd'):
            cmd_arr = np.asarray(data[cand], dtype=float)
            break
    return t, x, y, ball_key, cmd_arr


def _active_cmd_mask(t_ball: np.ndarray, cmd_arr: np.ndarray,
                     half_win_s: float = 0.5, swing_deg: float = 0.5):
    """標記板子正在主動傾倒追球（例如 B3）的時間點。

    在 mode:=gravity 靜止調平時，tilt_cmd 幾乎固定（變動 < 0.2°）；
    在 mode:=ball（B3）時，tilt_cmd 會大幅擺動（> 1°），這段不應當作自由滾動。
    """
    active = np.zeros(len(t_ball), dtype=bool)
    if cmd_arr is None or cmd_arr.ndim != 2 or len(cmd_arr) < 5 or cmd_arr.shape[1] < 4:
        return active
    t_cmd = cmd_arr[:, 1] if cmd_arr.shape[1] >= 5 else cmd_arr[:, 0]
    c_roll = cmd_arr[:, 2]
    c_pitch = cmd_arr[:, 3]
    for i, tb in enumerate(t_ball):
        j0 = int(np.searchsorted(t_cmd, tb - half_win_s, side='left'))
        j1 = int(np.searchsorted(t_cmd, tb + half_win_s, side='right'))
        if j1 - j0 >= 3:
            rp = float(np.nanmax(c_roll[j0:j1]) - np.nanmin(c_roll[j0:j1]))
            pp = float(np.nanmax(c_pitch[j0:j1]) - np.nanmin(c_pitch[j0:j1]))
            if rp > swing_deg or pp > swing_deg:
                active[i] = True
    return active


def run_offline(path: str, k: float = DEFAULT_BALL_K, gain: float = 0.8,
                t_range=None):
    """離線分析 .npz 紀錄檔，分段呼叫 estimate_tilt 並印出摘要。"""
    t_raw, x_raw, y_raw, ball_key, cmd_arr = _load_ball_npz(path)
    t0 = float(t_raw[0])
    t_rel = t_raw - t0

    active_mask = _active_cmd_mask(t_raw, cmd_arr)
    if active_mask.any():
        t_act = t_rel[active_mask]
        print(f'[離線] {path}（欄位：{ball_key}，總長 {t_rel[-1]:.1f}s）')
        print(f'       偵測到主動追球區間 t=[{t_act[0]:.1f}, {t_act[-1]:.1f}]s（tilt_cmd 擺幅 > 0.5°），已自動排除')
    else:
        print(f'[離線] {path}（欄位：{ball_key}，總長 {t_rel[-1]:.1f}s）')

    valid_mask = np.isfinite(t_rel) & np.isfinite(x_raw) & np.isfinite(y_raw) & (~active_mask)
    if t_range is not None:
        valid_mask &= (t_rel >= t_range[0]) & (t_rel <= t_range[1])

    idx = np.where(valid_mask)[0]
    if len(idx) == 0:
        print('沒有可分析的有效球位置資料。')
        return

    # 依 NaN 缺口或 > 0.5s 時間斷層切分成多次放球段落
    splits = np.where((np.diff(idx) > 8) | (np.diff(t_rel[idx]) > 0.5))[0] + 1
    segments = np.split(idx, splits)

    # 若有 tilt_cmd，記錄它首次出現時間，用來註記「調平節點尚未啟動前」的靜止段
    cmd_start_rel = None
    if cmd_arr is not None and len(cmd_arr) > 0:
        t_cmd0 = float(cmd_arr[0, 1] if cmd_arr.shape[1] >= 5 else cmd_arr[0, 0])
        cmd_start_rel = t_cmd0 - t0

    rolling_pitches, rolling_rolls = [], []
    n_conv = 0
    n_invalid = 0

    for si, seg in enumerate(segments, 1):
        if len(seg) < MIN_FIT_POINTS:
            continue
        ts, xs, ys = t_rel[seg], x_raw[seg], y_raw[seg]
        pitch, roll, info = estimate_tilt(ts, xs, ys, k=k)
        tag = ''
        if cmd_start_rel is not None and ts[-1] < cmd_start_rel:
            tag = ' [節點啟動前]'

        if not info['valid']:
            n_invalid += 1
            print(f'  段落 {si:2d} t=[{ts[0]:6.2f}, {ts[-1]:6.2f}]s (n={len(seg):3d}) -> '
                  f'無效：{info["reason"]}{tag}')
        elif info['converged']:
            n_conv += 1
            print(f'  段落 {si:2d} t=[{ts[0]:6.2f}, {ts[-1]:6.2f}]s (n={len(seg):3d}) -> '
                  f'已水平（{info["reason"]}）{tag}')
        else:
            rolling_pitches.append(pitch)
            rolling_rolls.append(roll)
            print(
                f'  段落 {si:2d} t=[{ts[0]:6.2f}, {ts[-1]:6.2f}]s (n={len(seg):3d}) -> '
                f'pitch={pitch:+5.2f}°  roll={roll:+5.2f}°  '
                f'(擬合 {info["t_release"]:.2f}..{info["t_end"]:.2f}s, n={info["fit_n"]}, '
                f'disp={info["fit_disp_m"] * 100:.1f}cm, '
                f'rms={info["rms_x_mm"]:.2f}/{info["rms_y_mm"]:.2f}mm){tag}'
            )

    print('-' * 72)
    if rolling_pitches:
        mp = float(np.mean(rolling_pitches))
        mr = float(np.mean(rolling_rolls))
        medp = float(np.median(rolling_pitches))
        medr = float(np.median(rolling_rolls))
        dp4 = int(round(gain * mp / DEG_PER_PULSE))
        dp5 = int(round(gain * mr / DEG_PER_PULSE))
        print(
            f'自由滾動有效段：{len(rolling_pitches)} 段（已水平 {n_conv} 段，無效 {n_invalid} 段）\n'
            f'  平均傾角：pitch = {mp:+.2f}°（前面低），roll = {mr:+.2f}°（左邊低）\n'
            f'  中位傾角：pitch = {medp:+.2f}°，roll = {medr:+.2f}°\n'
            f'  建議單輪脈衝調整（gain={gain}）：Δp4 = {dp4:+d}，Δp5 = {dp5:+d}'
        )
    elif n_conv > 0:
        print(f'所有有效段皆已水平（共 {n_conv} 段，無效 {n_invalid} 段），無需調整脈衝。')
    else:
        print(f'無有效滾動或收斂段落（無效 {n_invalid} 段）。')


# ---------------------------------------------------------------------------
# ROS 2 主流程（僅在非離線模式時才動態匯入 rclpy）
# ---------------------------------------------------------------------------
class _TrayNodeRunner:
    """管理 tray_level_node.py 子程序，確保任何例外或中斷都能乾淨關閉手臂節點。"""

    def __init__(self, script_path: str):
        self.script_path = script_path
        self.proc = None
        self._tail = collections.deque(maxlen=40)
        self._drain_thread = None

    def start(self, p4: int, p5: int):
        pulses_arg = f'home_pulses:=[{HOME_BASE[0]},{HOME_BASE[1]},{HOME_BASE[2]},{p4},{p5}]'
        cmd = [
            sys.executable, self.script_path,
            '--ros-args', '-p', 'mode:=gravity', '-p', pulses_arg,
        ]
        self._tail.clear()
        # 開新 process group，避免主程式收 Ctrl+C 時訊號行為不可控，統一由 stop() 送 SIGINT
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        # 背景持續讀完子程序輸出，避免 64KB pipe 塞滿造成死鎖，同時保留最後幾行供除錯
        self._drain_thread = threading.Thread(target=self._drain_output, daemon=True)
        self._drain_thread.start()

    def _drain_output(self):
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                self._tail.append(line.rstrip())
        except Exception:
            pass

    def wait_ready(self, wait_s: float = 7.0):
        """等待陀螺儀歸零與手臂到位；若中途節點當掉則立刻回報錯誤。"""
        t_end = time.monotonic() + wait_s
        while time.monotonic() < t_end:
            if self.proc is not None and self.proc.poll() is not None:
                rc = self.proc.returncode
                tail = '\n'.join(self._tail)
                raise RuntimeError(f'tray_level_node.py 提前結束 (code={rc})：\n{tail}')
            time.sleep(0.2)

    def stop(self, home_wait_s: float = 2.0):
        """送 SIGINT 讓 tray_level_node.py 執行 go_home()，並確保子程序確實結束。"""
        proc = self.proc
        if proc is None:
            return
        self.proc = None
        if proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.terminate()
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
            except ProcessLookupError:
                pass
            # tray_level_node.py 的 go_home() 送出 2 秒回位指令後 0.3 秒即退出，留時間讓手臂走完
            if home_wait_s > 0:
                time.sleep(home_wait_s)
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass


def _make_ball_recorder_node(ball_topic: str = '/tray/ball'):
    """建立只訂閱 /tray/ball 的極簡 ROS 2 節點（不發布任何 cmd_vel 或伺服指令）。"""
    import rclpy
    from geometry_msgs.msg import PointStamped
    from rclpy.node import Node

    class BallRecorderNode(Node):
        def __init__(self):
            super().__init__('level_home_recorder')
            self.recording = False
            self.samples = []  # [(t_s, x_m, y_m), ...]
            self.create_subscription(PointStamped, ball_topic, self._on_ball, 10)

        def _on_ball(self, msg: PointStamped):
            if not self.recording:
                return
            t_hdr = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            t_use = t_hdr if t_hdr > 0.0 else time.time()
            self.samples.append((t_use, float(msg.point.x), float(msg.point.y)))

        def record(self, duration_s: float):
            """先清掉佇列舊訊息，再錄製 duration_s 秒回傳 (t, x, y) numpy 陣列。"""
            self.recording = False
            for _ in range(20):
                rclpy.spin_once(self, timeout_sec=0.0)
            self.samples = []
            self.recording = True
            t_end = time.monotonic() + duration_s
            try:
                while time.monotonic() < t_end:
                    rem = t_end - time.monotonic()
                    rclpy.spin_once(self, timeout_sec=min(0.05, max(0.005, rem)))
            finally:
                self.recording = False
            if not self.samples:
                empty = np.empty(0, dtype=float)
                return empty, empty, empty
            arr = np.asarray(self.samples, dtype=float)
            return arr[:, 0], arr[:, 1], arr[:, 2]

    return BallRecorderNode()


def _print_final_summary(p4: int, p5: int, converged: bool, rounds_log: list, out_path: str):
    pulses = HOME_BASE + [p4, p5]
    pulses_compact = ','.join(str(v) for v in pulses)
    status = '已收斂（板子水平）' if converged else '未完全收斂（達到最大輪數或邊界）'
    print('\n' + '=' * 64)
    print(f'調平結束：{status}')
    print(f'最終 home_pulses：{pulses}')
    print('\n貼到 code/tray_level_node.py 的 ROBOT_DEFAULTS：')
    print(f"                  'home_pulses': {pulses},")
    print('\n命令列直接貼上參數：')
    print(f'  -p home_pulses:="[{pulses_compact}]"')
    print('=' * 64)

    payload = {
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'converged': converged,
        'final_home_pulses': pulses,
        'p4': p4,
        'p5': p5,
        'rounds': rounds_log,
    }
    with open(out_path, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f'各輪結果已寫入：{out_path}')


def run_ros_leveling(args):
    """執行實車 ROS 2 自動迭代調平主流程。"""
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    p4, p5 = args.start_p4, args.start_p5
    p4 = max(PULSE_LO, min(PULSE_HI, p4))
    p5 = max(PULSE_LO, min(PULSE_HI, p5))

    tray_node_script = os.path.join(HERE, 'tray_level_node.py')
    if not args.dry_run and not os.path.exists(tray_node_script):
        raise FileNotFoundError(f'找不到調平節點腳本：{tray_node_script}')

    runner = _TrayNodeRunner(tray_node_script)
    rounds_log = []
    converged = False
    node = None

    # 自己處理訊號，確保任何中斷都會進 finally 關閉子程序與 ROS
    def _on_signal(signum, frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _on_signal)

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = _make_ball_recorder_node('/tray/ball')
        print(f'開始自動調平：起始 p4={p4}, p5={p5} | 最多 {args.max_rounds} 輪，每輪 {args.trials} 次，'
              f'gain={args.gain}, max_step={args.max_step}'
              + (' [dry-run]' if args.dry_run else ''))

        for rnd in range(1, args.max_rounds + 1):
            print(f'\n--- 第 {rnd}/{args.max_rounds} 輪：home_pulses={HOME_BASE + [p4, p5]} ---')

            if not args.dry_run:
                print('啟動 tray_level_node.py（mode:=gravity），請保持車子靜止，等待 7 秒...')
                runner.start(p4, p5)
                runner.wait_ready(7.0)
                print('手臂已到位。')
            else:
                print('[dry-run] 跳過啟動 tray_level_node.py，直接讀取 /tray/ball。')

            trial_records = []
            for ti in range(1, args.trials + 1):
                input(f'  [第 {ti}/{args.trials} 次] 請將球放在板子正中央並扶住，就緒後按 Enter...')
                print('  檢查球位置（扶住 1.5 秒）...')
                th, xh, yh = node.record(1.5)
                mh = np.isfinite(xh) & np.isfinite(yh)
                hold_info = {'n_valid': int(mh.sum())}
                if mh.sum() == 0:
                    print('  ⚠️⚠️ 警告：扶住期間未收到有效 /tray/ball，請檢查 ball_tracker.py 或是否遮住球！')
                    hold_info['warning'] = 'no_ball'
                else:
                    mx = float(np.mean(xh[mh]))
                    my = float(np.mean(yh[mh]))
                    hold_info['mean_x_m'] = mx
                    hold_info['mean_y_m'] = my
                    if abs(mx) > 0.01 or abs(my) > 0.01:
                        print(
                            f'  ⚠️⚠️ 警告：球位置不在中心（x={mx * 100:+.2f} cm, y={my * 100:+.2f} cm），'
                            '可能是球沒放在中心或相機校正（ball_map.json）失效'
                        )
                        hold_info['warning'] = 'off_center'
                    else:
                        print(f'  中心位置正常（x={mx * 100:+.2f} cm, y={my * 100:+.2f} cm）')

                print('  >>> 請放手！（錄製 5 秒）')
                t_rel, x_rel, y_rel = node.record(5.0)
                pitch, roll, info = estimate_tilt(t_rel, x_rel, y_rel, k=args.k)

                if not info['valid']:
                    print(f'  結果：無效（{info["reason"]}）')
                elif info['converged']:
                    print(f'  結果：已水平（{info["reason"]}）')
                else:
                    print(
                        f'  結果：pitch={pitch:+.2f}°（前低+），roll={roll:+.2f}°（左低+） '
                        f'[擬合 {info["fit_n"]} 點, rms={info["rms_x_mm"]:.1f}/{info["rms_y_mm"]:.1f}mm]'
                    )

                trial_records.append({
                    'trial': ti,
                    'hold': hold_info,
                    'valid': bool(info['valid']),
                    'converged': bool(info['converged']),
                    'pitch_deg': None if math.isnan(pitch) else round(pitch, 4),
                    'roll_deg': None if math.isnan(roll) else round(roll, 4),
                    'reason': info.get('reason', ''),
                })

            valid_trials = [tr for tr in trial_records if tr['valid']]
            round_entry = {
                'round': rnd,
                'p4': p4,
                'p5': p5,
                'trials': trial_records,
                'n_valid': len(valid_trials),
            }

            if not valid_trials:
                print('本輪無任何有效量測，維持原脈衝不變。')
                round_entry['action'] = 'no_valid_trials'
                rounds_log.append(round_entry)
                if not args.dry_run:
                    print('關閉調平節點（手臂回 home）...')
                    runner.stop(home_wait_s=2.0)
                if args.dry_run:
                    break
                continue

            if all(tr['converged'] for tr in valid_trials):
                print(f'本輪 {len(valid_trials)}/{args.trials} 次有效量測皆已水平，調平完成！')
                converged = True
                round_entry['avg_pitch_deg'] = 0.0
                round_entry['avg_roll_deg'] = 0.0
                round_entry['action'] = 'converged'
                rounds_log.append(round_entry)
                if not args.dry_run:
                    print('關閉調平節點（手臂回 home）...')
                    runner.stop(home_wait_s=2.0)
                break

            avg_pitch = float(np.mean([tr['pitch_deg'] for tr in valid_trials]))
            avg_roll = float(np.mean([tr['roll_deg'] for tr in valid_trials]))
            new_p4, new_p5, dp4, dp5 = compute_pulse_update(
                p4, p5, avg_pitch, avg_roll, args.gain, args.max_step
            )
            round_entry.update({
                'avg_pitch_deg': round(avg_pitch, 4),
                'avg_roll_deg': round(avg_roll, 4),
                'dp4': dp4,
                'dp5': dp5,
                'next_p4': new_p4,
                'next_p5': new_p5,
            })
            rounds_log.append(round_entry)

            print(
                f'本輪平均（{len(valid_trials)} 次有效）：pitch={avg_pitch:+.2f}°, roll={avg_roll:+.2f}° '
                f'→ 調整 Δp4={dp4:+d}, Δp5={dp5:+d} → 新值 ({new_p4}, {new_p5})'
            )

            p4, p5 = new_p4, new_p5
            if args.dry_run:
                print('[dry-run] 試算完成，不啟動節點也不進入下一輪。')
                break

            print('關閉調平節點（手臂回 home）...')
            runner.stop(home_wait_s=2.0)

            if dp4 == 0 and dp5 == 0:
                print('脈衝調整量為 0（傾角已小於半格或達 [480, 540] 上下限），結束迭代。')
                break

    except KeyboardInterrupt:
        print('\n收到中斷訊號，正在安全關閉調平節點...')
    finally:
        # 收尾階段忽略重複的 Ctrl+C，確保子程序一定被關掉
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)
        runner.stop(home_wait_s=0.0)
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()

    _print_final_summary(p4, p5, converged, rounds_log, os.path.abspath('level_result.json'))


# ---------------------------------------------------------------------------
# 命令列介面
# ---------------------------------------------------------------------------
def _parse_pair(text: str, cast=int):
    parts = [s.strip() for s in text.split(',')]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f'需要兩個以逗號分隔的數值，收到：{text}')
    return cast(parts[0]), cast(parts[1])


def build_parser():
    ap = argparse.ArgumentParser(
        description='JetAuto Pro 托盤 home pose 自動調平工具（實車 ROS 2 / 離線 .npz 驗證）'
    )
    ap.add_argument('--start', default='509,504',
                    help='p4,p5 起始脈衝值（預設 509,504）')
    ap.add_argument('--max-rounds', type=int, default=6,
                    help='最多迭代輪數（預設 6）')
    ap.add_argument('--trials', type=int, default=3,
                    help='每輪放球次數取平均（預設 3）')
    ap.add_argument('--gain', type=float, default=0.8,
                    help='步長比例增益，避免過度修正（預設 0.8）')
    ap.add_argument('--max-step', type=int, default=8,
                    help='每輪每顆伺服最多調整脈衝數（預設 8）')
    ap.add_argument('--k', type=float, default=DEFAULT_BALL_K,
                    help='球體滾動加速度係數 k（預設 0.6，空心塑膠球）')
    ap.add_argument('--dry-run', action='store_true',
                    help='不啟動 tray_level_node.py，只收資料計算傾角與建議值')
    ap.add_argument('--offline', metavar='FILE.npz',
                    help='離線驗證模式：只用 estimate_tilt 分析 .npz 檔並印出結果')
    ap.add_argument('--t-range', default=None,
                    help='離線模式可選：只分析指定相對時間區間 START,END（秒）')
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    args.start_p4, args.start_p5 = _parse_pair(args.start, int)

    if args.offline:
        t_range = _parse_pair(args.t_range, float) if args.t_range else None
        run_offline(args.offline, k=args.k, gain=args.gain, t_range=t_range)
        return

    run_ros_leveling(args)


if __name__ == '__main__':
    main()
