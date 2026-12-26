"""Repeatable test courses.

【中文】固定的測試路線。車子從 (0, 0) 出發，朝 +x。尺寸都是 GUESS，
做了實際場地之後改成一樣的尺寸。每條路線 = 路徑 + 地形元素（見 terrain.py）。

單項路線（一次只測一種地形，方便看哪個方法在哪種情況失效）：
  flat        平地（只有加速、減速）
  bump        1 cm 半圓凸起，左右輪同時壓到
  side_bump   1 cm 凸起只在左邊 → 突然的 roll 衝擊
  sill        1 cm 方形門檻
  washboard   8 條 6 mm 凸起（搓衣板）→ 連續震動
  pothole     左輪壓過 2 cm 深的坑
  carpet      8 mm 厚的軟墊
  rough       2 m 長的隨機起伏地面（每個 seed 都不一樣）
  ramp10      10° 上坡 → 平台 → 下坡
  ramp15      15° 上坡 → 平台 → 下坡
  diag_ramp   15° 斜坡，斜 45° 開上去 → pitch 和 roll 同時出現
  twist       只有左邊輪子開上 15° 斜坡 → 車身扭轉，可能有一輪懸空
  bank_left   側傾坡 15°，左高右低（車頭朝前）
  bank_right  側傾坡 15°，右高左低
  scurve      平地上的 S 彎（半徑 0.6 m）→ 離心加速度
綜合路線：
  grand       隨機起伏 → 單邊凸起 → 坑洞 → S 彎 → 側傾坡 → 搓衣板 → 15° 斜坡 → 扭轉
"""
import math

import numpy as np

from .terrain import Course
from .terrain import TerrainFeature as T

S0 = 0.8           # where the first feature starts on single-item courses, m
RUNOUT = 1.0       # straight distance after the last feature, m


def _straight(name, features, desc, extra=0.0):
    """Single-item course: a straight path long enough to clear the last feature."""
    end = max([f.s + f.extent_u() for f in features], default=S0) + RUNOUT + extra
    return Course(name, [('line', end)], features, desc)


def _build():
    c = {}
    c['flat'] = Course('flat', [('line', 2.0)], [], 'flat floor: only accel / decel')
    c['bump'] = _straight('bump', [T('bump', S0, height=0.01)], '1 cm cable, both sides')
    c['side_bump'] = _straight('side_bump', [T('side_bump', S0, side='left', height=0.01)],
                               '1 cm cable under the left wheels only')
    c['sill'] = _straight('sill', [T('sill', S0, height=0.01, width=0.04)], '1 cm door sill')
    c['washboard'] = _straight('washboard', [T('washboard', S0, height=0.006, count=8, spacing=0.08)],
                               '8 strips, 6 mm, 8 cm apart')
    c['pothole'] = _straight('pothole', [T('pothole', S0, side='left', length=0.15, depth=0.02,
                                           lateral=0.3)], '2 cm deep pothole under the left wheels')
    c['carpet'] = _straight('carpet', [T('carpet', S0, height=0.008, length=1.2)], '8 mm soft carpet')
    c['rough'] = _straight('rough', [T('rough', 0.6, length=2.0, amplitude=0.008, wavelength=0.25)],
                           'random bumpy ground, 8 mm RMS (new pattern every seed)')
    c['ramp10'] = _straight('ramp10', [T('ramp', S0, height=0.06, slope_deg=10, plateau=0.5)],
                            '10 deg up, plateau, down')
    c['ramp15'] = _straight('ramp15', [T('ramp', S0, height=0.08, slope_deg=15, plateau=0.5)],
                            '15 deg up, plateau, down')
    c['diag_ramp'] = _straight('diag_ramp', [T('ramp', S0, yaw_deg=45, height=0.06, slope_deg=15,
                                               plateau=0.5, lateral=4.0)],
                               '15 deg ramp crossed at 45 deg: pitch and roll together', extra=0.6)
    c['twist'] = _straight('twist', [T('twist', S0, side='left', height=0.04, slope_deg=15, plateau=0.4)],
                           '15 deg ramp under the left wheels only: chassis twists')
    c['bank_left'] = _straight('bank_left', [T('bank', S0, angle_deg=15, length=0.8, transition=0.4,
                                               lateral=0.8)], '15 deg cross slope, left side high')
    c['bank_right'] = _straight('bank_right', [T('bank', S0, angle_deg=-15, length=0.8, transition=0.4,
                                                 lateral=0.8)], '15 deg cross slope, right side high')
    c['scurve'] = Course('scurve', [('line', 0.8), ('arc', 0.6, 90), ('arc', 0.6, -90), ('line', 1.2)],
                         [], 'S bend on flat floor, radius 0.6 m: centripetal acceleration')

    # ---- combined route: straight 4 m -> S bend (R 0.8) -> straight 6.4 m
    s1 = 4.0 + math.pi * 0.8           # arc length where the S bend ends
    c['grand'] = Course('grand', [('line', 4.0), ('arc', 0.8, 90), ('arc', 0.8, -90), ('line', 6.4)], [
        T('rough', 0.6, length=1.2, amplitude=0.008, wavelength=0.25),
        T('side_bump', 2.2, side='right', height=0.01),
        T('pothole', 2.8, side='left', length=0.15, depth=0.02, lateral=0.3),
        T('bank', s1 + 0.4, angle_deg=12, length=0.6, transition=0.4, lateral=0.8),
        T('washboard', s1 + 2.1, height=0.006, count=6, spacing=0.08),
        T('ramp', s1 + 3.0, height=0.08, slope_deg=15, plateau=0.4),
        T('twist', s1 + 4.4, side='right', height=0.04, slope_deg=15, plateau=0.3),
    ], 'everything in one run')
    return c


COURSES = _build()
SINGLE_COURSES = [k for k in COURSES if k != 'grand']


RANDOM_KINDS = ['bump', 'side_bump', 'sill', 'washboard', 'pothole', 'carpet', 'rough',
                'ramp', 'diag_ramp', 'twist', 'bank']


def random_course(rng, n_features=(2, 5), name='random', weights=None):
    """Random training course for B4: straight sections with random terrain features,
    joined by random bends. Sizes are drawn around (and a bit beyond) the fixed courses.

    中文：B4 訓練用的隨機路線。直線段放隨機的地形元素（種類、大小、左右都隨機），
    直線段之間用隨機的彎道接起來。測試時用上面固定的路線，RL 訓練時沒看過。"""
    u = rng.uniform
    feats, segs, s = [], [], 0.0
    n = int(rng.integers(n_features[0], n_features[1] + 1))
    kinds = RANDOM_KINDS
    # weights: sampling weight per kind (B4 v2 picks the kinds the policy fails on more often)
    # 中文：weights 是每種地形被抽到的權重；B4 v2 訓練時，常掉球的地形會被抽得比較多。
    w = np.array([1.0 if weights is None else weights.get(k, 1.0) for k in kinds])
    w = w / w.sum()
    placed = []                                   # (kind, s_start, s_end) for the curriculum
    straight = u(0.6, 1.0)                        # run-up before the first feature
    for i in range(n):
        k = kinds[int(rng.choice(len(kinds), p=w))]
        side = ['left', 'right'][int(rng.integers(2))]
        fs = s + straight
        if k == 'bump':
            f = T('bump', fs, height=u(0.005, 0.012))
        elif k == 'side_bump':
            f = T('side_bump', fs, side=side, height=u(0.005, 0.012))
        elif k == 'sill':
            f = T('sill', fs, height=u(0.005, 0.010), width=u(0.02, 0.06))
        elif k == 'washboard':
            f = T('washboard', fs, height=u(0.003, 0.008), count=int(rng.integers(4, 10)), spacing=u(0.05, 0.12))
        elif k == 'pothole':
            f = T('pothole', fs, side=side, length=u(0.08, 0.2), depth=u(0.008, 0.025), lateral=0.3)
        elif k == 'carpet':
            f = T('carpet', fs, height=u(0.004, 0.012), length=u(0.6, 1.4))
        elif k == 'rough':
            f = T('rough', fs, length=u(1.0, 2.5), amplitude=u(0.003, 0.010), wavelength=u(0.15, 0.35))
        elif k == 'ramp':
            sl = u(5, 16)
            f = T('ramp', fs, height=u(0.03, 0.09), slope_deg=sl, plateau=u(0.3, 0.7))
        elif k == 'diag_ramp':
            f = T('ramp', fs, yaw_deg=u(25, 50) * (1 if side == 'left' else -1), height=u(0.03, 0.07),
                  slope_deg=u(8, 16), plateau=u(0.4, 0.6), lateral=4.0)
        elif k == 'twist':
            f = T('twist', fs, side=side, height=u(0.02, 0.05), slope_deg=u(8, 16), plateau=u(0.3, 0.5))
        else:
            f = T('bank', fs, angle_deg=u(5, 16) * (1 if side == 'left' else -1), length=u(0.4, 0.9),
                  transition=u(0.3, 0.5), lateral=0.8)
        feats.append(f)
        end = fs + f.extent_u() + (1.2 if k == 'diag_ramp' else 0.0)
        placed.append((k, fs, end))
        straight = u(0.5, 1.0)
        s_line = end + straight - s
        segs.append(('line', s_line))
        s += s_line
        if rng.random() < 0.4:                    # a bend between features
            r, deg = u(0.6, 1.2), u(30, 90) * (1 if rng.random() < 0.5 else -1)
            segs.append(('arc', r, deg))
            s += r * math.radians(abs(deg))
            segs.append(('line', 0.4))
            s += 0.4
            straight = u(0.2, 0.6)
    segs.append(('line', RUNOUT))
    course = Course(name, segs, feats, 'random training course')
    course.placed = placed
    return course
