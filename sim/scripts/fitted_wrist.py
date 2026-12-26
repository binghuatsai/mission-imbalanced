"""Retention of the no-preview policy with the wrist response measured on the robot (report Table VI).

中文導讀：
  用假的 ROS（check_b4_node.py）把實車的 b4_node.py 接到模擬，但把伺服換成 2026-12-11 在車上量到的反應
  （純延遲 + 死區 + 一階落後），看指令時間、預測時域、車速上限各自的影響。
  目標在板子中央、殘差 100%、相機 16 fps，每組 seed 0-3。

Usage (from sim/):  uv run python scripts/fitted_wrist.py        # writes out/fitted_wrist.csv
"""
import argparse
import contextlib
import csv
import io
import math
import sys
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

# 中文：實車擬合結果 {伺服: (純延遲 s, 死區 deg, 時間常數 s)}
FIT = {30: {4: (.02, .6, .20), 5: (.02, .5, .20)},
       10: {4: (.02, .3, .10), 5: (.02, .15, .07)}}
# (route, speed cap, servo move duration ms, predictor horizon ms)
CASES = [('flat', .4, 30, 80), ('flat', .4, 10, 80), ('flat', .4, 10, 120),
         ('ramp15', .4, 10, 80), ('ramp15', .4, 10, 120), ('ramp15', 1., 10, 80), ('ramp15', 1., 10, 120)]


def job(a):
    (course, cap, dur, horizon), seed = a
    import check_b4_node as C
    import jetauto_sim.episode as E
    import jetauto_sim.robot as R

    class FittedServo(R._Servo):
        def update(self, t, dt):
            while self.queue and self.queue[0][0] <= t:
                _, self.target, _ = self.queue.popleft()
            e = self.target - self.ref
            if abs(e) > self.play:      # 中文：誤差超過死區才會動，而且只追超過的部分
                self.ref += (e - math.copysign(self.play, e)) * min(1, dt / self.tau)
            return self.ref

    init0 = E.Episode.__init__

    def init(self, *x, **k):
        init0(self, *x, **k)
        self.cfg.cam_fps = 16
        for i in (4, 5):
            v = self.sim.servos[i]
            delay, play, tau = FIT[dur][i]
            v.__class__ = FittedServo
            v.latency, v.play = delay, math.radians(play)
            v.tau = max(.015, tau - .025)   # 中文：MuJoCo 自己的 PD 約 25 ms，先扣掉
    E.Episode.__init__ = init
    C.PARAMS.update(residual_scale=1.0, ball_act_delay=horizon / 1000, speed_cap=cap, servo_duration=dur / 1000,
                    ball_wn=2.5, ball_timeout=.8, ball_target_x=0., ball_target_y=0., ball_timeout_b4=.8)
    # 中文：看門狗的預設值後來改成關閉（demo 用），這個實驗當時是開的
    C.PARAMS['watchdog'] = True
    sys.argv = ['x', '--policy', 'out/rl/b4_v3_np', '--course', course, '--seed', str(seed)]
    o = io.StringIO()
    with contextlib.redirect_stdout(o):
        C.main()
    return dict(course=course, speed_cap=cap, servo_duration_ms=dur, predictor_ms=horizon, seed=seed,
                retained='kept' in o.getvalue())


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    with Pool(args.workers, maxtasksperchild=1) as p:
        rows = p.map(job, [(c, s) for c in CASES for s in range(4)], chunksize=1)
    with open(ROOT / 'out/fitted_wrist.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for c in CASES:
        q = [r for r in rows if (r['course'], r['speed_cap'], r['servo_duration_ms'], r['predictor_ms']) == c]
        print(c, f"retained {sum(r['retained'] for r in q)}/{len(q)}")
