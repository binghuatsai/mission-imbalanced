"""Ablation of the trained residual policy: override its outputs at run time, no retraining.

中文導讀：
  這支程式把訓練好的無預覽策略（b4_v3_np）拆開來看，回答「少掉球是靠傾斜還是靠減速？」
  做法是執行時才改策略的輸出 a = (a1, a2, a3)：
    full        兩者都用（原本的策略）
    speed_only  a1 = a2 = 0：只留學到的速度，手腕只剩 B3
    tilt_only   a3 = 1    ：只留學到的傾斜，速度固定要求全速 0.30 m/s
    b3_full     兩者都固定 = B3 + governor 全速
    b3_slow     a = 0     ：B3 + governor，0.6 倍速（0.18 m/s），只用在壓力測試
  注意：這是拆解同一個策略，沒有各自重新訓練，而且只有一個訓練 seed。

Usage (from sim/):
  uv run python scripts/ablate.py fixed  --workers 4     # 16 courses x 6 seeds per variant
  uv run python scripts/ablate.py stress --workers 4     # the same 120 randomized episodes per variant
Per-run results go to out/ablation/<suite>.csv
"""
import argparse
import collections
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
POLICY = str(ROOT / 'out/rl/b4_v3_np')
VARIANTS = {'fixed': ('full', 'speed_only', 'tilt_only', 'b3_full'),
            'stress': ('full', 'speed_only', 'tilt_only', 'b3_full', 'b3_slow')}


def override(variant, a):
    """中文：重點在這裡——依照 variant 把策略輸出的一部分換成固定值。"""
    a = np.array(a, float).copy()
    if variant in ('speed_only', 'b3_full'):
        a[:2] = 0.0          # no learned tilt
    if variant in ('tilt_only', 'b3_full'):
        a[2] = 1.0           # speed multiplier clips to 1 -> request the full 0.30 m/s
    if variant == 'b3_slow':
        a[:] = 0.0           # multiplier 0.6 -> 0.18 m/s
    return a


def fixed(job):
    import torch
    torch.set_num_threads(1)
    from jetauto_sim.episode import Episode, TrialConfig
    variant, course, seed = job
    ep = Episode(TrialConfig(course=course, mode='rl', speed=0.3, seed=seed, policy=POLICY))
    agent = ep.agent

    def act(e):
        obs = agent.iface.observe(e)
        # 中文：prev_a 要存「改過」的動作，策略下一步看到的才是真的送出去的東西
        agent.iface.prev_a = agent.iface.apply(e, override(variant, agent.act(obs)))
    ep.agent = act
    r = ep.run()
    return dict(variant=variant, course=course, seed=seed, ball_lost=bool(r['ball_lost']), finish_t=r['finish_t'])


def stress(job):
    import torch
    torch.set_num_threads(1)
    from jetauto_sim import rl_env
    variant, seed = job
    agent = rl_env.PolicyAgent(POLICY)
    # 中文：seed 決定路線、隨機參數和踢球，所以每個 variant 遇到的是同一組 episode
    env = rl_env.TrayBallEnv(seed=seed, version=3, use_preview=False, fast_start=True)
    obs, _ = env.reset()
    v = []
    while True:
        obs, _, term, trunc, info = env.step(override(variant, agent.act(obs[:env.actor_dim])))
        v.append(env.ep.v_gov)
        if term or trunc:
            return dict(variant=variant, seed=seed, ball_lost=bool(info['lost']), mean_speed=float(np.mean(v)))


def main():
    from jetauto_sim.courses import COURSES
    ap = argparse.ArgumentParser()
    ap.add_argument('suite', choices=VARIANTS)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    if args.suite == 'fixed':
        fn, jobs = fixed, [(v, c, k) for v in VARIANTS['fixed'] for c in COURSES for k in range(6)]
    else:
        fn, jobs = stress, [(v, 900000 + i) for v in VARIANTS['stress'] for i in range(120)]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = list(ex.map(fn, jobs, chunksize=4))
    out = ROOT / 'out/ablation'
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f'{args.suite}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    for v in VARIANTS[args.suite]:
        q = [r for r in rows if r['variant'] == v]
        extra = (dict(collections.Counter(r['course'] for r in q if r['ball_lost'])) if args.suite == 'fixed'
                 else f"mean speed {np.mean([r['mean_speed'] for r in q]):.3f} m/s")
        print(f"{args.suite:6s} {v:10s} dropped {sum(r['ball_lost'] for r in q)}/{len(q)}  {extra}")


if __name__ == '__main__':
    main()
