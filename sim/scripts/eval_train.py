"""Loss rate of policies on the TRAINING distribution (random courses + all DR + kicks), same episodes for all.

  uv run python scripts/eval_train.py --policies b3 b3_fast out/rl/b4_v3 out/rl/b4_v3_np --n 60

b3 = zero action (B3 at 0.6 x 0.3 m/s); b3_fast = B3 at full speed; b3_slow = B3 at 0.2 x.

【中文】在「訓練用的環境」（隨機路線 + 全部 DR + 踢球）上比較策略，每個策略跑完全一樣的 episode。
訓練時的 ep_lost 含探索雜訊、又會因為自動課程越抽越難，所以不能直接看它判斷好壞；這裡用確定性的動作、
固定的抽樣，並和「殘差 = 0 的 B3」比：B4 至少要比它好，訓練才有意義。
"""
import argparse
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from jetauto_sim import rl_env as R

FIXED = {'b3': (0, 0, 0), 'b3_fast': (0, 0, 1), 'b3_slow': (0, 0, -1)}
_cache = {}


def run(job):
    name, seed, fast = job
    import torch
    torch.set_num_threads(1)
    if name not in _cache:
        _cache[name] = None if name in FIXED else R.PolicyAgent(name)
    ag = _cache[name]
    version, prev = (3, True) if ag is None else (ag.iface.version, ag.iface.use_preview)
    env = R.TrayBallEnv(seed=seed, version=3, use_preview=prev, fast_start=fast)
    o, info = env.reset()
    dr = env.dr.copy()
    ret, k, unseen, bxy, vs, acts = 0.0, 0, 0, [], [], []
    while True:
        a = np.array(FIXED[name], float) if ag is None else ag.act(o[:env.actor_dim])
        o, r, te, tr, i = env.step(a)
        ret += r; k += 1; acts.append(np.clip(a, -1, 1)); vs.append(env.ep.v_gov)
        b = env.ep.sim.ball_in_tray(); bxy.append(b[:2])
        unseen += not env.ep.cam_visible(b)
        if te or tr:
            break
    s = env.ep.s_proj
    culprit = ''
    if i['lost']:
        for kd, s0, s1 in env.ep.course.placed:
            if s0 - 0.3 <= s <= s1 + 0.5:
                culprit = kd
    B = np.array(bxy)
    return dict(name=name, seed=seed, lost=i['lost'], fin=i['finished'], trunc=tr, ret=ret, k=k, s=s,
                unseen=unseen / k, bx=float(np.nanmedian(B[:, 0])), by=float(np.nanmedian(np.abs(B[:, 1]))),
                v=float(np.mean(vs)), t=k * .04, act=np.mean(np.abs(acts), 0), culprit=culprit, dr=dr,
                kinds=[p[0] for p in env.ep.course.placed])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--policies', nargs='+', required=True)
    ap.add_argument('--n', type=int, default=60)
    ap.add_argument('--seed0', type=int, default=900000)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--slow-start', action='store_true', help='use the full (slow) start-up sequence')
    ap.add_argument('--out', help='save the episodes (.npy)')
    a = ap.parse_args()
    jobs = [(p, a.seed0 + i, not a.slow_start) for p in a.policies for i in range(a.n)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run, jobs, chunksize=2))
    if a.out:
        np.save(a.out, res, allow_pickle=True)
    for p in a.policies:
        q = [r for r in res if r['name'] == p]
        f = lambda key: np.mean([r[key] for r in q])
        print(f'{p:24s} lost {f("lost"):.2f} fin {f("fin"):.2f} timeout/stuck {f("trunc"):.2f} return {f("ret"):7.1f} '
              f'steps {f("k"):5.0f} v {f("v"):.3f} unseen {f("unseen"):.2f} ball x {100*f("bx"):+.1f} |y| {100*f("by"):.1f} cm '
              f'|act| {np.round(np.mean([r["act"] for r in q], 0), 2)}')
        print('    lost on:', dict(Counter(r['culprit'] or 'between' for r in q if r['lost']).most_common()))


if __name__ == '__main__':
    main()
