"""Compare B0 / B1 / B2a / B2b on every course in simulation.

  uv run python scripts/compare.py                         # every course, 0.2 and 0.3 m/s, 3 seeds
  uv run python scripts/compare.py --courses ramp15 bank_left --speeds 0.3 --seeds 1

Writes out/compare/summary.csv, out/compare/summary.png (bars) and
out/compare/<course>_<speed>.png (time series of seed 0).
Also sweeps the waiter_ff preview time on the flat and S-bend courses (out/compare/preview_sweep.csv).

【中文】在模擬裡比較 B0 / B1 / B2a / B2b。
  每個（路線 × 速度 × 方法）跑 --seeds 次（IMU 雜訊不同；rough 地形的起伏也不同），
  用多個 CPU 核心平行跑。
  輸出：summary.csv（每一次 trial 的指標）、summary.png（長條圖）、
        <路線>_<速度>.png（seed 0 的時間序列：托盤 pitch、托盤 roll、有效傾角、球離中心多遠）
        橫軸是沿路徑走了多遠（s），咖啡色區塊是前輪碰到地形元素的範圍。
  另外掃 B2b 的 preview（提前多久送規劃加速度），看多少最好。
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jetauto_sim.courses import COURSES  # noqa: E402
from jetauto_sim.episode import MODE_LABEL, MODES, Episode, TrialConfig  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'out' / 'compare'
COLORS = {'fixed': '#888888', 'gravity': '#1f77b4', 'waiter': '#ff7f0e', 'waiter_ff': '#2ca02c',
          'ball': '#d62728', 'ball_slow': '#9467bd', 'rl': '#8c564b'}
FRONT_AXLE = 0.097      # m ahead of the chassis centre


def run_one(cfg: TrialConfig):
    ep = Episode(cfg)
    res = ep.run()
    res['seed'] = cfg.seed
    res['preview'] = cfg.preview
    return res, (ep.log() if cfg.seed == 0 else None)


def plot_course(course, speed, logs, path):
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    for mode, L in logs.items():
        c, lab = COLORS[mode], MODE_LABEL[mode]
        m = L['t'] >= -0.5
        ax[0].plot(L['s'][m], L['tray_pitch'][m], color=c, label=lab, lw=1)
        ax[1].plot(L['s'][m], L['tray_roll'][m], color=c, lw=1)
        ax[2].plot(L['s'][m], np.hypot(L['eff_pitch'], L['eff_roll'])[m], color=c, lw=1)
        bd = np.where(L['ball_on'] > 0.5, np.hypot(L['ball_x'], L['ball_y']) * 100, np.nan)
        ax[3].plot(L['s'][m], bd[m], color=c, lw=1)
    ref = logs.get('fixed', next(iter(logs.values())))
    ax[0].plot(ref['s'], ref['base_pitch'], 'k--', lw=0.8, label='chassis')
    ax[1].plot(ref['s'], ref['base_roll'], 'k--', lw=0.8)
    ax[0].set_ylabel('tray pitch [deg]\n(+ = front down)')
    ax[1].set_ylabel('tray roll [deg]\n(+ = left up)')
    ax[2].set_ylabel('effective tilt [deg]\n(push on the ball)')
    ax[3].set_ylabel('ball distance from\ntray centre [cm] (gap = lost)')
    ax[3].set_xlabel('distance along the path s [m]')
    for f in COURSES[course].features:
        for a in ax:
            a.axvspan(f.s - FRONT_AXLE, f.s + f.extent_u() - FRONT_AXLE, color='tan', alpha=0.3)
    ax[0].legend(ncol=5, fontsize=8)
    ax[0].set_title(f'course {course}: {COURSES[course].description}  (v = {speed} m/s, seed 0)', fontsize=10)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_summary(rows, path, MODES):
    courses = [c for c in COURSES if any(r['course'] == c for r in rows)]
    speeds = sorted({r['speed'] for r in rows})
    fig, ax = plt.subplots(2 * len(speeds), 1, figsize=(max(10, 1.1 * len(courses)), 3.4 * 2 * len(speeds)),
                           squeeze=False)
    w = 0.8 / len(MODES)
    for si, sp in enumerate(speeds):
        a_eff, a_lost = ax[2 * si, 0], ax[2 * si + 1, 0]
        for k, mode in enumerate(MODES):
            eff, lost = [], []
            for c in courses:
                sel = [r for r in rows if r['course'] == c and r['mode'] == mode and r['speed'] == sp]
                eff.append(np.mean([r['eff_rms'] for r in sel]))
                lost.append(np.mean([r['ball_lost'] for r in sel]) * 100)
            xs = np.arange(len(courses)) + (k - (len(MODES) - 1) / 2) * w
            a_eff.bar(xs, eff, w, color=COLORS[mode], label=MODE_LABEL[mode])
            a_lost.bar(xs, lost, w, color=COLORS[mode], label=MODE_LABEL[mode])
        for a, ttl in ((a_eff, 'effective tilt RMS [deg] (lower = better)'),
                       (a_lost, 'ball lost [% of trials]')):
            a.set_xticks(range(len(courses)), courses, rotation=30, ha='right')
            a.set_title(f'{ttl}, v = {sp} m/s')
            a.grid(axis='y', alpha=0.3)
    ax[0, 0].legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--courses', nargs='+', default=list(COURSES), choices=list(COURSES))
    ap.add_argument('--speeds', nargs='+', type=float, default=[0.2, 0.3])
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--preview', type=float, default=0.1, help='waiter_ff preview (s), like drive_profile.py')
    ap.add_argument('--no-sweep', action='store_true', help='skip the preview sweep')
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--modes', nargs='+', default=list(MODES), choices=list(MODE_LABEL))
    ap.add_argument('--tray', default='plate', choices=['plate', 'dish'])
    ap.add_argument('--policy', help="B4 policy folder (out/rl/<name>) for mode 'rl'")
    ap.add_argument('--mount', default='top', choices=['top', 'edge'], help='edge = old setup (b4_v1)')
    ap.add_argument('--tag', default='', help='suffix of the output folder (keeps older results)')
    args = ap.parse_args()
    modes = args.modes
    out = OUT.parent / (f'compare_{args.tray}' + ('_edge' if args.mount == 'edge' else '') +
                        (f'_{Path(args.policy).name}' if args.policy else '') +
                        (f'_{args.tag}' if args.tag else ''))
    out.mkdir(parents=True, exist_ok=True)

    cfgs = [TrialConfig(course=c, mode=m, speed=s, seed=k, preview=args.preview, tray=args.tray,
                        policy=args.policy if m == 'rl' else None, mount=args.mount)
            for c in args.courses for s in args.speeds for m in modes for k in range(args.seeds)]
    sweep = [] if args.no_sweep else [
        TrialConfig(course=c, mode='waiter_ff', speed=0.3, seed=k, preview=pv, tray=args.tray)
        for c in ('flat', 'scurve') for pv in (0.0, 0.04, 0.08, 0.12) for k in range(args.seeds)]
    print(f'{len(cfgs)} trials + {len(sweep)} preview-sweep trials ...')
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(run_one, cfgs + sweep))
    main_res, sweep_res = results[:len(cfgs)], results[len(cfgs):]

    rows = [r for r, _ in main_res]
    keys = ['course', 'speed', 'mode', 'seed', 'preview', 'tilt_rms', 'tilt_max', 'eff_rms', 'eff_max',
            'ball_lost', 'ball_lost_t', 'ball_lost_s', 'ball_max_cm', 'path_err_max', 'finish_t']
    with open(out / 'summary.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, keys, extrasaction='ignore')
        wr.writeheader()
        wr.writerows(rows)

    print(f"\n{'course':11s} {'v':>4s} {'mode':14s} {'tilt RMS':>8s} {'eff RMS':>8s} {'eff max':>8s} {'lost':>6s} {'time s':>7s}")
    for c in args.courses:
        for s in args.speeds:
            for m in modes:
                sel = [r for r in rows if r['course'] == c and r['speed'] == s and r['mode'] == m]
                print(f"{c:11s} {s:4.2f} {MODE_LABEL[m]:14s} {np.mean([r['tilt_rms'] for r in sel]):8.2f} "
                      f"{np.mean([r['eff_rms'] for r in sel]):8.2f} {np.mean([r['eff_max'] for r in sel]):8.2f} "
                      f"{sum(r['ball_lost'] for r in sel):3d}/{len(sel)} {np.nanmean([r['finish_t'] for r in sel]):7.1f}")
    for c in args.courses:
        for s in args.speeds:
            logs = {r['mode']: L for r, L in main_res if L is not None and r['course'] == c and r['speed'] == s}
            plot_course(c, s, logs, out / f'{c}_{s}.png')
    plot_summary(rows, out / 'summary.png', modes)

    if sweep_res:
        sw = [r for r, _ in sweep_res]
        with open(out / 'preview_sweep.csv', 'w', newline='') as fh:
            wr = csv.DictWriter(fh, keys, extrasaction='ignore')
            wr.writeheader()
            wr.writerows(sw)
        print('\nwaiter_ff preview sweep (0.3 m/s):')
        for c in ('flat', 'scurve'):
            for pv in sorted({r['preview'] for r in sw}):
                sel = [r for r in sw if r['preview'] == pv and r['course'] == c]
                print(f"  {c:7s} preview {pv:4.2f} s: eff RMS {np.mean([r['eff_rms'] for r in sel]):.2f}, "
                      f"eff max {np.mean([r['eff_max'] for r in sel]):.2f} deg")
    print('\nwrote', out)


if __name__ == '__main__':
    main()
