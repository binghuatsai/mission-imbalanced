"""Live view of a B4 training run: refreshes every few seconds until you press Ctrl+C.

  uv run python scripts/watch_rl.py                    # newest run in out/rl/
  uv run python scripts/watch_rl.py b4_plate_v1        # a given run
  uv run python scripts/watch_rl.py b4_plate_v1 --every 10 --total 3000000
  uv run python scripts/watch_rl.py b4_plate_v1 --once      # print once and exit

It only READS out/rl/<name>/progress.csv (written by train_rl.py), so it is safe to run
while training, and from another terminal or over SSH on the lab PC.

【中文】即時看 B4 訓練進度：每幾秒重新讀一次 progress.csv，在終端機畫出
  * 進度條、速度（步/秒）、預估剩下的時間
  * 最近的掉球率、跑完率、平均獎勵、平均 episode 長度
  * 這幾個數字隨訓練的變化（小折線圖）
按 Ctrl+C 結束（不會影響訓練）。
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

RL = Path(__file__).resolve().parents[1] / 'out' / 'rl'
BARS = '▁▂▃▄▅▆▇█'


def spark(vals, width=60):
    """Tiny line chart with block characters (last `width` points, resampled)."""
    vals = [v for v in vals if v == v]               # drop NaN
    if not vals:
        return ''
    if len(vals) > width:
        step = len(vals) / width
        vals = [vals[int(i * step)] for i in range(width - 1)] + [vals[-1]]
    lo, hi = min(vals), max(vals)
    span = hi - lo or 1.0
    return ''.join(BARS[int((v - lo) / span * (len(BARS) - 1))] for v in vals)


def fmt_time(s):
    s = int(max(s, 0))
    return f'{s // 3600}h{s % 3600 // 60:02d}m' if s >= 3600 else f'{s // 60}m{s % 60:02d}s'


def read(path):
    with open(path, newline='') as fh:
        rows = list(csv.DictReader(fh))

    def col(k):
        out = []
        for r in rows:
            try:
                out.append(float(r.get(k, '') or 'nan'))
            except ValueError:
                out.append(float('nan'))
        return out
    return rows, col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name', nargs='?', help='run name in out/rl/ (default: the newest)')
    ap.add_argument('--every', type=float, default=5.0, help='refresh period, s')
    ap.add_argument('--total', type=int, help='total steps of the run (default: from run.json, else 3e6)')
    ap.add_argument('--once', action='store_true', help='print once and exit (no screen clearing)')
    args = ap.parse_args()

    if args.name:
        run = RL / args.name
    else:
        runs = sorted((p for p in RL.glob('*/progress.csv')), key=lambda p: p.stat().st_mtime)
        if not runs:
            sys.exit(f'no runs in {RL}')
        run = runs[-1].parent
    csv_path = run / 'progress.csv'
    total = args.total
    if total is None and (run / 'run.json').exists():
        total = json.loads((run / 'run.json').read_text()).get('steps')
    total = total or 3_000_000

    try:
        while True:
            if not csv_path.exists():
                print(f'waiting for {csv_path} ...')
                time.sleep(args.every)
                continue
            rows, col = read(csv_path)
            if not rows:
                time.sleep(args.every)
                continue
            steps = col('time/total_timesteps')
            lost, fin = col('ep_lost'), col('ep_finished')
            rew, length = col('rollout/ep_rew_mean'), col('rollout/ep_len_mean')
            fps, elapsed = col('time/fps'), col('time/time_elapsed')
            n = steps[-1]
            frac = min(n / total, 1.0)
            bar = '█' * int(frac * 40) + '·' * (40 - int(frac * 40))
            eta = (total - n) / fps[-1] if fps[-1] > 0 else float('nan')
            age = time.time() - csv_path.stat().st_mtime
            alive = 'running' if age < 120 else f'NO UPDATE for {fmt_time(age)} (finished or stopped?)'
            if (run / 'model.zip').exists() and frac >= 1.0:
                alive = 'finished'

            if not args.once:
                os.system('cls' if os.name == 'nt' else 'clear')
            print(f'B4 training: {run.name}   [{alive}]   (Ctrl+C to quit, training keeps going)\n')
            print(f'  progress  [{bar}] {frac * 100:5.1f} %   {int(n):,} / {total:,} steps')
            print(f'  speed     {fps[-1]:.0f} steps/s     elapsed {fmt_time(elapsed[-1])}     '
                  f'remaining ~{fmt_time(eta)}\n')
            print('  recent episodes (last 200)            now     start   trend over training')
            print(f'  ball lost rate      (lower = better)  {lost[-1] * 100:5.1f}%  {lost[0] * 100:5.1f}%  {spark(lost)}')
            print(f'  finished rate       (higher = better) {fin[-1] * 100:5.1f}%  {fin[0] * 100:5.1f}%  {spark(fin)}')
            print(f'  mean return         (higher = better) {rew[-1]:6.0f}  {rew[0]:6.0f}  {spark(rew)}')
            print(f'  mean episode length (steps of 40 ms)  {length[-1]:6.0f}  {length[0]:6.0f}  {spark(length)}')
            std = col('train/std')
            if std[-1] == std[-1]:
                print(f'  policy noise std    (shrinks as it settles) {std[-1]:.2f}')
            print('\n  Reference on random plate courses before training (B3 alone): ball lost ~85-90 %.')
            print(f'  Updated {fmt_time(age)} ago; refreshing every {args.every:.0f} s.')
            if args.once:
                break
            time.sleep(args.every)
    except KeyboardInterrupt:
        print()


if __name__ == '__main__':
    main()
