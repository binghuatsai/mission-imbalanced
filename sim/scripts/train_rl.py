"""Train B4 (residual RL: tray tilt + speed on top of B3) with PPO.

  uv run python scripts/train_rl.py --steps 1000000 --name try1          # Mac: ~10 min per 1M steps
  uv run python scripts/train_rl.py --steps 5000000 --name long --envs 32 # lab PC / server (CPU cores matter, not GPU)

Writes out/rl/<name>/: model.zip + vecnormalize.pkl (the final policy), checkpoints/, progress.csv.
Evaluate on the fixed courses (never used for training):
  uv run python scripts/compare.py --modes ball ball_slow rl --policy out/rl/<name> --speeds 0.3
Watch the progress live from another terminal:
  uv run python scripts/watch_rl.py <name>

【中文】用 PPO 訓練 B4。每個 episode 是一條隨機路線（jetauto_sim/rl_env.py），托盤預設是平板（實體車現在用的；--tray mixed 則盤子、平板各一半），
物理參數也隨機。用多個行程平行跑模擬（SubprocVecEnv）；網路很小，所以 GPU 幫助不大，CPU 核心數才是重點。
progress.csv 裡的 ep_lost / ep_finished 是最近 episode 的掉球率、跑完率，訓練時看這兩個就好。
"""
import argparse
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np

# 中文：每個模擬子行程只用一個執行緒（不然 10 個行程的 numpy/torch 會互搶 CPU）
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback  # noqa: E402
from stable_baselines3.common.logger import configure  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize  # noqa: E402

from jetauto_sim.rl_env import ENV_VERSION, TrayBallEnv  # noqa: E402
from jetauto_sim.rl_policy import AsymmetricPolicy  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'out' / 'rl'


def make_env(rank, seed, tray, version, use_preview=True):
    def _f():
        return TrayBallEnv(tray=tray, seed=seed * 1000 + rank, version=version, use_preview=use_preview)
    return _f


def linear(v0, v1=0.0):
    """Learning rate that goes linearly from v0 (start) to v1 (end). 中文：學習率線性遞減。"""
    return lambda progress_remaining: v1 + (v0 - v1) * progress_remaining


class OutcomeLog(BaseCallback):
    """Log the share of recent episodes that lost the ball / finished (per tray type)."""

    def __init__(self):
        super().__init__()
        self.lost, self.fin = deque(maxlen=200), deque(maxlen=200)

    def _on_step(self):
        for info, done in zip(self.locals['infos'], self.locals['dones']):
            if done:
                self.lost.append(float(info.get('lost', False)))
                self.fin.append(float(info.get('finished', False)))
        if self.lost:
            self.logger.record('ep_lost', float(np.mean(self.lost)))
            self.logger.record('ep_finished', float(np.mean(self.fin)))
        return True


class SaveNormalize(BaseCallback):
    def __init__(self, every, path):
        super().__init__()
        self.every, self.path = every, path

    def _on_step(self):
        if self.n_calls % self.every == 0:
            self.model.get_vec_normalize_env().save(str(self.path / 'vecnormalize.pkl'))
            self.model.save(self.path / 'model.zip')
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=1_000_000)
    ap.add_argument('--name', default='b4')
    ap.add_argument('--envs', type=int, default=10)
    ap.add_argument('--tray', default='plate', choices=['mixed', 'dish', 'plate'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--resume', help='continue from out/rl/<name> (model.zip + vecnormalize.pkl)')
    ap.add_argument('--env-version', type=int, default=ENV_VERSION,
                    help='1 = old env (b4_plate_v1), 2 = b4_v2, 3 = asymmetric critic + new reward/DR')
    ap.add_argument('--no-preview', action='store_true',
                    help='v3: the actor gets no terrain preview (safety net if odometry is poor)')
    ap.add_argument('--gamma', type=float, default=None, help='default 0.99 (v1/v2), 0.995 (v3)')
    args = ap.parse_args()
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    # 中文：記下這次的設定（watch_rl.py 用它算進度百分比）
    import json
    if args.resume:                    # a resumed run keeps the env version of the policy it continues
        src_run = OUT / args.resume / 'run.json'
        if src_run.exists():
            args.env_version = int(json.loads(src_run.read_text()).get('env_version', 1))
    # 中文：記下這次的設定（watch_rl.py 用它算進度百分比；env_version 讓 PolicyAgent 知道要用哪一版的觀測）
    (out / 'run.json').write_text(json.dumps(vars(args), indent=1))
    v = args.env_version
    use_preview = not args.no_preview

    venv = SubprocVecEnv([make_env(i, args.seed, args.tray, v, use_preview) for i in range(args.envs)],
                         start_method='spawn')
    venv = VecMonitor(venv)
    if args.resume:
        src = OUT / args.resume
        venv = VecNormalize.load(str(src / 'vecnormalize.pkl'), venv)
        model = PPO.load(src / 'model.zip', env=venv, device='cpu')
    elif v == 1:
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        model = PPO('MlpPolicy', venv, device='cpu', seed=args.seed,
                    n_steps=512, batch_size=1024, n_epochs=10, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                    policy_kwargs=dict(net_arch=[256, 256], log_std_init=-0.7))
    elif v == 2:
        # 中文：v2 的 PPO 設定（b4_plate_v1 的 approx_kl 0.10–0.15、clip_fraction 0.47 → 更新太猛）：
        #   學習率 1e-4 線性遞減到 0、每批資料只更新 5 次、KL 超過 0.02 就提早停止這一批的更新、
        #   一點 entropy 防止探索太早停掉；獎勵已經在環境裡縮放好，所以不再正規化獎勵（只正規化觀測）。
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.99)
        model = PPO('MlpPolicy', venv, device='cpu', seed=args.seed,
                    n_steps=1024, batch_size=1024, n_epochs=5, learning_rate=linear(1e-4),
                    target_kl=0.02, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.001,
                    policy_kwargs=dict(net_arch=[256, 256], log_std_init=-0.7))
    else:
        # 中文：v3 = v2 的 PPO 設定 + asymmetric critic（actor 只看實車有的觀測，critic 另外看模擬的真實值，
        # 見 jetauto_sim/rl_policy.py）+ γ 0.995（減速要提早好幾秒決定，看遠一點）。
        gamma = args.gamma or 0.995
        actor_dim = venv.get_attr('actor_dim', [0])[0]
        venv = VecNormalize(venv, norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=gamma)
        model = PPO(AsymmetricPolicy, venv, device='cpu', seed=args.seed,
                    n_steps=1024, batch_size=1024, n_epochs=5, learning_rate=linear(1e-4),
                    target_kl=0.02, gamma=gamma, gae_lambda=0.95, clip_range=0.2, ent_coef=0.001,
                    policy_kwargs=dict(net_arch=[256, 256], log_std_init=-0.7, actor_dim=actor_dim))
    model.set_logger(configure(str(out), ['stdout', 'csv']))
    every = max(100_000 // args.envs, 1)
    cbs = [OutcomeLog(), SaveNormalize(every, out),
           CheckpointCallback(every * 5, str(out / 'checkpoints'), save_vecnormalize=True)]
    model.learn(args.steps, callback=cbs, reset_num_timesteps=not args.resume)
    model.save(out / 'model.zip')
    venv.save(str(out / 'vecnormalize.pkl'))
    print('saved', out)


if __name__ == '__main__':
    main()
