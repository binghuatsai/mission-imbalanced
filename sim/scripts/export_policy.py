"""Export a trained B4 actor to out/rl/<name>/policy_np.npz, for the robot (NumPy only, no torch).

  uv run python scripts/export_policy.py out/rl/b4_v3
  then copy policy_np.npz next to code/b4_node.py (deploy.sh copies code/ to the robot)

The file holds the observation normalisation (VecNormalize mean / var / clip) and the actor MLP
(weights of the actor part only). code/b4_runtime.NumpyPolicy runs it. The script checks that
NumpyPolicy gives the same actions as SB3 on random observations.

【中文】把訓練好的策略（只取 actor）匯出成 NumPy 檔。實體車用 b4_runtime.NumpyPolicy 跑，不用裝 torch。
匯出後會用隨機觀測比對 SB3 和 NumPy 的輸出，差太多就報錯。
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stable_baselines3 import PPO  # noqa: E402

from jetauto_sim import rl_policy  # noqa: E402,F401  (v3 models reference AsymmetricPolicy)
from jetauto_sim.rl_env import PRIV_DIM, NumpyPolicy, actor_obs_dim, read_run  # noqa: E402


def export(d: Path):
    version, use_preview = read_run(d)
    model = PPO.load(d / 'model.zip', device='cpu')
    with open(d / 'vecnormalize.pkl', 'rb') as fh:
        vn = pickle.load(fh)
    pol = model.policy
    adim = actor_obs_dim(version, use_preview)
    priv = PRIV_DIM if version >= 3 else 0
    assert pol.observation_space.shape[0] == adim + priv, 'observation size does not match run.json'
    mods = list(pol.mlp_extractor.policy_net)
    lin = [m for m in mods if isinstance(m, th.nn.Linear)] + [pol.action_net]
    acts = {type(m).__name__ for m in mods if not isinstance(m, th.nn.Linear)}
    assert acts == {'Tanh'}, f'NumpyPolicy assumes tanh activations, got {acts}'
    out = dict(version=version, use_preview=use_preview, actor_dim=adim, n_layers=len(lin),
               obs_mean=vn.obs_rms.mean[:adim].astype(np.float64), obs_var=vn.obs_rms.var[:adim].astype(np.float64),
               clip_obs=float(vn.clip_obs), epsilon=float(vn.epsilon))
    for i, m in enumerate(lin):
        W = m.weight.detach().numpy().astype(np.float64)
        out[f'W{i}'] = W[:, :adim] if i == 0 else W        # the actor ignores the privileged inputs
        out[f'b{i}'] = m.bias.detach().numpy().astype(np.float64)
    path = d / 'policy_np.npz'
    np.savez(path, **out)

    # check against SB3 on random observations (privileged part random too: the actor must ignore it)
    npol = NumpyPolicy(path)
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        o = rng.normal(vn.obs_rms.mean, np.sqrt(vn.obs_rms.var) + 1e-3).astype(np.float32)
        on = np.clip((o - vn.obs_rms.mean) / np.sqrt(vn.obs_rms.var + vn.epsilon), -vn.clip_obs, vn.clip_obs)
        a_sb3, _ = model.predict(on.astype(np.float32), deterministic=True)
        worst = max(worst, float(np.max(np.abs(npol(o[:adim]) - a_sb3))))
    print(f'{path}: v{version}, preview={use_preview}, actor obs {adim}, '
          f'max |NumPy - SB3| = {worst:.2e}')
    assert worst < 1e-4, 'NumPy policy does not match SB3'
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+', help='out/rl/<name> folders')
    for d in ap.parse_args().dirs:
        export(Path(d))
