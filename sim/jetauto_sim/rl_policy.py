"""Asymmetric actor-critic for Stable-Baselines3 PPO (B4 v3).

The observation is [actor part (actor_dim values the robot has), privileged part (simulation truth)].
The actor only sees the actor part; the critic sees everything. Only the actor runs on the robot,
so the privileged part is never needed there (Pinto et al. 2017, "Asymmetric Actor Critic").

【中文導讀】
觀測向量 = [actor 的部分（實體車拿得到的）, 特權部分（模擬的真實值）]。
  * actor（策略）只看前 actor_dim 個值：後面的值乘 0，所以第一層對它們的權重拿不到梯度、不會被用到。
  * critic（價值函數）看全部：知道真實的球位置、DR 參數，估「這個狀態有多好」會準很多，
    PPO 的更新就比較穩。
實體車只跑 actor，所以匯出時只取前 actor_dim 欄（scripts/export_policy.py）。
"""
import torch as th
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class ActorSlice(BaseFeaturesExtractor):
    """Keeps the first actor_dim entries, zeroes the rest (the size stays the same)."""

    def __init__(self, observation_space, actor_dim):
        n = int(observation_space.shape[0])
        super().__init__(observation_space, features_dim=n)
        mask = th.zeros(n)
        mask[:actor_dim] = 1.0
        self.register_buffer('mask', mask)

    def forward(self, obs):
        return obs * self.mask


class AsymmetricPolicy(ActorCriticPolicy):
    """PPO policy whose actor sees only obs[:actor_dim]; the critic sees the whole observation."""

    def __init__(self, *args, actor_dim, **kwargs):
        kwargs['share_features_extractor'] = False
        super().__init__(*args, **kwargs)
        self.actor_dim = int(actor_dim)
        # the default extractors are Flatten (no parameters), so swapping one keeps the optimizer valid
        self.pi_features_extractor = ActorSlice(self.observation_space, self.actor_dim)
        self.features_extractor = self.pi_features_extractor

    def _get_constructor_parameters(self):
        d = super()._get_constructor_parameters()
        d['actor_dim'] = self.actor_dim
        return d
