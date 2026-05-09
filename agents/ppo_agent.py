"""PPO Agent wrapper around Stable-Baselines3."""
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
from pathlib import Path

from env.hvac_env import HVACEnv
from utils.helpers import ensure_dir
from utils.logger import ExperimentLogger


class EarlyStoppingCallback(BaseCallback):
    def __init__(self, patience: int = 5, min_delta: float = 0.5, verbose=0):
        super().__init__(verbose)
        self.patience = patience
        self.min_delta = min_delta
        self.best_reward = -float("inf")
        self.wait = 0

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> bool:
        # Correct: access via self.model, not self.locals
        rollout_buffer = self.model.rollout_buffer
        if rollout_buffer is not None and hasattr(rollout_buffer, "rewards"):
            mean_r = float(rollout_buffer.rewards.mean())
            if mean_r > self.best_reward + self.min_delta:
                self.best_reward = mean_r
                self.wait = 0
            else:
                self.wait += 1
            if self.wait >= self.patience:
                print(f"[EarlyStopping] No improvement for {self.patience} rollouts. Stopping.")
                return False
        return True

class PPOAgent:
    def __init__(self, env, config: dict):
        self.config = config
        pc = config["ppo"]
        policy_kwargs = dict(
            net_arch=dict(pi=pc["net_arch_pi"], vf=pc["net_arch_vf"])
        )
        self.model = PPO(
            policy="MlpPolicy",
            env=env,
            learning_rate=pc["learning_rate"],
            n_steps=pc["n_steps"],
            batch_size=pc["batch_size"],
            n_epochs=pc["n_epochs"],
            gamma=pc["gamma"],
            gae_lambda=pc["gae_lambda"],
            clip_range=pc["clip_range"],
            ent_coef=pc["ent_coef"],
            vf_coef=pc["vf_coef"],
            max_grad_norm=pc["max_grad_norm"],
            policy_kwargs=policy_kwargs,
            verbose=pc.get("verbose", 1),
            seed=config["training"]["seed"],
        )

    def train(self, total_timesteps: int, callbacks=None):
        self.model.learn(total_timesteps=total_timesteps, callback=callbacks)

    def save(self, path: str):
        ensure_dir(str(Path(path).parent))
        self.model.save(path)

    def load(self, path: str):
        self.model = PPO.load(path)

    def get_model(self):
        return self.model

    def predict(self, obs, deterministic=True):
        return self.model.predict(obs, deterministic=deterministic)