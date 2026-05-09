"""DQN Agent wrapper around Stable-Baselines3."""
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, BaseCallback
from pathlib import Path

from env.hvac_env import HVACEnv
from utils.helpers import load_config, ensure_dir
from utils.logger import ExperimentLogger



class DQNAgent:
    def __init__(self, env, config: dict):
        self.config = config
        dc = config["dqn"]
        policy_kwargs = dict(net_arch=dc["net_arch"])
        self.model = DQN(
            policy="MlpPolicy",
            env=env,
            learning_rate=dc["learning_rate"],
            buffer_size=dc["buffer_size"],
            learning_starts=dc["learning_starts"],
            batch_size=dc["batch_size"],
            tau=dc["tau"],
            gamma=dc["gamma"],
            train_freq=dc["train_freq"],
            target_update_interval=dc["target_update_interval"],
            exploration_fraction=dc["exploration_fraction"],
            exploration_final_eps=dc["exploration_final_eps"],
            policy_kwargs=policy_kwargs,
            verbose=dc.get("verbose", 1),
            seed=config["training"]["seed"],
        )

    def train(self, total_timesteps: int, callbacks=None):
        self.model.learn(total_timesteps=total_timesteps, callback=callbacks)

    def save(self, path: str):
        ensure_dir(str(Path(path).parent))
        self.model.save(path)

    def load(self, path: str):
        self.model = DQN.load(path)

    def get_model(self):
        return self.model

    def predict(self, obs, deterministic=True):
        return self.model.predict(obs, deterministic=deterministic)