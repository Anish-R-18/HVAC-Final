"""PPO training script."""
import argparse
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

from env.hvac_env import HVACEnv
from agents.ppo_agent import PPOAgent, EarlyStoppingCallback
from utils.logger import MetricsCallback, ExperimentLogger  # <-- FIXED
from utils.helpers import load_config, ensure_dir, validate_env
from evaluate import evaluate_agent
from stable_baselines3.common.callbacks import BaseCallback

class ProgressCallback(BaseCallback):
    def __init__(self, log_interval=10000, verbose=1):
        super().__init__(verbose)
        self.log_interval = log_interval

    def _on_step(self) -> bool:
        if self.num_timesteps % self.log_interval == 0:
            print(f"\n{'='*60}")
            print(f"Step: {self.num_timesteps:,} / {self.model.num_timesteps:,}")
            print(f"Episodes: {self.num_timesteps // 96}")
            print(f"Time elapsed: {int(self.model.num_timesteps / 198)} seconds")
            print(f"{'='*60}\n")
        return True

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--experiment", default="ppo_run")
    p.add_argument("--no-vecnorm", action="store_true")
    return p.parse_args()


# train_ppo.py — replace the vec_env and EvalCallback setup

def make_env(config):
    def _init():
        return Monitor(HVACEnv(config))
    return _init

def main():
    args = parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["training"]["seed"] = args.seed
    total_steps = args.timesteps or config["training"]["total_timesteps"]

    ensure_dir("models/ppo_best")
    ensure_dir("models/ppo_final")
    ensure_dir("checkpoints/ppo")

    logger = ExperimentLogger(args.experiment)
    logger.log_hyperparams(config["ppo"])

    # Training env: BOTH wrapped with VecNormalize
    vec_env = DummyVecEnv([make_env(config)])
    if not args.no_vecnorm:
        vec_env = VecNormalize(vec_env, norm_obs=False, norm_reward=True,
                               clip_obs=10.0, gamma=config["ppo"]["gamma"])

    # Eval env: ALSO wrapped with VecNormalize (same wrapper structure)
    eval_vec_env = DummyVecEnv([make_env(config)])
    if not args.no_vecnorm:
        eval_vec_env = VecNormalize(eval_vec_env, norm_obs=False, norm_reward=True,
                                    clip_obs=10.0, gamma=config["ppo"]["gamma"])

    eval_env_raw = HVACEnv(config)
    validate_env(eval_env_raw)

    agent = PPOAgent(vec_env, config)

    callbacks = [
        ProgressCallback(log_interval=10000),
        EvalCallback(
            eval_vec_env,  # <-- Now wrapped the same way
            best_model_save_path="models/ppo_best",
            log_path="logs/ppo_eval",
            eval_freq=10000,
            n_eval_episodes=3,
            deterministic=True,
            verbose=0,
        ),
        CheckpointCallback(
            save_freq=25000,
            save_path="checkpoints/ppo",
            name_prefix="ppo_ckpt",
            verbose=0,
        ),
        EarlyStoppingCallback(patience=8),
        MetricsCallback(logger),
    ]

    print(f"Training PPO for {total_steps} steps...")
    agent.train(total_steps, callbacks=callbacks)
    agent.save("models/ppo_final/ppo_model")

    if not args.no_vecnorm and isinstance(vec_env, VecNormalize):
        vec_env.save("models/ppo_final/ppo_vecnormalize.pkl")
    print("PPO training complete.")

    print("\nEvaluating PPO...")
    result = evaluate_agent(agent.get_model(), eval_env_raw, n_episodes=5, agent_name="PPO")
    print(f"  Mean Reward : {result['mean_reward']:.3f} ± {result['std_reward']:.3f}")
    print(f"  Total Cost  : ₹{result['total_cost']:.4f}")
    print(f"  Comfort Viol: {result['comfort_violations']:.1f}")
    print(f"  DR Viol     : {result['dr_violations']:.1f}")

if __name__ == "__main__":
    main()