"""DQN training script."""
import argparse
from pathlib import Path
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

from env.hvac_env import HVACEnv
from agents.dqn_agent import DQNAgent
from utils.logger import MetricsCallback
from utils.helpers import load_config, ensure_dir, validate_env
from utils.logger import ExperimentLogger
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
    p.add_argument("--experiment", default="dqn_run")
    return p.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["training"]["seed"] = args.seed
    total_steps = args.timesteps or config["training"]["total_timesteps"]

    ensure_dir("models/dqn_best")
    ensure_dir("models/dqn_final")
    ensure_dir("checkpoints/dqn")
    ensure_dir("results")

    logger = ExperimentLogger(args.experiment)
    logger.log_hyperparams(config["dqn"])

    train_env = Monitor(HVACEnv(config))
    eval_env = HVACEnv(config)

    validate_env(eval_env)

    agent = DQNAgent(train_env, config)

    callbacks = [
        ProgressCallback(log_interval=10000),
        EvalCallback(
            Monitor(HVACEnv(config)),
            best_model_save_path="models/dqn_best",
            log_path="logs/dqn_eval",
            eval_freq=10000,
            n_eval_episodes=3,
            deterministic=True,
            verbose=0,
        ),
        CheckpointCallback(
            save_freq=25000,
            save_path="checkpoints/dqn",
            name_prefix="dqn_ckpt",
            verbose=0,
        ),
        MetricsCallback(logger),
    ]

    print(f"Training DQN for {total_steps} steps...")
    agent.train(total_steps, callbacks=callbacks)
    agent.save("models/dqn_final/dqn_model")
    print("DQN training complete. Model saved.")

    print("\nEvaluating DQN...")
    result = evaluate_agent(agent.get_model(), eval_env, n_episodes=5, agent_name="DQN")
    print(f"  Mean Reward : {result['mean_reward']:.3f} ± {result['std_reward']:.3f}")
    print(f"  Total Cost  : ₹{result['total_cost']:.4f}")
    print(f"  Comfort Viol: {result['comfort_violations']:.1f}")
    print(f"  DR Viol     : {result['dr_violations']:.1f}")
    print(f"  Solar Used  : {result['solar_utilized_kwh']:.3f} kWh")


if __name__ == "__main__":
    main()