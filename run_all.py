"""Master execution script — runs full pipeline end-to-end."""
import matplotlib
matplotlib.use('Agg')
import argparse
import subprocess
import sys
from pathlib import Path
from stable_baselines3 import DQN, PPO

from env.hvac_env import HVACEnv
from baselines.rule_based import RuleBasedController
from utils.helpers import load_config, ensure_dir, validate_env
from evaluate import evaluate_agent
from analysis.advanced import (
    run_full_benchmark, generate_analysis_report, compute_improvement_over_baseline
)
from visualization.plots import (
    plot_room_temperatures, plot_solar_utilization,
    plot_price_and_solar_overlay, plot_energy_cost_comparison,
    plot_occupancy_vs_cooling
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--quick", action="store_true", help="Use minimal steps for fast test")
    return p.parse_args()


def run_training(script: str, extra_args: list = []):
    cmd = [sys.executable, script] + extra_args
    print(f"\n>>> Running: {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[WARNING] {script} failed: {e}. Continuing...")


def main():
    args = parse_args()
    config = load_config(args.config)

    ensure_dir("plots")
    ensure_dir("results")
    ensure_dir("models")

    timesteps = "50000" if args.quick else str(config["training"]["total_timesteps"])
    n_eval = 2 if args.quick else 5

    print("\n" + "=" * 50)
    print("STEP 1: Environment Validation")
    print("=" * 50)
    env = HVACEnv(config)
    validate_env(env, n_episodes=2)

    print("\n" + "=" * 50)
    print("STEP 2: Training DQN")
    print("=" * 50)
    run_training("train_dqn.py", ["--timesteps", timesteps, "--config", args.config])

    print("\n" + "=" * 50)
    print("STEP 3: Training PPO")
    print("=" * 50)
    run_training("train_ppo.py", ["--timesteps", timesteps, "--config", args.config])

    print("\n" + "=" * 50)
    print("STEP 4: Benchmark All Agents")
    print("=" * 50)
    eval_env = HVACEnv(config)

    agents = {"Rule-Based": None}
    dqn_path = "models/dqn_best/best_model.zip"
    ppo_path = "models/ppo_best/best_model.zip"

    if Path(dqn_path).exists():
        agents["DQN"] = DQN.load(dqn_path)
    if Path(ppo_path).exists():
        agents["PPO"] = PPO.load(ppo_path)

    benchmark_df = run_full_benchmark(agents, eval_env, n_episodes=n_eval, config=config)
    print("\nBenchmark Results:")
    print(benchmark_df.to_string())

    print("\n" + "=" * 50)
    print("STEP 5: Analysis Report")
    print("=" * 50)
    generate_analysis_report(benchmark_df, output_dir="results")
    compute_improvement_over_baseline(benchmark_df)

    print("\n" + "=" * 50)
    print("STEP 6: Visualizations")
    print("=" * 50)
    rule_result = evaluate_agent(None, eval_env, n_episodes=1, agent_name="Rule-Based")
    log = rule_result["episode_logs"][0] if rule_result["episode_logs"] else []

    if log:
        plot_room_temperatures(log, target_temp=config["environment"]["target_temp"],
                               num_rooms=config["environment"]["num_rooms"],
                               save_path="plots/room_temperatures.png")
        plot_solar_utilization(log, save_path="plots/solar_utilization.png")
        plot_price_and_solar_overlay(log, save_path="plots/price_solar_overlay.png")
        plot_occupancy_vs_cooling(log, save_path="plots/occupancy_vs_cooling.png")
        print("✓ Plots saved to plots/")

    if len(benchmark_df) > 1:
        # plot_energy_cost_comparison(benchmark_df.reset_index(), save_path="plots/agent_comparison.png")
        plot_energy_cost_comparison(benchmark_df, save_path="plots/agent_comparison.png")


    print("\n" + "=" * 60)
    print("ALL DONE. Check: results/ and plots/ for outputs.")
    print("=" * 60)


if __name__ == "__main__":
    main()