"""Evaluation utilities for all agents."""
import numpy as np
import pandas as pd
from tqdm import tqdm

from env.hvac_env import HVACEnv
from baselines.rule_based import RuleBasedController
from utils.metrics import MetricsCollector
from utils.helpers import load_config


def evaluate_agent(model, env: HVACEnv, n_episodes: int = 5,
                   deterministic: bool = True, agent_name: str = "Agent") -> dict:
    from baselines.rule_based import RuleBasedController
    collector = MetricsCollector()
    all_summaries = []
    all_logs = []
    config = env.config
    # Instantiate rule-based controller once per evaluation
    rule_controller = RuleBasedController(config) if model is None else None

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False

        while not done:
            if model is None:
                step = env.current_step
                action = rule_controller.select_action(
                    obs, step, env.room_temps,
                    env.occupancy_sim.get_occupancy(step),
                    env.pricing_sim.get_price(step),
                    env.pricing_sim.is_demand_response(step),
                )
            else:
                action, _ = model.predict(obs, deterministic=deterministic)

            obs, reward, term, trunc, info = env.step(int(action))
            done = term or trunc

            occ = env.occupancy_sim.get_occupancy(max(env.current_step - 1, 0))
            collector.record_step(reward, env.room_temps.copy(), occ, info, env.target_temp)

        summary = collector.get_episode_summary(ep)
        collector.record_episode(summary)
        all_summaries.append(summary)
        all_logs.append(env.episode_log.copy())

    df = pd.DataFrame(all_summaries)
    return {
        "agent": agent_name,
        "mean_reward": float(df["mean_reward"].mean()),
        "std_reward": float(df["mean_reward"].std()),
        "total_cost": float(df["total_cost"].mean()),
        "comfort_violations": float(df["comfort_violations"].mean()),
        "dr_violations": float(df["dr_violations"].mean()),
        "solar_utilized_kwh": float(df["solar_utilized_kwh"].mean()),
        "avg_temp_deviation": float(df["avg_temp_deviation"].mean()),
        "episode_logs": all_logs,
    }


def compare_agents(agents: dict, env: HVACEnv, n_episodes: int = 5) -> pd.DataFrame:
    rows = []
    for name, model in agents.items():
        print(f"Evaluating: {name}...")
        result = evaluate_agent(model, env, n_episodes=n_episodes, agent_name=name)
        rows.append({k: v for k, v in result.items() if k != "episode_logs"})
    return pd.DataFrame(rows).set_index("agent")