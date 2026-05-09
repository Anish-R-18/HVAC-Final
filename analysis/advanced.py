"""Advanced analysis for HVAC RL agent behavior."""
from unittest import result

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from pathlib import Path
import time

from utils.helpers import ensure_dir
from evaluate import evaluate_agent, compare_agents


def analyze_precooling_behavior(episode_log: list, target_temp: float = 22.0) -> dict:
    precool_events = []
    peak_comfort = []

    for entry in episode_log:
        price = entry["price"]
        actions = entry["actions"]
        temps = entry["room_temps"]
        occ = entry["occupancy"]

        is_low_price = price < 0.10
        is_cooling = any(a == 1 for a in actions)
        below_target = any(t < target_temp for t in temps)

        if is_low_price and is_cooling and below_target:
            precool_events.append(entry["step"])

        if price >= 0.18:
            for i, (t, o) in enumerate(zip(temps, occ)):
                if o > 0.5:
                    peak_comfort.append(abs(t - target_temp))

    pre_cooling_score = (
        1.0 - np.mean(peak_comfort) / 2.0 if peak_comfort else 0.5
    )
    pre_cooling_score = float(np.clip(pre_cooling_score, 0, 1))

    return {
        "pre_cooling_events": len(precool_events),
        "avg_temp_during_peak": float(np.mean(peak_comfort)) if peak_comfort else 0.0,
        "pre_cooling_score": pre_cooling_score,
    }


def analyze_demand_response_compliance(episode_log: list,
                                        dr_threshold_kw: float = 3.0) -> dict:
    dr_steps = [e for e in episode_log if e["dr_active"]]
    if not dr_steps:
        return {"n_dr_events": 0, "compliance_rate": 1.0,
                "avg_load_during_dr": 0.0, "max_temp_sacrifice": 0.0}

    loads = [e["total_hvac_kw"] for e in dr_steps]
    compliant = [1 for l in loads if l < dr_threshold_kw]
    temp_deviations = []
    target = 22.0
    for e in dr_steps:
        for i, (t, o) in enumerate(zip(e["room_temps"], e["occupancy"])):
            if o > 0.5:
                temp_deviations.append(abs(t - target))

    return {
        "n_dr_events": len(dr_steps),
        "compliance_rate": float(len(compliant) / len(loads)) if loads else 1.0,
        "avg_load_during_dr": float(np.mean(loads)),
        "max_temp_sacrifice": float(np.max(temp_deviations)) if temp_deviations else 0.0,
    }


def analyze_solar_aware_policy(episode_log: list) -> dict:
    solar = np.array([e["solar_kw"] for e in episode_log])
    hvac = np.array([e["total_hvac_kw"] for e in episode_log])
    solar_gen = np.array([e["solar_kw"] + e["solar_curtailed_kw"] for e in episode_log])

    corr = 0.0
    if np.std(solar) > 0 and np.std(hvac) > 0:
        corr, _ = pearsonr(solar, hvac)

    total_generated = float(np.sum(solar_gen))
    total_used = float(np.sum(solar))
    utilization = total_used / total_generated if total_generated > 0 else 0.0

    wasted = [e for e in episode_log
               if (e["solar_kw"] + e["solar_curtailed_kw"]) > 0.5
               and e["total_hvac_kw"] < 0.1
               and sum(e["occupancy"]) == 0]
    wasted_kwh = sum(e["solar_curtailed_kw"] * (15 / 60) for e in wasted)

    return {
        "solar_correlation": float(corr),
        "solar_utilization_rate": float(utilization),
        "wasted_solar_kwh": float(wasted_kwh),
    }


def run_full_benchmark(agents: dict, env, n_episodes: int = 5,
                        config: dict = None) -> pd.DataFrame:
    ensure_dir("results")
    rows = []
    for name, model in agents.items():
        print(f"  Benchmarking: {name}...")
        result = evaluate_agent(model, env, n_episodes=n_episodes, agent_name=name)
        # In run_full_benchmark, replace the logs line:
        ep_logs = result.get("episode_logs", [])
        logs = ep_logs[0] if ep_logs else []
        
        pre = analyze_precooling_behavior(logs, target_temp=config["environment"]["target_temp"] if config else 22.0)
        dr  = analyze_demand_response_compliance(logs, dr_threshold_kw=config["grid"]["dr_threshold_kw"] if config else 3.0)
        sol = analyze_solar_aware_policy(logs)

        rows.append({
            "agent": name,
            "mean_reward": result["mean_reward"],
            "std_reward": result["std_reward"],
            "total_cost": result["total_cost"],
            "comfort_violations": result["comfort_violations"],
            "dr_compliance": dr["compliance_rate"],
            "solar_utilization": sol["solar_utilization_rate"],
            "pre_cooling_score": pre["pre_cooling_score"],
        })

    df = pd.DataFrame(rows).set_index("agent")
    ts = time.strftime("%Y%m%d_%H%M%S")
    df.to_csv(f"results/benchmark_{ts}.csv")
    return df


def generate_analysis_report(benchmark_df: pd.DataFrame, output_dir: str = "results"):
    ensure_dir(output_dir)
    report_lines = []
    report_lines.append("=" * 60)
    report_lines.append("HVAC RL BENCHMARK REPORT")
    report_lines.append("=" * 60)
    report_lines.append(benchmark_df.to_string())
    report_lines.append("")

    if not benchmark_df.empty:
        best_reward = benchmark_df["mean_reward"].idxmax()
        best_cost = benchmark_df["total_cost"].idxmin()
        best_dr = benchmark_df["dr_compliance"].idxmax()
        best_solar = benchmark_df["solar_utilization"].idxmax()
        report_lines += [
            f"Best Reward     : {best_reward}",
            f"Lowest Cost     : {best_cost}",
            f"Best DR Compliance: {best_dr}",
            f"Best Solar Util : {best_solar}",
        ]

    text = "\n".join(report_lines)
    print(text)
    out = Path(output_dir) / "report.txt"
    out.write_text(text)
    print(f"\nReport saved → {out}")


def compute_improvement_over_baseline(benchmark_df: pd.DataFrame) -> dict:
    if "Rule-Based" not in benchmark_df.index:
        print("No Rule-Based baseline found.")
        return {}

    baseline = benchmark_df.loc["Rule-Based"]
    results = {}
    for agent in benchmark_df.index:
        if agent == "Rule-Based":
            continue
        row = benchmark_df.loc[agent]
        improvements = {}
        for col in benchmark_df.columns:
            bval = float(baseline[col])
            aval = float(row[col])
            if abs(bval) > 1e-9:
                pct = (aval - bval) / abs(bval) * 100
            else:
                pct = 0.0  # baseline is zero, avoid div-by-zero
            improvements[col] = round(pct, 2)
        results[agent] = improvements

    print("\nImprovement over Rule-Based Baseline (%):")
    try:
        print(pd.DataFrame(results).T.to_string())
    except Exception:
        print(results)
    return results