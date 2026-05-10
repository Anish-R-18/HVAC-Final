"""Visualization pipeline for HVAC RL project."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

sns.set_theme(style="darkgrid")

PALETTE = {
    "Rule-Based": "#4C72B0",
    "DQN": "#DD8452",
    "PPO": "#55A868",
    "solar": "#FFC107",
    "grid": "#E53935",
    "cool": "#29B6F6",
    "heat": "#EF5350",
    "off": "#BDBDBD",
    "occupied": "#A5D6A7",
    "unoccupied": "#EEEEEE",
}


def _save(fig, save_path):
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_reward_curves(metrics_df: pd.DataFrame, agents: list,
                       reward_col: str = "total_reward", save_path: str = None):
    fig, ax = plt.subplots(figsize=(10, 5))
    for agent in agents:
        sub = metrics_df[metrics_df["agent"] == agent] if "agent" in metrics_df.columns else metrics_df
        rewards = sub[reward_col].values if reward_col in sub.columns else sub.iloc[:, 0].values
        episodes = np.arange(len(rewards))
        ax.plot(episodes, rewards, alpha=0.3, color=PALETTE.get(agent, None), linewidth=1)
        window = min(20, len(rewards))
        rolled = pd.Series(rewards).rolling(window, min_periods=1).mean().values
        ax.plot(episodes, rolled, label=agent, color=PALETTE.get(agent, None), linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Training Reward Curves")
    ax.legend()
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_room_temperatures(episode_log: list, target_temp: float,
                           num_rooms: int = 3, episode_num: int = 0, save_path: str = None):
    steps = [e["step"] for e in episode_log]
    fig, axes = plt.subplots(num_rooms, 1, figsize=(12, 3 * num_rooms), sharex=True)
    if num_rooms == 1:
        axes = [axes]

    for r in range(num_rooms):
        ax = axes[r]
        temps = [e["room_temps"][r] for e in episode_log]
        occ = [e["occupancy"][r] for e in episode_log]
        ax.plot(steps, temps, color="#1976D2", linewidth=1.5, label=f"Room {r+1} Temp")
        ax.axhline(target_temp, color="red", linestyle="--", linewidth=1, label="Target")
        ax.axhline(target_temp + 1, color="orange", linestyle=":", linewidth=0.8)
        ax.axhline(target_temp - 1, color="orange", linestyle=":", linewidth=0.8)
        # Shade occupancy
        for t in range(len(steps)):
            color = PALETTE["occupied"] if occ[t] > 0.5 else PALETTE["unoccupied"]
            if t < len(steps) - 1:
                ax.axvspan(steps[t], steps[t + 1], alpha=0.2, color=color, linewidth=0)
        ax.set_ylabel("°C")
        ax.set_title(f"Room {r+1}")
        ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Timestep")
    fig.suptitle(f"Room Temperature Profiles — Episode {episode_num}", fontsize=13)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_occupancy_vs_cooling(episode_log: list, save_path: str = None):
    steps = [e["step"] for e in episode_log]
    occupancy_total = [np.sum(e["occupancy"]) for e in episode_log]
    cooling_count = [sum(1 for a in e["actions"] if a == 1) for e in episode_log]

    fig, ax1 = plt.subplots(figsize=(12, 4))
    ax2 = ax1.twinx()
    ax1.bar(steps, occupancy_total, color="#66BB6A", alpha=0.5, label="Occupied Rooms")
    ax2.plot(steps, cooling_count, color="#29B6F6", linewidth=2, label="Cooling Actions")
    ax1.set_xlabel("Timestep")
    ax1.set_ylabel("Occupied Rooms", color="#66BB6A")
    ax2.set_ylabel("Rooms Cooling", color="#29B6F6")
    ax1.set_title("Occupancy vs HVAC Cooling Activity")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_solar_utilization(episode_log: list, timestep_minutes: int = 15, save_path: str = None):
    steps = [e["step"] for e in episode_log]
    solar_used = [e["solar_kw"] for e in episode_log]
    solar_curtailed = [e["solar_curtailed_kw"] for e in episode_log]
    grid_draw = [e["grid_kw"] for e in episode_log]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.stackplot(steps, solar_used, solar_curtailed, grid_draw,
                 labels=["Solar Used", "Solar Curtailed", "Grid Draw"],
                 colors=[PALETTE["solar"], "#FFF176", PALETTE["grid"]],
                 alpha=0.8)
    hours = [s * timestep_minutes / 60 for s in steps]
    ax.set_xlabel("Hour of Day")
    ax.set_xticks(steps[::4])
    ax.set_xticklabels([f"{h:.0f}h" for h in hours[::4]])
    ax.set_ylabel("kW")
    ax.set_title("Solar Generation and Grid Utilization")
    ax.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_energy_cost_comparison(comparison_df: pd.DataFrame, save_path: str = None):
    # Ensure agent names are the index
    df_in = comparison_df.copy()
    if "agent" in df_in.columns and df_in.index.dtype != object:
        df_in = df_in.set_index("agent")

    metrics = ["mean_reward", "total_cost", "comfort_violations", "dr_violations"]
    available = [m for m in metrics if m in df_in.columns]
    if not available:
        print("[WARN] plot_energy_cost_comparison: no plottable metrics found.")
        return None

    df = df_in[available].copy().astype(float)

    # Normalize to Rule-Based baseline if present
    if "Rule-Based" in df.index:
        baseline = df.loc["Rule-Based"]
        for col in available:
            bval = baseline[col]
            df[col] = df[col] / bval if abs(bval) > 1e-9 else df[col]

    fig, axes = plt.subplots(1, len(available), figsize=(4 * len(available), 5))
    if len(available) == 1:
        axes = [axes]

    for ax, metric in zip(axes, available):
        vals = df[metric]
        colors = [PALETTE.get(idx, "#78909C") for idx in df.index]
        bars = ax.bar(df.index, vals, color=colors, edgecolor="white", linewidth=0.5)
        ax.axhline(1.0, color="black", linestyle="--", linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.02,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_title(metric.replace("_", " ").title())
        ax.set_ylabel("Normalized to Baseline")
        ax.tick_params(axis="x", rotation=15)

    fig.suptitle("Agent Performance vs Rule-Based Baseline", fontsize=13)
    fig.tight_layout()
    _save(fig, save_path)
    return fig


def plot_price_and_solar_overlay(episode_log: list, timestep_minutes: int = 15, save_path: str = None):
    steps = [e["step"] for e in episode_log]
    prices = [e["price"] for e in episode_log]
    solar = [e["solar_kw"] for e in episode_log]
    dr_flags = [e["dr_active"] for e in episode_log]

    fig, ax1 = plt.subplots(figsize=(12, 4))
    ax2 = ax1.twinx()

    ax1.step(steps, prices, color="#E53935", linewidth=1.5, label="Electricity Price (₹/kWh)")
    ax2.fill_between(steps, solar, alpha=0.5, color=PALETTE["solar"], label="Solar Generation (kW)")

    # Highlight DR windows
    in_dr = False
    dr_start = None
    for i, (s, dr) in enumerate(zip(steps, dr_flags)):
        if dr and not in_dr:
            dr_start = s
            in_dr = True
        elif not dr and in_dr:
            ax1.axvspan(dr_start, s, alpha=0.15, color="red", label="DR Event" if dr_start == steps[next((j for j, x in enumerate(dr_flags) if x), 0)] else "")
            in_dr = False

    ax1.set_xlabel("Timestep")
    ax1.set_ylabel("Price (₹/kWh)", color="#E53935")
    ax2.set_ylabel("Solar (kW)", color="#FFC107")
    ax1.set_title("Electricity Price, Solar Generation & Demand Response Events")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
    fig.tight_layout()
    _save(fig, save_path)
    return fig