"""Metrics collection and episode tracking."""
import numpy as np
import pandas as pd
from collections import defaultdict


class MetricsCollector:
    def __init__(self):
        self.episode_records = []
        self._reset_step_buffer()

    def _reset_step_buffer(self):
        self.step_rewards = []
        self.step_costs = []
        self.step_comfort_violations = []
        self.step_dr_violations = []
        self.step_solar = []
        self.step_temps = []
        self.step_occupancy = []

    def record_step(self, reward: float, room_temps: np.ndarray,
                    occupancy: np.ndarray, energy_info: dict, target_temp: float):
        self.step_rewards.append(reward)
        self.step_costs.append(energy_info.get("energy_cost", 0))
        self.step_solar.append(energy_info.get("solar_kw", 0))
        self.step_temps.append(room_temps.copy())
        self.step_occupancy.append(occupancy.copy())
        # Comfort violation: occupied room > ±1°C from target
        violation = 0
        for i in range(len(room_temps)):
            if occupancy[i] > 0.5 and abs(room_temps[i] - target_temp) > 1.0:
                violation += 1
        self.step_comfort_violations.append(violation)
        if energy_info.get("demand_response_violation", False):
            self.step_dr_violations.append(1)
        else:
            self.step_dr_violations.append(0)

    def get_episode_summary(self, episode_num: int) -> dict:
        temps = np.array(self.step_temps)      # (steps, rooms)
        occ = np.array(self.step_occupancy)    # (steps, rooms)
        occupied_mask = occ > 0.5
        occupied_temps = temps[occupied_mask] if occupied_mask.any() else temps

        return {
            "episode": episode_num,
            "mean_reward": float(np.mean(self.step_rewards)),
            "total_reward": float(np.sum(self.step_rewards)),
            "total_cost": float(np.sum(self.step_costs)),
            "total_energy_kwh": float(np.sum(self.step_costs)),  # proxy
            "comfort_violations": int(np.sum(self.step_comfort_violations)),
            "dr_violations": int(np.sum(self.step_dr_violations)),
            "solar_utilized_kwh": float(np.sum(self.step_solar)) * (15/60),
            "avg_temp_deviation": float(np.mean(np.abs(occupied_temps - 22.0)))
            if len(occupied_temps) > 0 else 0.0,
        }

    def record_episode(self, summary: dict):
        self.episode_records.append(summary)
        self._reset_step_buffer()

    def get_training_summary(self) -> pd.DataFrame:
        return pd.DataFrame(self.episode_records)

    def reset_episode(self):
        self._reset_step_buffer()