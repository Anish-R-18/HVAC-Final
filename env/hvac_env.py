"""HVAC Gymnasium Environment — skeleton populated across phases."""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from collections import defaultdict

from utils.helpers import load_config, decode_action, encode_action
from simulations.occupancy import OccupancySimulator
from simulations.weather import WeatherSimulator
from simulations.pricing import ElectricityPricing
from simulations.solar import SolarGenerator


class HVACEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: dict = None, config_path: str = "configs/config.yaml"):
        super().__init__()
        self.config = config or load_config(config_path)
        self._init_params()
        self._init_simulators()
        self._init_spaces()
        self.current_step = 0
        self.room_temps = np.full(self.num_rooms, self.target_temp, dtype=np.float32)
        self.episode_stats = defaultdict(float)
        self.episode_log = []

    def _init_params(self):
        ec = self.config["environment"]
        hc = self.config["hvac"]
        tc = self.config["thermal"]
        self.num_rooms = ec["num_rooms"]
        self.episode_length = ec["episode_length"]
        self.timestep_minutes = ec["timestep_minutes"]
        self.timestep_seconds = self.timestep_minutes * 60
        self.timestep_hours = self.timestep_minutes / 60
        self.target_temp = ec["target_temp"]
        self.temp_min = ec["temp_min"]
        self.temp_max = ec["temp_max"]
        self.max_power_kw = hc["max_power_kw"]
        self.cop_cooling = hc["cop_cooling"]
        self.cop_heating = hc["cop_heating"]
        self.R = tc["resistance"]
        self.C = tc["capacitance"]
        self.steps_per_day = int(24 * 60 / self.timestep_minutes)
        self.n_actions = 3 ** self.num_rooms

    def _init_simulators(self):
        cfg = self.config
        self.occupancy_sim = OccupancySimulator(self.num_rooms, cfg["training"]["seed"])
        self.weather_sim = WeatherSimulator(self.episode_length, self.timestep_minutes, cfg["training"]["seed"])
        self.pricing_sim = ElectricityPricing(cfg["grid"])
        self.solar_sim = SolarGenerator(cfg["solar"], self.weather_sim,
                                 seed=cfg["training"].get("seed", 77))

    def _init_spaces(self):
        # obs: room_temps(n) + occupancy(n) + outdoor_temp(1) + tod(1) + dow(1)
        #       + price(1) + price_forecast(4) + solar(1) + dr_flag(1)
        obs_dim = self.num_rooms * 2 + 10  # ← This should still be correct
        # For 5 rooms: 5*2 + 10 = 20 ✓
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(self.n_actions)  # 3^5 = 243

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.room_temps = np.full(self.num_rooms, self.target_temp + np.random.uniform(-2, 2), dtype=np.float32)
        self.occupancy_sim.reset()
        self.weather_sim.reset()
        self.pricing_sim.reset()
        self.solar_sim.reset()
        self.episode_stats = defaultdict(float)
        self.episode_log = []
        return self._build_observation(), {}

    def step(self, action: int):
        if self.current_step >= self.episode_length:
            raise RuntimeError("step() called on a terminated episode. Call reset() first.")

        per_room_actions = decode_action(action, self.num_rooms)
        occupancy = self.occupancy_sim.get_occupancy(self.current_step)
        outdoor_temp = self.weather_sim.get_temperature(self.current_step)
        price = self.pricing_sim.get_price(self.current_step)
        dr_active = self.pricing_sim.is_demand_response(self.current_step)
        solar_kw = self.solar_sim.get_generation(self.current_step)

        hvac_power_kw, hvac_effects = self._compute_hvac_effect(per_room_actions)
        self._update_temperatures(outdoor_temp, hvac_effects)
        energy_info = self._compute_energy(hvac_power_kw, solar_kw, price, dr_active)
        reward = self._compute_reward(occupancy, energy_info, dr_active)

        self._update_stats(energy_info, reward)
        self._log_step(per_room_actions, occupancy, outdoor_temp, price, solar_kw, dr_active, energy_info, reward)

        self.current_step += 1
        terminated = self.current_step >= self.episode_length
        obs = self._build_observation()
        return obs, float(reward), terminated, False, energy_info

    def _compute_hvac_effect(self, per_room_actions):
        power_kw = np.zeros(self.num_rooms, dtype=np.float64)
        effects_w = np.zeros(self.num_rooms, dtype=np.float64)
        for i, a in enumerate(per_room_actions):
            if a == 1:   # cool
                power_kw[i] = self.max_power_kw
                effects_w[i] = -self.max_power_kw * 1000 * self.cop_cooling
            elif a == 2: # heat
                power_kw[i] = self.max_power_kw
                effects_w[i] = self.max_power_kw * 1000 * self.cop_heating
        return power_kw, effects_w

    def _update_temperatures(self, outdoor_temp: float, hvac_effects_w: np.ndarray):
        for i in range(self.num_rooms):
            delta_T = (self.timestep_seconds / self.C) * (
                (outdoor_temp - self.room_temps[i]) / self.R + hvac_effects_w[i]
            )
            self.room_temps[i] = float(np.clip(self.room_temps[i] + delta_T, self.temp_min, self.temp_max))

    def _compute_energy(self, hvac_power_kw, solar_kw, price, dr_active) -> dict:
        total_hvac_kw = float(np.sum(hvac_power_kw))
        net_grid_kw = max(0.0, total_hvac_kw - solar_kw)
        solar_used_kw = min(solar_kw, total_hvac_kw)
        solar_curtailed_kw = max(0.0, solar_kw - total_hvac_kw)
        energy_kwh = net_grid_kw * self.timestep_hours
        cost = energy_kwh * price
        dr_violation = dr_active and total_hvac_kw > self.config["grid"]["dr_threshold_kw"]
        return {
            "hvac_power_kw": hvac_power_kw,
            "total_hvac_kw": total_hvac_kw,
            "solar_kw": solar_used_kw,
            "solar_curtailed_kw": solar_curtailed_kw,
            "net_grid_kw": net_grid_kw,
            "energy_cost": cost,
            "demand_response_violation": dr_violation,
            "price": price,
            "dr_active": dr_active,
        }

    def _compute_reward(self, occupancy, energy_info, dr_active) -> float:
        rc = self.config["reward"]
        r_comfort = 0.0
        for i in range(self.num_rooms):
            if occupancy[i] > 0.5:
                r_comfort -= rc["comfort_weight"] * abs(self.room_temps[i] - self.target_temp)
        r_comfort /= self.num_rooms

        r_cost = -rc["cost_weight"] * energy_info["energy_cost"]
        r_dr = -rc["dr_penalty"] if energy_info["demand_response_violation"] else 0.0
        r_solar = rc["solar_bonus_weight"] * energy_info["solar_kw"] * self.timestep_hours
        all_off = energy_info["total_hvac_kw"] < 0.1
        all_unoccupied = np.all(occupancy < 0.5)
        r_vacancy = rc["vacancy_bonus"] if (all_off and all_unoccupied) else 0.0

        total = r_comfort + r_cost + r_dr + r_solar + r_vacancy
        return float(np.clip(total, -10.0, 10.0))

    def _build_observation(self) -> np.ndarray:
        step = self.current_step
        occupancy = self.occupancy_sim.get_occupancy(step)
        outdoor_temp = self.weather_sim.get_temperature(step)
        price = self.pricing_sim.get_price(step)
        price_forecast = self.pricing_sim.get_price_forecast(step, 4)
        solar_kw = self.solar_sim.get_generation(step)
        dr_active = float(self.pricing_sim.is_demand_response(step))
        tod = (step % self.steps_per_day) / self.steps_per_day
        dow = ((step // self.steps_per_day) % 7) / 7.0

        # Price range: 3.2 to 8.8 (₹/kWh)
        price_min = self.config["grid"]["base_price"]      # 3.2
        price_max = self.config["grid"]["peak_price"]      # 8.8
        price_range = price_max - price_min                # 5.6

        obs = np.concatenate([
            (self.room_temps - 22.0) / 10.0,
            occupancy,
            [(outdoor_temp - 22.0) / 15.0],
            [tod],
            [dow],
            [(price - price_min) / price_range],           # ✓ FIXED: use config prices
            (price_forecast - price_min) / price_range,    # ✓ FIXED
            [solar_kw / self.config["solar"]["panel_capacity_kw"]],
            [dr_active],
        ]).astype(np.float32)
        return obs

    def _update_stats(self, energy_info: dict, reward: float):
        self.episode_stats["total_reward"] += reward
        self.episode_stats["total_cost"] += energy_info["energy_cost"]
        # FIX: compute actual energy in kWh
        self.episode_stats["total_energy_kwh"] += energy_info["net_grid_kw"] * self.timestep_hours
        self.episode_stats["solar_utilized_kwh"] += energy_info["solar_kw"] * self.timestep_hours
        if energy_info["demand_response_violation"]:
            self.episode_stats["dr_violations"] += 1

    def _log_step(self, actions, occupancy, outdoor_temp, price, solar_kw, dr_active, energy_info, reward):
        self.episode_log.append({
            "step": self.current_step,
            "room_temps": self.room_temps.copy(),
            "occupancy": occupancy.copy(),
            "actions": actions,
            "outdoor_temp": outdoor_temp,
            "price": price,
            "solar_kw": energy_info["solar_kw"],
            "solar_curtailed_kw": energy_info["solar_curtailed_kw"],
            "grid_kw": energy_info["net_grid_kw"],
            "dr_active": dr_active,
            "reward": reward,
            "cost": energy_info["energy_cost"],
            "total_hvac_kw": energy_info["total_hvac_kw"],
        })

    def render(self):
        pass

    def close(self):
        pass