"""Solar generation simulation."""
import numpy as np


class SolarGenerator:
    def __init__(self, config: dict, weather=None, seed: int = 77):
        self.config = config
        self.weather = weather
        self.base_seed = seed
        self.episode_count = 0
        self.rng = np.random.default_rng(seed)
        self.generation_profile = None

    def reset(self):
        # Each episode gets a deterministic but unique solar profile
        self.rng = np.random.default_rng(self.base_seed + self.episode_count)
        self.episode_count += 1
        steps = 96
        timestep_minutes = 15
        profile = np.zeros(steps, dtype=np.float32)
        sunrise = self.config["sunrise_hour"]
        sunset = self.config["sunset_hour"]
        capacity = self.config["panel_capacity_kw"]
        efficiency = self.config["efficiency"]

        for t in range(steps):
            hour = (t * timestep_minutes) / 60.0
            if sunrise <= hour <= sunset:
                # Sinusoidal irradiance curve peaking at solar noon
                solar_noon = (sunrise + sunset) / 2
                irradiance = np.sin(np.pi * (hour - sunrise) / (sunset - sunrise))
                cloud_factor = self.rng.uniform(0.6, 1.0)
                profile[t] = capacity * efficiency * irradiance * cloud_factor * 5.0
                profile[t] = min(profile[t], capacity)

        self.generation_profile = profile

    def get_generation(self, timestep: int) -> float:
        if self.generation_profile is None:
            return 0.0
        t = min(timestep, len(self.generation_profile) - 1)
        return float(self.generation_profile[t])