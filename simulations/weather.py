"""Weather simulation with realistic daily temperature cycle."""
import numpy as np


class WeatherSimulator:
    def __init__(self, episode_length: int, timestep_minutes: int, seed: int = 42):
        self.episode_length = episode_length
        self.timestep_minutes = timestep_minutes
        self.rng = np.random.default_rng(seed + 1)
        self.temp_profile = None
        self.base_temp = 28.0

    def reset(self):
        base = self.rng.uniform(24.0, 34.0)
        swing = self.rng.uniform(4.0, 8.0)
        noise = self.rng.normal(0, 0.5, size=self.episode_length)
        t = np.arange(self.episode_length)
        hours = t * self.timestep_minutes / 60.0
    
        # Clamp sine to >= 0 so temp never drops below base due to sine artifact
        raw_sine = np.sin(np.pi * (hours - 6.0) / 12.0)
        day_mask = (hours >= 6.0) & (hours <= 18.0)
        irradiance = np.where(day_mask, np.maximum(0.0, raw_sine), 0.0)
    
        self.temp_profile = (base + swing * irradiance + noise).astype(np.float32)
        self.base_temp = base

    def get_temperature(self, timestep: int) -> float:
        if self.temp_profile is None:
            return 28.0
        t = min(timestep, self.episode_length - 1)
        return float(self.temp_profile[t])

    def get_forecast(self, timestep: int, horizon: int) -> np.ndarray:
        if self.temp_profile is None:
            return np.full(horizon, 28.0, dtype=np.float32)
        start = min(timestep, self.episode_length - 1)
        end = min(timestep + horizon, self.episode_length)
        forecast = self.temp_profile[start:end]
        if len(forecast) < horizon:
            forecast = np.pad(forecast, (0, horizon - len(forecast)), mode="edge")
        return forecast.astype(np.float32)

    def get_noise_level(self, timestep: int) -> float:
        """Used by solar for cloud cover estimation."""
        return float(self.rng.uniform(0.0, 0.3))