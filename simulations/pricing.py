"""Time-of-Use electricity pricing with demand response events."""
import numpy as np


class ElectricityPricing:
    def __init__(self, config: dict):
        self.config = config
        self.rng = np.random.default_rng(99)
        self.price_schedule = None
        self.dr_schedule = None
        self.timestep_minutes = 15

    def reset(self):
        steps = 96
        prices = np.zeros(steps, dtype=np.float32)
        dr_events = np.zeros(steps, dtype=bool)

        for t in range(steps):
            hour = int((t * self.timestep_minutes) / 60)
            if hour in self.config["peak_hours"]:
                prices[t] = self.config["peak_price"]
            elif hour in self.config.get("mid_hours", []):
                prices[t] = self.config["mid_price"]
            else:
                prices[t] = self.config["base_price"]

        # Random DR event windows (1-2 per episode)
        n_dr = self.rng.integers(0, 3)
        for _ in range(n_dr):
            start = self.rng.integers(28, 72)  # between 7am and 6pm
            duration = self.rng.integers(4, 9)  # 1-2 hours
            dr_events[start:start + duration] = True

        self.price_schedule = prices
        self.dr_schedule = dr_events

    def get_price(self, timestep: int) -> float:
        if self.price_schedule is None:
            return self.config["base_price"]
        t = min(timestep, len(self.price_schedule) - 1)
        return float(self.price_schedule[t])

    def get_price_forecast(self, timestep: int, horizon: int = 4) -> np.ndarray:
        if self.price_schedule is None:
            return np.full(horizon, self.config["base_price"], dtype=np.float32)
        start = min(timestep, len(self.price_schedule) - 1)
        end = min(timestep + horizon, len(self.price_schedule))
        fc = self.price_schedule[start:end]
        if len(fc) < horizon:
            fc = np.pad(fc, (0, horizon - len(fc)), mode="edge")
        return fc.astype(np.float32)

    def is_demand_response(self, timestep: int) -> bool:
        if self.dr_schedule is None:
            return False
        t = min(timestep, len(self.dr_schedule) - 1)
        return bool(self.dr_schedule[t])