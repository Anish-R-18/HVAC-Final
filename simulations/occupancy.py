"""Occupancy simulation with realistic daily patterns."""
import numpy as np


class OccupancySimulator:
    def __init__(self, num_rooms: int, seed: int = 42):
        self.num_rooms = num_rooms
        self.rng = np.random.default_rng(seed)
        self.schedule = None

    def reset(self):
        # Each room gets an independent schedule for the episode (96 steps = 1 day)
        self.schedule = []
        for _ in range(self.num_rooms):
            room_sched = self._generate_schedule()
            self.schedule.append(room_sched)

    def _generate_schedule(self) -> np.ndarray:
        """Generate 96-step occupancy schedule."""
        steps = 96
        prob = np.zeros(steps)
        for t in range(steps):
            hour = (t * 15) / 60  # convert step to hour
            if 8 <= hour < 12:
                prob[t] = 0.85
            elif 12 <= hour < 13:
                prob[t] = 0.4
            elif 13 <= hour < 18:
                prob[t] = 0.8
            elif 7 <= hour < 8 or 18 <= hour < 20:
                prob[t] = 0.3
            else:
                prob[t] = 0.05
        # Add room-specific noise
        prob = np.clip(prob + self.rng.uniform(-0.1, 0.1, size=steps), 0, 1)
        return (self.rng.random(steps) < prob).astype(np.float32)

    def get_occupancy(self, timestep: int) -> np.ndarray:
        if self.schedule is None:
            return np.zeros(self.num_rooms, dtype=np.float32)
        t = min(timestep, len(self.schedule[0]) - 1)
        return np.array([self.schedule[r][t] for r in range(self.num_rooms)], dtype=np.float32)

    def get_schedule(self) -> list:
        return self.schedule