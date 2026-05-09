"""Rule-based HVAC controller."""
import numpy as np
from utils.helpers import decode_action, encode_action


class RuleBasedController:
    def __init__(self, config: dict):
        self.config = config
        self.num_rooms = config["environment"]["num_rooms"]
        self.target_temp = config["environment"]["target_temp"]
        self.peak_hours = config["grid"]["peak_hours"]
        self.timestep_minutes = config["environment"]["timestep_minutes"]

    def select_action(self, obs: np.ndarray, step: int, room_temps: np.ndarray,
                      occupancy: np.ndarray, price: float, dr_active: bool,
                      price_forecast: np.ndarray = None) -> int:
        per_room = []
        hour = int((step * self.timestep_minutes / 60)) % 24
        is_peak = hour in self.peak_hours
        next_peak = self._next_hour_is_peak(step)

        for i in range(self.num_rooms):
            if dr_active:
                per_room.append(0)  # DR: everything off
                continue

            temp = room_temps[i]
            occupied = occupancy[i] > 0.5

            if not occupied:
                per_room.append(0)
                continue

            deviation = temp - self.target_temp

            if deviation > 1.5:
                per_room.append(1)   # cool
            elif deviation > 0.5 and not is_peak:
                per_room.append(1)   # cool off-peak
            elif deviation > 0.5 and is_peak:
                per_room.append(1)   # still cool even on-peak (comfort priority)
            elif deviation < -1.0:
                per_room.append(2)   # heat
            elif deviation < -0.5:
                per_room.append(2)   # heat
            else:
                # Pre-cool logic: if next hour is peak, cool now if slightly warm
                if next_peak and deviation > -0.5 and not is_peak:
                    per_room.append(1)
                else:
                    per_room.append(0)

        return encode_action(per_room)

    def _next_hour_is_peak(self, step: int) -> bool:
        next_hour = int(((step + 4) * self.timestep_minutes / 60)) % 24
        return next_hour in self.peak_hours