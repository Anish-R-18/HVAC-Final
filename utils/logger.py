"""Experiment logging utilities."""
import json
import csv
import time
from pathlib import Path


class ExperimentLogger:
    def __init__(self, experiment_name: str, log_dir: str = "logs"):
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.run_dir = Path(log_dir) / f"{experiment_name}_{ts}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.run_dir / "run.log"
        self.csv_file = self.run_dir / "episodes.csv"
        self._csv_initialized = False
        self.log_message(f"Experiment: {experiment_name} started.")

    def log_hyperparams(self, params: dict):
        p = self.run_dir / "hyperparams.json"
        with open(p, "w") as f:
            json.dump(params, f, indent=2)

    def log_episode(self, episode_num: int, metrics: dict):
        if not self._csv_initialized:
            with open(self.csv_file, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["episode"] + list(metrics.keys()))
                writer.writeheader()
            self._csv_initialized = True
        with open(self.csv_file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["episode"] + list(metrics.keys()))
            writer.writerow({"episode": episode_num, **metrics})

    def log_message(self, msg: str, level: str = "INFO"):
        line = f"[{time.strftime('%H:%M:%S')}][{level}] {msg}"
        print(line)
        try:
            with open(self.log_file, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def get_run_dir(self) -> Path:
        return self.run_dir

# Add to utils/logger.py

from stable_baselines3.common.callbacks import BaseCallback

class MetricsCallback(BaseCallback):
    """Logs episode metrics to ExperimentLogger for any SB3 algorithm."""
    def __init__(self, exp_logger, verbose=0):
        super().__init__(verbose)
        self.exp_logger = exp_logger
        self.ep_count = 0

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            ep_info = info.get("episode")
            if ep_info:
                self.ep_count += 1
                self.exp_logger.log_episode(self.ep_count, {
                    "reward": round(float(ep_info["r"]), 3),
                    "length": int(ep_info["l"]),
                })
        return True