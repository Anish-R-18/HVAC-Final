"""Shared utility functions."""
import yaml
import numpy as np
from pathlib import Path


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def encode_action(per_room_actions: list) -> int:
    """Convert per-room action list to single integer (base-3 encoding)."""
    result = 0
    for a in per_room_actions:
        result = result * 3 + a
    return result


def decode_action(action_int: int, num_rooms: int) -> list:
    """Convert single integer to per-room action list."""
    actions = []
    for _ in range(num_rooms):
        actions.append(action_int % 3)
        action_int //= 3
    return list(reversed(actions))


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def validate_env(env, n_episodes: int = 2):
    """Run quick validation — raises AssertionError on failure."""
    for ep in range(n_episodes):
        obs, info = env.reset()
        assert not np.any(np.isnan(obs)), "NaN in obs after reset"
        assert obs.shape == env.observation_space.shape, "Obs shape mismatch"
        for _ in range(10):
            action = env.action_space.sample()
            obs, reward, term, trunc, info = env.step(action)
            assert not np.any(np.isnan(obs)), "NaN in obs during step"
            assert np.isfinite(reward), f"Non-finite reward: {reward}"
            if term or trunc:
                break
    print("✓ Environment validation passed.")

def print_step_debug(step: int, obs: np.ndarray, reward: float, info: dict):
    print(f"[Step {step:3d}] reward={reward:+.3f} | cost=${info.get('energy_cost',0):.4f} | "
          f"hvac={info.get('total_hvac_kw',0):.2f}kW | solar={info.get('solar_kw',0):.2f}kW | "
          f"dr={'YES' if info.get('dr_active') else 'no'}")
    
def run_debug_checklist(config_path: str = "configs/config.yaml"):
    """Run pre-flight debug checklist. Prints PASS/FAIL per check."""
    results = {}

    def check(name: str, fn):
        try:
            fn()
            results[name] = "PASS"
            print(f"  ✓ {name}")
        except Exception as e:
            results[name] = f"FAIL: {e}"
            print(f"  ✗ {name}: {e}")

    print("\n=== DEBUG CHECKLIST ===")

    check("Config loads", lambda: load_config(config_path))

    config = load_config(config_path)

    from env.hvac_env import HVACEnv
    check("HVACEnv instantiates", lambda: HVACEnv(config))

    env = HVACEnv(config)

    def _check_reset():
        obs, info = env.reset()
        assert obs.shape == env.observation_space.shape, \
            f"Shape mismatch: {obs.shape} vs {env.observation_space.shape}"
        assert obs.dtype == np.float32, f"Wrong dtype: {obs.dtype}"
        assert not np.any(np.isnan(obs)), "NaN in reset obs"

    check("reset() shape/dtype/NaN", _check_reset)

    def _check_step():
        obs, _ = env.reset()
        result = env.step(0)
        assert len(result) == 5, "step() must return 5 values"
        obs2, rew, term, trunc, info = result
        assert np.isfinite(rew), f"Non-finite reward: {rew}"
        assert not np.any(np.isnan(obs2)), "NaN in step obs"
        assert isinstance(term, bool), "terminated must be bool"
        assert isinstance(trunc, bool), "truncated must be bool"

    check("step(0) correctness", _check_step)

    def _check_rollout():
        env.reset()
        for _ in range(100):
            obs, rew, term, trunc, info = env.step(env.action_space.sample())
            assert np.isfinite(rew), f"Non-finite reward at step"
            if term or trunc:
                env.reset()

    check("100-step random rollout", _check_rollout)

    from baselines.rule_based import RuleBasedController
    def _check_rule():
        ctrl = RuleBasedController(config)
        obs, _ = env.reset()
        action = ctrl.select_action(
            obs, 0, env.room_temps,
            env.occupancy_sim.get_occupancy(0),
            env.pricing_sim.get_price(0),
            False,
        )
        assert 0 <= action < env.n_actions, f"Invalid action: {action}"

    check("RuleBasedController valid action", _check_rule)

    from utils.metrics import MetricsCollector
    def _check_metrics():
        mc = MetricsCollector()
        summary = mc.get_episode_summary(0)
        assert isinstance(summary, dict)

    check("MetricsCollector works", _check_metrics)

    from utils.logger import ExperimentLogger
    check("ExperimentLogger creates dir", lambda: ExperimentLogger("debug_test"))

    from stable_baselines3 import DQN, PPO
    from stable_baselines3.common.monitor import Monitor
    check("DQN instantiates", lambda: DQN("MlpPolicy", Monitor(HVACEnv(config)), verbose=0))
    check("PPO instantiates", lambda: PPO("MlpPolicy", Monitor(HVACEnv(config)), verbose=0))

    failed = [k for k, v in results.items() if v != "PASS"]
    print(f"\n{'✓ ALL CHECKS PASSED' if not failed else 'FAILED: ' + str(failed)}")
    return results