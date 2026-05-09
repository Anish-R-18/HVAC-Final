# Smart Grid-Aware Multi-Room HVAC Optimization using Deep Reinforcement Learning

## Installation

```bash
pip install -r requirements.txt
```

## Project Structure
project/
├── configs/config.yaml      # All hyperparameters
├── env/hvac_env.py          # Gymnasium environment
├── simulations/             # Occupancy, weather, pricing, solar
├── agents/                  # DQN, PPO wrappers
├── baselines/               # Rule-based controller
├── utils/                   # Metrics, logging, helpers
├── visualization/           # All plot functions
├── analysis/                # Advanced behavior analysis
├── train_dqn.py             # DQN training script
├── train_ppo.py             # PPO training script
├── evaluate.py              # Evaluation utilities
└── run_all.py               # Master pipeline script

## Quick Start (Full Pipeline)

```bash
# Fast demo (20k steps)
python run_all.py --quick

# Full training (200k steps)
python run_all.py
```

## Individual Commands

```bash
# Validate environment
python -c "from utils.helpers import run_debug_checklist; run_debug_checklist()"

# Train DQN only
python train_dqn.py --timesteps 200000 --experiment my_dqn

# Train PPO only
python train_ppo.py --timesteps 200000 --experiment my_ppo

# Evaluate specific model
python evaluate.py  # (import and call evaluate_agent directly)
```

## Expected Outputs

| Output | Location |
|--------|----------|
| Trained DQN model | `models/dqn_best/` |
| Trained PPO model | `models/ppo_best/` |
| Benchmark CSV | `results/benchmark_*.csv` |
| Analysis report | `results/report.txt` |
| Room temp plots | `plots/room_temperatures.png` |
| Solar plots | `plots/solar_utilization.png` |
| Price overlay | `plots/price_solar_overlay.png` |
| Agent comparison | `plots/agent_comparison.png` |
| Training logs | `logs/` |

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| NaN in rewards | Reduce `max_power_kw` or check thermal config |
| PPO not converging | Try `--no-vecnorm`, reduce `learning_rate` |
| DR never triggers | Increase `dr_probability` in config.yaml |
| Low solar impact | Increase `solar_bonus_weight` in config.yaml |

## Configuration Tuning

Edit `configs/config.yaml`:
- `reward.comfort_weight` — increase for tighter temp control
- `reward.cost_weight` — increase to prioritize energy savings
- `reward.dr_penalty` — increase for better DR compliance
- `dqn.exploration_fraction` — increase if agent gets stuck early
- `ppo.learning_rate` — decrease to 1e-4 if training unstable

Final Folder Structure
project/
├── configs/
│   └── config.yaml
├── env/
│   ├── __init__.py
│   └── hvac_env.py
├── simulations/
│   ├── __init__.py
│   ├── occupancy.py
│   ├── weather.py
│   ├── pricing.py
│   └── solar.py
├── agents/
│   ├── __init__.py
│   ├── dqn_agent.py
│   └── ppo_agent.py
├── baselines/
│   ├── __init__.py
│   └── rule_based.py
├── utils/
│   ├── __init__.py
│   ├── helpers.py
│   ├── metrics.py
│   └── logger.py
├── visualization/
│   ├── __init__.py
│   └── plots.py
├── analysis/
│   ├── __init__.py
│   └── advanced.py
├── models/          # auto-created
├── checkpoints/     # auto-created
├── results/         # auto-created
├── plots/           # auto-created
├── logs/            # auto-created
├── train_dqn.py
├── train_ppo.py
├── evaluate.py
├── run_all.py
├── requirements.txt
└── README.md
Execution Sequence
bash# 1. Install dependencies
pip install -r requirements.txt

# 2. Quick validation
python -c "
from utils.helpers import run_debug_checklist
run_debug_checklist()
"

# 3. Full pipeline (recommended start)
python run_all.py --quick

# 4. Full training run
python run_all.py