# Gender Transport Environment - HAPPO Update Order Comparison

This package implements a gender-based transportation choice environment for comparing different HAPPO update orders in heterogeneous-agent reinforcement learning.

## Overview

The environment simulates 80 agents (40 male, 40 female) choosing between Metro (cheaper but crowded) and Car (expensive but safer). Female agents experience psychological fear penalties based on local density and male ratio, making this a heterogeneous-agent scenario.

## Key Features

- **Heterogeneous Agents**: Different reward functions for male and female agents
- **Sequential Update Orders**: Compare Random, Male→Female, and Female→Male update orders
- **Custom Runners**: Implemented custom runners for specific update orders
- **CPU-only Training**: All configurations use CPU (no GPU required)
- **Clean Codebase**: Only essential files and latest results included

## Environment Setup

```powershell
# 1. Create and activate conda environment
conda create -n harl python=3.8 -y
conda activate harl

# 2. Install dependencies
pip install -r requirements.txt

# 3. Verify installation
python scripts/check_env.py
```

## Quickstart

### Run Individual Experiments

```powershell
# MAPPO (baseline with parameter sharing)
python scripts/train.py --config configs/gender_transport_mappo.yaml --env pettingzoo_mpe --algo mappo

# HAPPO with random update order
python scripts/train.py --config configs/gender_transport_happo_random.yaml --env pettingzoo_mpe --algo happo

# HAPPO with fixed Male→Female order
python scripts/train.py --config configs/gender_transport_happo_fixed.yaml --env pettingzoo_mpe --algo happo

# HAPPO with fixed Female→Male order
python scripts/train.py --config configs/gender_transport_happo_female_first.yaml --env pettingzoo_mpe --algo happo
```

### Run All Experiments

```powershell
.\scripts\run_gender_transport_experiments.ps1
```

### Visualize Results

```powershell
python scripts/plot_results.py --results_dir results --output_dir figures
```

## Configuration

All experiments use optimal hyperparameters:
- Learning Rate: 0.0005
- Discount Factor (gamma): 0.99
- PPO Clip Parameter: 0.2
- Training Steps: 1,000,000 (reduced for quick comparison)

All configurations are set to use CPU (`cuda: False`).

## Experiment Configurations

| Config | Algorithm | Update Order | Parameter Sharing |
|--------|-----------|--------------|-------------------|
| `gender_transport_mappo.yaml` | MAPPO | Simultaneous | True |
| `gender_transport_happo_random.yaml` | HAPPO | Random | False |
| `gender_transport_happo_fixed.yaml` | HAPPO | Fixed (Male→Female) | False |
| `gender_transport_happo_female_first.yaml` | HAPPO | Fixed (Female→Male) | False |

## Results

Results are saved in `results/pettingzoo_mpe/gender_transport_v1-continuous/` with the following structure. Only the latest seed directory is kept for each experiment:

```
results/
└── pettingzoo_mpe/
    └── gender_transport_v1-continuous/
        ├── mappo/
        │   └── gender_transport_mappo/
        │       └── seed-*/ (latest only)
        │           ├── progress.txt
        │           ├── config.json
        │           ├── logs/
        │           └── models/
        └── happo/
            ├── gender_transport_happo_random/
            │   └── seed-*/ (latest only)
            ├── gender_transport_happo_male_first/
            │   └── seed-*/ (latest only)
            ├── gender_transport_happo_fixed/
            │   └── seed-*/ (latest only)
            └── gender_transport_happo_female_first/
                └── seed-*/ (latest only)
```

Each experiment directory contains:
- `progress.txt`: Training progress log (step, reward)
- `config.json`: Final configuration used
- `logs/`: TensorBoard event files
- `models/`: Saved model checkpoints

## Custom Runners

The package includes custom runners for specific update orders:

- `src/gender_transport_runner.py`: Implements Female→Male update order for gender transport environment
- `src/custom_runner.py`: Implements reversed order for speaker-listener scenario (kept for compatibility)

## File Structure

```
Paper/
├── README_SHARE.md              # This file
├── CITATION.md                  # Citation information
├── requirements.txt             # Python dependencies
├── configs/                     # Experiment configurations
│   ├── gender_transport_mappo.yaml
│   ├── gender_transport_happo_random.yaml
│   ├── gender_transport_happo_fixed.yaml
│   ├── gender_transport_happo_female_first.yaml
│   └── gender_transport_v1.yaml
├── scripts/
│   ├── train.py                 # Main training script
│   ├── plot_results.py          # Visualization script
│   ├── check_env.py             # Environment checker
│   └── run_gender_transport_experiments.ps1  # Batch experiment runner
├── src/
│   ├── gender_transport_runner.py  # Custom runner for Female→Male order
│   └── custom_runner.py           # Custom runner for speaker-listener
├── harl/                        # Embedded HARL framework (minimal, ~3MB core code)
├── results/                     # Training results (latest seeds only)
└── figures/                     # Generated plots
    └── comparison.png
```

## Notes

- All configurations are set to use CPU (`cuda: False`)
- Only the latest seed directory is kept for each experiment to keep the repository clean
- Old results and parameter sweep scripts have been removed
- The `harl` folder has been minimized (~3MB core code) by removing unused environments (dexhands, lag, smac, etc.) and duplicate files
- The codebase is ready for sharing and reproduction
- Total project size: ~38MB (down from ~871MB after cleanup)

## Citation

If you use this code, please cite the HARL paper (see `CITATION.md`).

