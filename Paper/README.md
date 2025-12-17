## Speaker-Listener Benchmark (HAPPO vs MAPPO)

This folder packages the minimum subset of HARL that is required to reproduce the `simple_speaker_listener_v3` experiments. Three HAPPO update orders (random, fixed Speaker→Listener, fixed Listener→Speaker) and MAPPO can be trained and compared out of the box. All HARL source files needed for these runs live under `Paper/harl`, so the folder can be copied or submitted independently.

## Layout

```
Paper/
├── README.md                # this guide (install, usage, troubleshooting)
├── CITATION.md              # citation info
├── requirements.txt         # runtime dependencies (HARL code is vendored)
├── configs/                 # experiment configs
│   ├── happo_random.yaml
│   ├── happo_fixed.yaml
│   ├── happo_reversed.yaml
│   └── mappo.yaml
├── harl/                    # embedded HARL core
├── scripts/
│   ├── train.py             # main training entry (loads local harl)
│   ├── run_all.ps1 / train_with_env.bat
│   ├── run_param_sweep.ps1  # sweep learning rate, gamma, clip for L→S
│   ├── plot_param_sweep.py  # visualize sweep results
│   ├── plot_results.py      # tensorboard/progress parser + figure generator
│   └── check_env.py         # dependency checker
├── src/
│   └── custom_runner.py     # reversed update runner (Listener→Speaker)
├── results/                 # generated on demand
└── figures/                 # generated plots (default: comparison.png)
```

## Environment Setup

If you already have a `conda activate harl` environment you can reuse it. Otherwise provision one directly inside `Paper`:

```powershell
# 1. create and activate
conda create -n harl python=3.8 -y
conda activate harl

# 2. install deps (run inside Paper/)
pip install -r requirements.txt

# 3. verify
python scripts/check_env.py
```

`requirements.txt` pins `pettingzoo==1.22.2` and `supersuit==3.7.0`, which are the versions the HARL source was written against.

## Quickstart

1. Activate the environment and optionally run the checker:
   ```powershell
   cd Paper
   conda activate harl
   python scripts/check_env.py
   ```
2. Launch a single experiment:
   ```powershell
   # HAPPO – random order
   python scripts/train.py --config configs/happo_random.yaml --exp_name happo_random

   # HAPPO – fixed Speaker→Listener
   python scripts/train.py --config configs/happo_fixed.yaml --exp_name happo_fixed

   # HAPPO – fixed Listener→Speaker (custom runner)
   python scripts/train.py --config configs/happo_reversed.yaml --exp_name happo_reversed

   # MAPPO
   python scripts/train.py --config configs/mappo.yaml --exp_name mappo
   ```
3. Run the full comparison (Windows only):
   ```powershell
   .\scripts\run_all.ps1            # assumes conda env already active
   .\scripts\train_with_env.bat     # activates env inside the script
   ```

4. Parameter sweeps (Windows only, HAPPO Listener→Speaker baseline):
   ```powershell
   # Train 3× learning rates, 3× gammas, 3× clip params
   .\scripts\run_param_sweep.ps1

   # Plot each sweep (one PNG per parameter group)
   python scripts/plot_param_sweep.py --results_dir results --output_dir figures
   ```

## Configuration Notes

All YAML configs mirror the tuned hyper-parameters reported in the HARL paper:

- `train.num_env_steps = 10_000_000`
- `model.hidden_sizes = [128, 128]`
- `algo.ppo_epoch = 5`, `algo.clip_param = 0.2`, `model.lr = 5e-4`, etc.

Popular overrides can be passed via CLI:

```powershell
python scripts/train.py `
  --config configs/happo_random.yaml `
  --exp_name happo_lr_sweep `
  --algo:model:lr 0.001 `
  --algo:model:critic_lr 0.001
```

| Config            | `share_param` | `fixed_order` | Update pattern                                    |
|-------------------|---------------|---------------|----------------------------------------------------|
| `happo_random`    | False         | False         | sequential, random order every iteration          |
| `happo_fixed`     | False         | True          | sequential, Speaker first                         |
| `happo_reversed`  | False         | True          | sequential, Listener first (uses `custom_runner`) |
| `mappo`           | True          | True          | simultaneous update with shared parameters        |

## Results at a Glance

- **Listener→Speaker wins**: HAPPO (Fixed: L→S) converges to -13 ~ -15 after ~10M steps, matching the paper.
- **Random / Speaker→Listener / MAPPO** settle around -20, showing that update order matters more than parameter sharing in this environment.
- **Runtime**: reaching 10M steps typically takes 2–4 hours on a modern GPU. Stopping at 2M steps will plateau near -20, so patience is required.
- Visualization:
  ```powershell
  python scripts/plot_results.py --results_dir results --output_dir figures
  tensorboard --logdir results
  ```

The generated `figures/comparison.png` uses the same color palette and smoothing style as the HARL figures, making it straightforward to include in reports.

## Result Artifacts

Each experiment produces:

- `config.json` – resolved hyper-parameters
- `progress.txt` – `[env_step, reward]` log used by `plot_results.py`
- `logs/` – TensorBoard event files (per-agent and critic scalars)
- `models/` – `actor_agent*.pt`, `critic_agent.pt`, `value_normalizer.pt`

Feel free to delete obsolete `seed-*` directories to reclaim disk space.

## Troubleshooting

| Symptom | Suggested fix |
|---------|---------------|
| `ModuleNotFoundError: pettingzoo.mpe.simple_speaker_listener_v3` | Ensure `pip show pettingzoo` reports `1.22.2`; reinstall via `pip install pettingzoo==1.22.2 supersuit==3.7.0 --force-reinstall`. |
| Rewards stay around -25 | Verify you ran ≥10M steps and are using `happo_reversed.yaml`; average multiple seeds if necessary. |
| Training is slow | Reducing `train.num_env_steps` is fine for smoke tests but final runs should still target 10M steps. |
| PowerShell prints garbled text | All scripts now use English output; if issues persist, call `python scripts/train.py ...` directly. |

## Citation

Please cite HARL (see `CITATION.md`) if you use this package in academic work. Mentioning that the Speaker-Listener comparison kit comes from the `Paper` sub-directory helps others locate the exact setup.