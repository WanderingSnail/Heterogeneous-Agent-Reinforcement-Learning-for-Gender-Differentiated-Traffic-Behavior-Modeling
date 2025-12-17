"""Plot training curves in the HARL paper style."""
import argparse
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from pathlib import Path
import glob
import re

try:
    from tensorboard.backend.event_processing import event_accumulator
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("Warning: tensorboard not available, will use progress.txt only")


def smooth(y, radius, mode="two_sided"):
    """Smooth signal y, where radius determines the size of the window.
    
    Args:
        y: signal to smooth
        radius: window size
        mode: 'two_sided' or 'causal'
    """
    if len(y) < 2 * radius + 1:
        return np.ones_like(y) * y.mean()
    elif mode == "two_sided":
        convkernel = np.ones(2 * radius + 1)
        out = np.convolve(y, convkernel, mode="same") / np.convolve(
            np.ones_like(y), convkernel, mode="same"
        )
    else:  # causal
        convkernel = np.ones(radius)
        out = np.convolve(y, convkernel, mode="full") / np.convolve(
            np.ones_like(y), convkernel, mode="full"
        )
        out = out[: -radius + 1]
    return out


def load_from_progress_txt(progress_file):
    """Load data from progress.txt (CSV: env_step, mean_reward)."""
    steps = []
    rewards = []
    
    try:
        with open(progress_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    try:
                        step = int(float(row[0]))
                        reward = float(row[1])
                        steps.append(step)
                        rewards.append(reward)
                    except (ValueError, IndexError):
                        continue
    except Exception as e:
        print(f"Error reading progress.txt: {e}")
        return None
    
    if len(steps) == 0:
        return None
    
    return {
        'steps': np.array(steps),
        'rewards': np.array(rewards)
    }


def load_from_tensorboard(log_dir):
    """Load data from TensorBoard event files (HARL scalar names)."""
    if not TENSORBOARD_AVAILABLE:
        return None
    
    # 查找TensorBoard事件文件
    event_files = list(Path(log_dir).glob("**/events.out.tfevents.*"))
    if not event_files:
        return None
    
    try:
        # Use the first found event file
        ea = event_accumulator.EventAccumulator(str(event_files[0].parent))
        ea.Reload()
        
        # 读取train_episode_rewards（MARL格式）
        if 'train_episode_rewards' in ea.Tags()['scalars']:
            scalars = ea.Scalars('train_episode_rewards')
            steps = [s.step for s in scalars]
            rewards = [s.value for s in scalars]
            
            return {
                'steps': np.array(steps),
                'rewards': np.array(rewards)
            }
    except Exception as e:
        print(f"Error reading TensorBoard logs: {e}")
        return None
    
    return None


def extract_metrics_from_logs(log_dir):
    """Try tensorboard first, fall back to progress.txt if needed."""
    log_path = Path(log_dir)
    
    # 优先尝试TensorBoard
    tb_data = load_from_tensorboard(log_dir)
    if tb_data is not None:
        return tb_data
    
    # 回退到progress.txt
    progress_file = log_path / "progress.txt"
    if progress_file.exists():
        progress_data = load_from_progress_txt(progress_file)
        if progress_data is not None:
            return progress_data
    
    return None


def find_experiment_dirs(results_dir, exp_name, min_timestamp=None):
    """Find experiment directories (handles HARL nested structure).

    Expected layout:
    results/{env}/{task}/{algo}/{exp_name}/seed-*/
    
    Args:
        results_dir: Root results directory
        exp_name: Experiment name to search for
        min_timestamp: Only include experiments created after this timestamp (Path.stat().st_mtime)
    """
    results_path = Path(results_dir)
    exp_dirs = []
    
    # Look for seed-specific folders first
    for seed_dir in results_path.rglob(f"**/{exp_name}/seed-*"):
        if seed_dir.is_dir():
            # Only include directories with valid progress.txt (at least 10 lines)
            progress_file = seed_dir / "progress.txt"
            if progress_file.exists():
                try:
                    # Check timestamp if specified (only use recent experiments)
                    if min_timestamp is not None:
                        file_mtime = progress_file.stat().st_mtime
                        if file_mtime < min_timestamp:
                            continue  # Skip old experiments
                    
                    with open(progress_file, 'r', encoding='utf-8') as f:
                        lines = f.readlines()
                        line_count = len(lines)
                        if line_count >= 10:  # At least 10 data points (reduced for 1M step training)
                            # Check if this is a 1M step experiment (not old 10M step)
                            if line_count > 0:
                                try:
                                    last_line = lines[-1].strip()
                                    if last_line:
                                        last_step = int(float(last_line.split(',')[0]))
                                        # Only include experiments that completed around 1M steps (not 4.7M or 10M)
                                        if last_step <= 1500000:  # Allow some tolerance
                                            exp_dirs.append(seed_dir)
                                except (ValueError, IndexError):
                                    # If we can't parse, include it anyway
                                    exp_dirs.append(seed_dir)
                except Exception:
                    pass
    
    # If no seed directory found, try to find exp_name directory directly
    if len(exp_dirs) == 0:
        for exp_dir in results_path.rglob(f"**/{exp_name}"):
            if exp_dir.is_dir():
                # 检查是否有progress.txt或logs目录（表示这是一个有效的实验目录）
                progress_file = exp_dir / "progress.txt"
                if progress_file.exists():
                    try:
                        with open(progress_file, 'r', encoding='utf-8') as f:
                            line_count = sum(1 for _ in f)
                            if line_count >= 10:  # At least 10 data points (reduced for 1M step training)
                                exp_dirs.append(exp_dir)
                    except Exception:
                        pass
                elif (exp_dir / "logs").exists():
                    exp_dirs.append(exp_dir)
    
    return sorted(exp_dirs)


def aggregate_runs(run_dirs):
    """Aggregate multiple runs by aligning timesteps and computing mean/std."""
    all_data = []
    
    for run_dir in run_dirs:
        data = extract_metrics_from_logs(run_dir)
        if data is not None:
            all_data.append(data)
    
    if len(all_data) == 0:
        return None
    
    # Collect the union of all step values
    all_steps = set()
    for data in all_data:
        all_steps.update(data['steps'])
    all_steps = sorted(all_steps)
    
    # Interpolate each run onto the shared grid (nearest neighbor tolerance)
    mean_rewards = []
    std_rewards = []
    valid_steps = []
    
    for step in all_steps:
        step_rewards = []
        for data in all_data:
            # Find the closest step
            idx = np.argmin(np.abs(data['steps'] - step))
            if abs(data['steps'][idx] - step) < step * 0.01:  # Allow 1% error
                step_rewards.append(data['rewards'][idx])
        
        if len(step_rewards) > 0:
            mean_rewards.append(np.mean(step_rewards))
            std_rewards.append(np.std(step_rewards))
            valid_steps.append(step)
    
    if len(valid_steps) == 0:
        return None
    
    return {
        'steps': np.array(valid_steps),
        'rewards': np.array(mean_rewards),
        'std': np.array(std_rewards),
        'num_runs': len(all_data)
    }


def plot_comparison(results_dir, output_dir, smooth_radius=10, show_std=True):
    """Render comparison plots (HARL paper style)."""
    # Styling borrowed from the original HARL figures
    # Support both speaker-listener and gender_transport experiment names
    methods = {
        # Gender Transport experiments
        'gender_transport_happo_random': {
            'label': 'HAPPO (Random)', 
            'color': '#0072B2',  # deep blue
            'linestyle': '-',
            'marker': None
        },
        'gender_transport_happo_male_first': {
            'label': 'HAPPO (Fixed: Male->Female)', 
            'color': '#009E73',  # green
            'linestyle': '-',
            'marker': None
        },
        'gender_transport_happo_female_first': {
            'label': 'HAPPO (Fixed: Female->Male)', 
            'color': '#D55E00',  # orange
            'linestyle': '-',
            'marker': None
        },
        'gender_transport_mappo': {
            'label': 'MAPPO', 
            'color': '#90EE90',  # light green (similar to the paper)
            'linestyle': '--',
            'marker': None
        },
        # Speaker-Listener experiments (for backward compatibility)
        'happo_random': {
            'label': 'HAPPO (Random)', 
            'color': '#0072B2',
            'linestyle': '-',
            'marker': None
        },
        'happo_fixed': {
            'label': 'HAPPO (Fixed: S→L)', 
            'color': '#009E73',
            'linestyle': '-',
            'marker': None
        },
        'happo_reversed': {
            'label': 'HAPPO (Fixed: L→S)', 
            'color': '#D55E00',
            'linestyle': '-',
            'marker': None
        },
        'mappo': {
            'label': 'MAPPO', 
            'color': '#90EE90',
            'linestyle': '--',
            'marker': None
        }
    }
    
    # Single subplot (same layout as HARL figure)
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Only use experiments from the last 2 days (to exclude old pre-fix experiments)
    import time
    min_timestamp = time.time() - (2 * 24 * 3600)  # 2 days ago
    
    # Load data for every method
    all_data = {}
    for method_name, style in methods.items():
        exp_dirs = find_experiment_dirs(results_dir, method_name, min_timestamp=min_timestamp)
        if exp_dirs:
            print(f"Found {len(exp_dirs)} experiment directories for {method_name}:")
            for exp_dir in exp_dirs[:3]:  # show up to 3 samples
                print(f"  - {exp_dir}")
            if len(exp_dirs) > 3:
                print(f"  ... and {len(exp_dirs) - 3} more")
            # Aggregate all available seeds
            aggregated = aggregate_runs(exp_dirs)
            if aggregated is not None:
                all_data[method_name] = aggregated
                print(f"Loaded {method_name}: {aggregated['num_runs']} runs, {len(aggregated['steps'])} data points")
            else:
                # Fallback: keep the first run as-is
                data = extract_metrics_from_logs(exp_dirs[0])
                if data is not None:
                    all_data[method_name] = {
                        'steps': data['steps'],
                        'rewards': data['rewards'],
                        'std': np.zeros_like(data['rewards']),
                        'num_runs': 1
                    }
                    print(f"Loaded {method_name}: 1 run, {len(data['steps'])} data points")
        else:
            print(f"Warning: No experiment directory found for {method_name}")
    
    if not all_data:
        print("Error: No data found for any method!")
        print("Please ensure experiments have been run and results are saved.")
        return
    
    # Draw curves
    for method_name, style in methods.items():
        if method_name in all_data:
            data = all_data[method_name]
            steps = data['steps']
            rewards = data['rewards']
            std = data['std']
            
            # Optional smoothing
            if smooth_radius > 0:
                rewards = smooth(rewards, radius=smooth_radius)
                if show_std and data['num_runs'] > 1:
                    std = smooth(std, radius=smooth_radius)
            
            # Main line
            ax.plot(
                steps,
                rewards,
                label=style['label'],
                color=style['color'],
                linestyle=style['linestyle'],
                linewidth=2.5,
                alpha=0.9
            )
            
            # Shaded standard deviation band
            if show_std and data['num_runs'] > 1 and np.any(std > 0):
                ax.fill_between(
                    steps,
                    rewards - std,
                    rewards + std,
                    color=style['color'],
                    alpha=0.2
                )
    
    # Axes labels & title
    ax.set_xlabel('Step', fontsize=14, fontweight='bold')
    ax.set_ylabel('Episode Return', fontsize=14, fontweight='bold')
    # Detect environment from first found experiment
    if all_data:
        first_method = list(all_data.keys())[0]
        if 'gender_transport' in first_method:
            ax.set_title('Gender Transport (continuous)', fontsize=16, fontweight='bold')
        else:
            ax.set_title('Speaker-Listener (discrete)', fontsize=16, fontweight='bold')
    else:
        ax.set_title('Training Curves', fontsize=16, fontweight='bold')
    
    # Show large step counts in engineering notation
    ax.xaxis.set_major_formatter(mticker.EngFormatter())
    
    # Add grid
    ax.grid(True, alpha=0.3, linestyle='--')
    
    # Legend
    ax.legend(loc='best', fontsize=11, framealpha=0.9)
    
    # Auto-scale axes based on data
    if all_data:
        first_method = list(all_data.keys())[0]
        if 'gender_transport' in first_method:
            # Auto-scale for gender_transport (rewards can be positive)
            y_min = min([np.min(data['rewards']) for data in all_data.values()])
            y_max = max([np.max(data['rewards']) for data in all_data.values()])
            y_range = y_max - y_min
            ax.set_ylim(y_min - 0.1 * y_range, y_max + 0.1 * y_range)
            
            # Limit x-axis to actual data range (for 1M step experiments)
            x_max = max([np.max(data['steps']) for data in all_data.values()])
            if x_max <= 1500000:  # 1M step experiments
                ax.set_xlim(0, x_max * 1.05)  # Add 5% padding
        else:
            # Use paper range for speaker-listener
            ax.set_ylim(-40, 0)
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path(output_dir) / "comparison.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nFigure saved to: {output_path}")
    
    # Console summary
    print("\n" + "=" * 60)
    print("Final Performance Summary:")
    print("=" * 60)
    for method_name, style in methods.items():
        if method_name in all_data:
            data = all_data[method_name]
            # Use last 5 points for final reward (since we only have ~20 data points)
            n_points = min(5, len(data['rewards']))
            final_reward = np.mean(data['rewards'][-n_points:])
            final_std = np.mean(data['std'][-n_points:]) if data['num_runs'] > 1 else 0
            max_reward = np.max(data['rewards'])
            min_reward = np.min(data['rewards'])
            print(f"{style['label']:30s} | Final: {final_reward:8.2f} ± {final_std:6.2f} | Max: {max_reward:8.2f} | Min: {min_reward:8.2f}")
    print("=" * 60)
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Visualize experiment results (HARL style).")
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Path to the results directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="figures",
        help="Directory where figures will be written",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=10,
        help="Smoothing radius for moving average",
    )
    parser.add_argument(
        "--no-std",
        action="store_true",
        help="Disable the std deviation shaded band",
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Generating comparison plots (HARL style)...")
    print(f"Results Directory: {args.results_dir}")
    print(f"Output Directory: {args.output_dir}")
    print(f"Smooth Radius: {args.smooth}")
    print(f"Show Std: {not args.no_std}")
    print("=" * 60)
    
    plot_comparison(args.results_dir, args.output_dir, 
                   smooth_radius=args.smooth, 
                   show_std=not args.no_std)


if __name__ == "__main__":
    main()
