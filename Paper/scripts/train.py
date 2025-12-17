"""Training entry point for multi-agent reinforcement learning experiments."""
import argparse
import sys
import os
import warnings
from pathlib import Path

# Fix OpenMP library conflict (common with PyTorch/NumPy on Windows)
# This is a workaround for multiple OpenMP runtimes being linked
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Suppress pettingzoo deprecation warnings
warnings.filterwarnings('ignore', category=UserWarning, module='pettingzoo')

# Add the Paper root to sys.path so the bundled `harl` package is importable.
project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

try:
    from harl.utils.configs_tools import get_defaults_yaml_args, update_args
    from harl.runners import RUNNER_REGISTRY
except ImportError as e:
    print(f"Error: unable to import the bundled HARL module: {e}")
    print("Ensure that the Paper/harl directory exists and has not been moved.")
    sys.exit(1)

# Import custom runners when needed.
try:
    # Add Paper/src to path
    paper_src_path = project_root / "src"
    if paper_src_path.exists() and str(paper_src_path) not in sys.path:
        sys.path.insert(0, str(paper_src_path))
    from custom_runner import OnPolicyHARunnerReversed
    CUSTOM_RUNNER_REVERSED_AVAILABLE = True
except ImportError:
    CUSTOM_RUNNER_REVERSED_AVAILABLE = False

try:
    from gender_transport_runner import OnPolicyHARunnerFemaleFirst
    CUSTOM_RUNNER_FEMALE_FIRST_AVAILABLE = True
except ImportError as e:
    CUSTOM_RUNNER_FEMALE_FIRST_AVAILABLE = False
    print(f"Warning: custom runner is unavailable ({e}); falling back to the standard runner.")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Training script for multi-agent reinforcement learning experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to a YAML configuration file",
    )
    parser.add_argument(
        "--exp_name",
        type=str,
        default="experiment",
        help="Experiment name (used when creating result folders)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (overrides the value in the config file)",
    )
    parser.add_argument(
        "--num_env_steps",
        type=int,
        default=None,
        help="Override for train.num_env_steps (total env steps)",
    )
    
    # Parse known CLI args and keep all overrides for later processing
    args, unparsed_args = parser.parse_known_args()
    
    # Convert override values into Python objects when possible
    def process(arg):
        # Handle boolean strings explicitly
        if isinstance(arg, str):
            if arg.lower() == "false":
                return False
            elif arg.lower() == "true":
                return True
        try:
            return eval(arg)
        except:
            return arg
    
    keys = [k[2:] for k in unparsed_args[0::2]]  # strip leading `--`
    values = [process(v) for v in unparsed_args[1::2]]
    unparsed_flat = {k: v for k, v in zip(keys, values)}
    
    # Convert flat dict with colon-separated keys to nested dict
    # e.g., {"algo:algo:clip_param": "0.3"} -> {"algo": {"algo": {"clip_param": "0.3"}}}
    def nest_dict(flat_dict):
        nested = {}
        for key, value in flat_dict.items():
            if ':' in key:
                parts = key.split(':')
                current = nested
                for part in parts[:-1]:
                    if part not in current:
                        current[part] = {}
                    current = current[part]
                current[parts[-1]] = value
            else:
                nested[key] = value
        return nested
    
    unparsed_dict = nest_dict(unparsed_flat)
    
    # Load YAML config
    import yaml
    try:
        with open(args.config, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: config file not found: {args.config}")
        sys.exit(1)
    except Exception as e:
        print(f"Error: unable to parse config file: {e}")
        sys.exit(1)
    
    # Determine algorithm name & whether custom update order is requested
    config_lower = args.config.lower()
    use_reversed_order = 'reversed' in config_lower  # For speaker-listener
    use_female_first = 'female_first' in config_lower or 'female-male' in config_lower  # For gender_transport
    
    if 'happo' in config_lower:
        algo_name = 'happo'
    elif 'mappo' in config_lower:
        algo_name = 'mappo'
    else:
        # Infer from YAML when filename is neutral
        if config.get('algo', {}).get('share_param', False):
            algo_name = 'mappo'
        else:
            algo_name = 'happo'
    
    # Target environment
    env_name = 'pettingzoo_mpe'
    
    # Load default algo/env settings from HARL
    try:
        algo_args, default_env_args = get_defaults_yaml_args(algo_name, env_name)
        # Copy defaults
        env_args = default_env_args.copy() if default_env_args else {}
    except Exception as e:
        print(f"Error: unable to load default HARL configs: {e}")
        sys.exit(1)
    
    # Merge config file overrides
    # Support both old format (flat) and new format (nested with main_args/env_args/algo_args)
    if 'algo_args' in config:
        # New format: nested structure
        config_algo_args = config.get('algo_args', {})
        config_env_args = config.get('env_args', {})
        config_main_args = config.get('main_args', {})
        
        # Merge algo_args - use recursive update to handle nested dicts properly
        def deep_update(base_dict, update_dict):
            """Recursively update nested dictionaries."""
            for key, value in update_dict.items():
                if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                    deep_update(base_dict[key], value)
                else:
                    base_dict[key] = value
        
        deep_update(algo_args, config_algo_args)
        
        # Merge env_args
        env_args.update(config_env_args)
        
        # Override exp_name from config if provided (but don't let main_args affect algo_args)
        if 'exp_name' in config_main_args:
            args.exp_name = config_main_args['exp_name']
    else:
        # Old format: flat structure (for backward compatibility)
        # Skip 'algo' key if it's a string (from main_args), only merge dict values
        for key, value in config.items():
            if key == 'algo' and isinstance(value, str):
                # Skip string 'algo' values (they're from main_args, not algo_args)
                continue
            if key in algo_args:
                if isinstance(value, dict) and isinstance(algo_args[key], dict):
                    algo_args[key].update(value)
                else:
                    algo_args[key] = value
    
    # Protect algo_args['algo'] from being overwritten by CLI 'algo' parameter
    # The CLI 'algo' parameter is for algorithm selection, not algo_args['algo'] dict
    protected_algo_dict = algo_args['algo'].copy() if isinstance(algo_args.get('algo'), dict) else None
    
    # Remove 'algo' from unparsed_dict if it exists (it's for algorithm selection, not algo_args)
    if 'algo' in unparsed_dict:
        del unparsed_dict['algo']
    
    # Apply CLI overrides
    update_args(unparsed_dict, algo_args, env_args)
    
    # Restore protected algo dict if it was overwritten
    if protected_algo_dict is not None and isinstance(algo_args.get('algo'), str):
        algo_args['algo'] = protected_algo_dict
        # Re-apply config overrides if needed
        if 'algo_args' in config and 'algo' in config['algo_args']:
            deep_update(algo_args['algo'], config['algo_args']['algo'])
    
    # Fix type issues: ensure numeric values are properly typed
    def fix_types(d):
        """Recursively fix type issues in config dict."""
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, str):
                    # Try to convert string numbers to proper types
                    try:
                        if '.' in v or 'e' in v.lower() or 'E' in v:
                            d[k] = float(v)
                        else:
                            d[k] = int(v)
                    except (ValueError, TypeError):
                        pass
                elif isinstance(v, dict):
                    fix_types(v)
                elif isinstance(v, list):
                    d[k] = [float(x) if isinstance(x, str) and ('.' in x or 'e' in x.lower()) else x for x in v]
    
    fix_types(algo_args)
    
    # Explicit CLI overrides (done late to avoid accidental overwrite)
    if args.seed is not None:
        algo_args['seed']['seed'] = args.seed
        algo_args['seed']['seed_specify'] = True
    
    if args.num_env_steps is not None:
        algo_args['train']['num_env_steps'] = args.num_env_steps
    
    # Scenario and action type should be set in config file
    # No need to force defaults here - let config file control it
    
    # Prepare runner args
    main_args = {
        'algo': algo_name,
        'env': env_name,
        'exp_name': args.exp_name
    }
    
    print("=" * 60)
    print(f"Experiment Configuration:")
    print(f"  Algorithm: {algo_name}")
    print(f"  Environment: {env_name} - {env_args.get('scenario', 'unknown')}")
    print(f"  Experiment Name: {args.exp_name}")
    print(f"  Seed: {algo_args['seed']['seed']}")
    print(f"  Total Steps: {algo_args['train']['num_env_steps']}")
    if algo_name == 'happo':
        if isinstance(algo_args.get('algo'), dict):
            fixed_order = algo_args['algo'].get('fixed_order', False)
            scenario = env_args.get('scenario', 'unknown')
            if use_female_first and 'gender_transport' in scenario:
                print(f"  Update Order: Fixed (Female->Male)")
            elif use_reversed_order and 'speaker_listener' in scenario:
                print(f"  Update Order: Fixed (Reversed: Listener->Speaker)")
            else:
                if fixed_order:
                    # Determine order description based on scenario
                    if 'gender_transport' in scenario:
                        print(f"  Update Order: Fixed (Male->Female)")
                    elif 'speaker_listener' in scenario:
                        print(f"  Update Order: Fixed (Speaker->Listener)")
                    else:
                        print(f"  Update Order: Fixed")
                else:
                    print(f"  Update Order: Random")
    print("=" * 60)
    
    # Create runner and start training
    scenario = env_args.get('scenario', '')
    if use_female_first and algo_name == 'happo' and CUSTOM_RUNNER_FEMALE_FIRST_AVAILABLE and 'gender_transport' in scenario:
        # Use custom runner (Female->Male order) for gender_transport
        runner = OnPolicyHARunnerFemaleFirst(main_args, algo_args, env_args)
    elif use_reversed_order and algo_name == 'happo' and CUSTOM_RUNNER_REVERSED_AVAILABLE and 'speaker_listener' in scenario:
        # Use custom runner (reversed order) - only for speaker-listener
        runner = OnPolicyHARunnerReversed(main_args, algo_args, env_args)
    else:
        # Use standard runner
        runner = RUNNER_REGISTRY[algo_name](main_args, algo_args, env_args)
    runner.run()
    runner.close()
    
    print(f"\nTraining completed! Results saved in: {runner.run_dir}")


if __name__ == "__main__":
    main()

